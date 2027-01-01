import csv
import json
import math
from collections import Counter
from fractions import Fraction
from itertools import combinations
from pathlib import Path
import numpy as np
from scipy.signal import resample_poly
from .preprocess import downsample_causal, inject_offset, prepare, with_neighbours


def load_rows(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def _frac(num, den):
    return Fraction(int(num), int(den)) if den else Fraction(0)


def cow_metrics(y_true, y_pred, events=None):
    yt = np.asarray(y_true, dtype=np.int64)
    yp = np.asarray(y_pred, dtype=np.int64)
    cm = np.bincount(3 * yt + yp, minlength=9).reshape(3, 3)
    tot, pred = cm.sum(1), cm.sum(0)
    f1 = [_frac(2 * cm[i, i], tot[i] + pred[i]) for i in range(3)]
    pres = [v for v, n in zip(f1, tot) if n]
    out = {
        "macro_f1": sum(f1, Fraction(0)) / 3,
        "present_f1": sum(pres, Fraction(0)) / len(pres) if pres else Fraction(0),
        "standing_f1": f1[0],
        "lying_f1": f1[1],
        "walking_f1": f1[2],
        "accuracy": _frac(cm.trace(), len(yt)),
        "lying_prec": _frac(cm[1, 1], pred[1]),
        "lying_rec": _frac(cm[1, 1], tot[1]),
        "rate_L_to_S": _frac(cm[1, 0], tot[1]),
        "rate_L_to_W": _frac(cm[1, 2], tot[1]),
        "rate_S_to_L": _frac(cm[0, 1], tot[0]),
    }
    if events is not None:
        g = [[Fraction(0)] * 3 for _ in range(3)]
        _, inv, cnt = np.unique(events, return_inverse=True, return_counts=True)
        for key, qty in Counter(inv * 9 + 3 * yt + yp).items():
            ev, cell = divmod(int(key), 9)
            g[cell // 3][cell % 3] += _frac(qty, cnt[ev])
        ef1 = [
            2 * g[k][k] / d
            if (d := sum(g[k], Fraction(0)) + sum((r[k] for r in g), Fraction(0)))
            else Fraction(0)
            for k in range(3)
        ]
        out["event_equal_macro_f1"] = sum(ef1, Fraction(0)) / 3
    return out


def paired_contrast(deltas, seed=20261008, n_boot=20000):
    vals = list(deltas)
    n = len(vals)
    arr = np.array([100.0 * float(v) for v in vals], dtype=np.float64)
    idx = np.random.default_rng(seed).integers(0, n, size=(n_boot, n))
    lo, hi = np.percentile(arr[idx].mean(axis=1), [2.5, 97.5])
    jk = (arr.sum() - arr) / (n - 1) if n > 1 else arr
    pos, neg = sum(v > 0 for v in vals), sum(v < 0 for v in vals)
    k = pos + neg
    p = min(1.0, 2.0 * sum(math.comb(k, i) for i in range(min(pos, neg) + 1)) / (2 ** k)) if k else 1.0
    mean = 100.0 * float(sum(vals, Fraction(0)) / n) if isinstance(vals[0], Fraction) else float(arr.mean())
    return {
        "mean_pp": mean,
        "ci95": (float(lo), float(hi)),
        "loco": (float(jk.min()), float(jk.max())),
        "pos": pos,
        "neg": neg,
        "tie": n - k,
        "sign_p": float(p),
    }


def crossed_bootstrap(diffs, cow_seed=20261008, seed_seed=20261009, n_boot=20000):
    arr = np.asarray(diffs, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError("expected shape (n_seeds, n_cows)")
    n_seeds, n_cows = arr.shape
    cw = np.zeros((n_boot, n_cows), dtype=np.float64)
    sw = np.zeros((n_boot, n_seeds), dtype=np.float64)
    np.add.at(cw, (np.arange(n_boot)[:, None], np.random.default_rng(cow_seed).integers(0, n_cows, (n_boot, n_cows))), 1.0 / n_cows)
    np.add.at(sw, (np.arange(n_boot)[:, None], np.random.default_rng(seed_seed).integers(0, n_seeds, (n_boot, n_seeds))), 1.0 / n_seeds)
    w = (sw[:, :, None] * cw[:, None, :]).reshape(n_boot, n_seeds * n_cows)
    lo, hi = np.percentile(w @ arr.ravel(), [2.5, 97.5])
    c_mean, s_mean = arr.mean(axis=0), arr.mean(axis=1)
    clo, chi = np.percentile(cw @ c_mean, [2.5, 97.5])
    return {
        "mean": float(arr.mean()),
        "crossed_ci95": (float(lo), float(hi)),
        "cow_ci95": (float(clo), float(chi)),
        "cows_up": int(np.sum(c_mean > 1e-10)),
        "cows_down": int(np.sum(c_mean < -1e-10)),
        "seeds_up": int(np.sum(s_mean > 1e-10)),
        "seeds_down": int(np.sum(s_mean < -1e-10)),
    }


def lying_margin(scores, mode="max"):
    sc = np.asarray(scores, dtype=np.float64)
    if mode == "max":
        return sc[:, 1] - np.maximum(sc[:, 0], sc[:, 2])
    if mode == "standing":
        return sc[:, 1] - sc[:, 0]
    raise ValueError(f"unsupported margin mode: {mode}")


def _rank_ap_auc(y_pos, score):
    y = np.asarray(y_pos, dtype=bool)
    s = np.asarray(score, dtype=np.float64)
    order = np.argsort(-s, kind="stable")
    yo = y[order]
    ends = np.r_[np.flatnonzero(np.diff(s[order]) != 0), len(order) - 1]
    tp = yo.cumsum()[ends]
    fp = 1 + ends - tp
    if tp[-1] == 0 or fp[-1] == 0:
        raise ValueError("ranking metric requires both positive and negative samples")
    ap = np.sum(np.diff(np.r_[0, tp]) * tp / (ends + 1)) / tp[-1]
    auc = np.sum((tp + np.r_[0, tp[:-1]]) * np.diff(np.r_[0, fp])) / (2 * fp[-1] * tp[-1])
    return float(100.0 * ap), float(100.0 * auc)


def ranking_metrics(y_true, scores):
    yt = np.asarray(y_true, dtype=np.int64)
    sc = np.asarray(scores, dtype=np.float64)
    ap_all, auc_all = _rank_ap_auc(yt == 1, lying_margin(sc, "max"))
    ls = (yt == 0) | (yt == 1)
    ap_ls, auc_ls = _rank_ap_auc(yt[ls] == 1, lying_margin(sc[ls], "standing"))
    return {"ap_lying": ap_all, "auroc_lying": auc_all, "ap_ls": ap_ls, "auroc_ls": auc_ls}


def _fit_equal_cow_threshold(negatives, limit=0.05):
    weights = np.concatenate([np.full(len(a), 1.0 / (len(negatives) * len(a))) for a in negatives])
    x = np.concatenate(negatives)
    levels, group = np.unique(-x, return_inverse=True)
    cum = np.bincount(group, weights=weights).cumsum()
    j = min(int(np.searchsorted(cum, limit + 1e-11, side="right")), len(levels) - 1)
    return float(-levels[j])


def fixed_fpr_recall(y_true, scores, limit=0.05, score_mode="max", other_negatives=None):
    yt = np.asarray(y_true, dtype=np.int64)
    m = lying_margin(scores, score_mode)
    neg = m[yt == 0]
    pos = m[yt == 1]
    if other_negatives is None:
        levels, counts = np.unique(neg, return_counts=True)
        levels = levels[::-1]
        fp_after = np.cumsum(counts[::-1])
        j = min(int(np.searchsorted(fp_after, limit * len(neg) + 1e-11, side="right")), len(levels) - 1)
        thr = float(levels[j])
    else:
        thr = _fit_equal_cow_threshold([np.asarray(a, dtype=np.float64) for a in other_negatives], limit=limit)
    pred = m > thr
    tp = int(np.sum(pred & (yt == 1)))
    fp_s = int(np.sum(pred & (yt == 0)))
    n_pred = int(np.sum(pred))
    return {
        "threshold": thr,
        "fpr_pct": 100.0 * fp_s / max(1, len(neg)),
        "recall_pct": 100.0 * tp / max(1, len(pos)),
        "precision_pct": 100.0 * tp / max(1, n_pred),
        "lying_f1_pct": 200.0 * tp / max(1, len(pos) + n_pred),
    }


def bout_continuity(y_pred, episodes):
    yp = np.asarray(y_pred, dtype=np.int64)
    rows = []
    for ids in episodes:
        hit = yp[np.asarray(ids, dtype=np.int64)] == 1
        runs = int(hit[0]) + int(np.count_nonzero(hit[1:] & ~hit[:-1]))
        rows.append((runs >= 2, runs == 0, float(hit.mean()), bool(hit.all())))
    arr = np.asarray(rows, dtype=np.float64) * 100.0
    return {
        "n_intervals": len(rows),
        "split_pct": float(arr[:, 0].mean()),
        "miss_pct": float(arr[:, 1].mean()),
        "window_hit_pct": float(arr[:, 2].mean()),
        "intact_pct": float(arr[:, 3].mean()),
    }


def evaluate_predictions(pred_paths, meta_path):
    meta = json.loads(Path(meta_path).read_text(encoding="utf-8"))
    cows = np.array([str(m["cow"]) for m in meta])
    events = np.array([str(m["event_key"]) for m in meta])
    prim = sorted({str(m["cow"]) for m in meta if m["primary"]})
    part = sorted(set(cows) - set(prim))
    shared = {str(m["cow"]) for m in meta if m.get("shared_device")} | {"23060", "20230", "Cow 8", "Cow 16"}
    groups = {
        "primary_11": prim,
        "iso_10": [c for c in prim if c not in shared],
        "partial_9": part,
        "iso_8": [c for c in part if c not in shared],
    }
    loaded = [load_rows(p) for p in pred_paths]
    yt = np.array([int(r["y_true"]) for r in loaded[0]], dtype=np.int64)
    yps = [np.array([int(r["y_pred"]) for r in rows], dtype=np.int64) for rows in loaded]
    per_cow = {}
    for c in sorted(set(cows)):
        ms = [cow_metrics(yt[cows == c], yp[cows == c], events[cows == c]) for yp in yps]
        per_cow[c] = {k: sum((x[k] for x in ms), Fraction(0)) / len(ms) for k in ms[0]}
    summary = {
        g: {k: float(sum((per_cow[c][k] for c in cl), Fraction(0)) / len(cl)) for k in per_cow[cl[0]]}
        for g, cl in groups.items()
    }
    return per_cow, summary


def verify_all(data_dir):
    d = Path(data_dir)
    sig, win = load_rows(d / "signals_50hz.csv"), load_rows(d / "windows25.csv")
    keys = list(sig[0])[5:]
    raw = np.array([[r[k] for k in keys] for r in sig], dtype=np.float32).reshape(4, 250, 9)
    stored = np.array([[r[k] for k in keys] for r in win], dtype=np.float32).reshape(4, 125, 9)
    np.testing.assert_array_equal(stored, resample_poly(raw, 1, 2, axis=1, padtype="constant"))

    # Causal past-context & recorded-neighbour phase parity
    probe = np.random.default_rng(71).standard_normal((600, 9))
    for idx in (0, 1, 27, 50, 51, 304, 350):
        obs = with_neighbours(probe, idx)
        left = 2 * (min(idx, 50) // 2)
        ref = resample_poly(probe[idx - left : min(idx + 300, len(probe))], 1, 2, axis=0, padtype="reflect")
        np.testing.assert_array_equal(obs, ref[left // 2 : left // 2 + 125].astype(np.float32))
        c_obs = downsample_causal(probe[idx : idx + 250], probe[:idx])
        c_ref = resample_poly(probe[idx - left : idx + 250], 1, 2, axis=0, padtype="reflect")
        np.testing.assert_array_equal(c_obs, c_ref[left // 2 : left // 2 + 125].astype(np.float32))

    # Training-only scaling check
    for mode in ("constant", "reflect"):
        for ch in (6, 9):
            np.testing.assert_array_equal(
                prepare(raw[:3, :, :ch], raw[3:, :, :ch], mode)[0],
                prepare(raw[:3, :, :ch], -raw[3:, :, :ch], mode)[0],
            )

    # Eq. 1 unit-step response and 800 mG discrepancy
    u = resample_poly(np.ones(250), 1, 2, padtype="constant")
    np.testing.assert_array_equal(u[[0, -1]].round(4), [0.7501, 1.0668])
    assert abs(((u - u.mean()) ** 2)[0] / np.sum((u - u.mean()) ** 2) - 0.8244) < 1e-4
    for mode in ("reflect", "line"):
        np.testing.assert_allclose(resample_poly(np.ones(250), 1, 2, padtype=mode), 1.0, atol=1e-14)
    diff_800 = (inject_offset(raw[1], [0.0, 0.8, 0.0], mode="constant", stage="before")
                - inject_offset(raw[1], [0.0, 0.8, 0.0], mode="constant", stage="after"))[:, 7] * 1000.0
    np.testing.assert_allclose([diff_800[0], diff_800[-1]], [-199.90, 53.46], atol=0.01)
    diff_800_ref = (inject_offset(raw[1], [0.0, 0.8, 0.0], mode="reflect", stage="before")
                    - inject_offset(raw[1], [0.0, 0.8, 0.0], mode="reflect", stage="after"))[:, 7] * 1000.0
    np.testing.assert_allclose(diff_800_ref, 0.0, atol=1e-11)

    # Cohort counts
    coh = json.loads((d / "cohorts.json").read_text(encoding="utf-8"))
    assert np.asarray(coh["v2_mat"]).sum(0).tolist() == [5807, 2400, 1804, 3621]
    b2 = coh["batch2"]
    assert len(b2) == 20 and [r["cow_number"] for r in b2 if r["shared_s1"]] == [8, 16]
    assert sum(r["total_win"] for r in b2[:11]) == 2735 and sum(r["total_win"] for r in b2[11:]) == 1099

    # Table 2 baseline collapse
    ly = load_rows(d / "lying_by_cow.csv")
    s6, sp9, s9 = [np.array([float(r[k]) for r in ly]) for k in ("six", "pad9", "nine")]
    assert (s9 < s6).sum() == 11 and (s9 < sp9).sum() == 10 and np.flatnonzero(s9 == sp9).tolist() == [7]
    np.testing.assert_allclose([s6.mean(), sp9.mean(), s9.mean()], [0.5885, 0.5797, 0.4584], atol=5e-5)
    assert round(100.0 * float((s6 - s9).mean()), 2) == 13.01

    # Table 4A & Fig. 13 paired boundary interactions (Algorithm 2)
    pc = load_rows(d / "per_cow.csv")
    order = [r["cow_number"] for r in sorted(pc, key=lambda r: r["cow_id"]) if r["metric"] == "lying_f1"]
    for met, means, exp in (
        ("macro_f1", [0.5895, 0.5901, 0.5235, 0.5370], (1.29, -0.02, 2.41, 10, 0.0117)),
        ("lying_f1", [0.5998, 0.5983, 0.4563, 0.4888], (3.39, 0.42, 6.16, 9, 0.0654)),
    ):
        grp = sorted([r for r in pc if r["metric"] == met], key=lambda r: r["cow_id"])
        a, b, c, e = [np.array([float(r[f"{s}_global_{m}"]) for r in grp]) for s in ("six", "nine") for m in ("constant", "reflect")]
        np.testing.assert_allclose([x.mean() for x in (a, b, c, e)], means, atol=5e-5)
        res = paired_contrast((e - c) - (b - a))
        assert (round(res["mean_pp"], 2), round(res["ci95"][0], 2), round(res["ci95"][1], 2), res["pos"], round(res["sign_p"], 4)) == exp

    # Fig. 12A disagreement matrix
    labels = ["Six axes", "Global", "Centred", "Scaled"]
    pcounts = load_rows(d / "paired_counts.csv")
    disagree = []
    for i, j in combinations(range(4), 2):
        sub = [r for r in pcounts if r["first"] == labels[i] and r["second"] == labels[j]]
        assert sorted(int(r["seed"]) for r in sub) == [0, 1, 2]
        for r in sub:
            cm = np.array([[int(r[f"{x}_{y}"]) for y in ("stand", "lie", "walk")] for x in ("stand", "lie", "walk")])
            assert cm.sum() == 1962 and cm.sum() - cm.trace() == int(r["disagree"])
        disagree.append(round(100.0 * float(np.mean([int(r["disagree"]) / 1962.0 for r in sub])), 1))
    assert disagree == [18.8, 14.8, 16.1, 8.8, 13.8, 13.3]

    # Recorded-context & edge MAE checks (Table 3B & Section 4.3)
    ctx = load_rows(d / "context_by_cow.csv")
    cvec = lambda a, met, s="all", m="Recorded context": np.array(
        [{r["cow_number"]: float(r[met]) for r in ctx if r["sample"] == s and r["method"] == m and r["channels"] == a}[k] for k in order]
    )
    for met, exp_gap in (("lying_f1", (-11.63, -15.41, -7.91)), ("rate_L_to_S", (10.56, 7.19, 13.71))):
        r = paired_contrast(cvec("nine", met) - cvec("six", met))
        assert (round(r["mean_pp"], 2), round(r["ci95"][0], 2), round(r["ci95"][1], 2)) == exp_gap

    edge = load_rows(d / "edge_by_cow.csv")
    for (sk, mode), tgt in (
        (("acc", "Zero extension"), 0.01377), (("acc", "Reflection"), 0.00060),
        (("gyro", "Zero extension"), 0.1319), (("gyro", "Reflection"), 0.0765),
        (("mag", "Zero extension"), 7.201), (("mag", "Reflection"), 0.076),
    ):
        vals = [float(r["mae"]) * (1000.0 if sk == "mag" else 1.0) for r in edge if r["sensor"] == sk and r["method"] == mode]
        assert len(vals) == 11 and abs(np.mean(vals) - tgt) < 1e-3

    # Multi-classifier checks (Table 4B & RF controls)
    mc, rf = load_rows(d / "model_checks.csv"), load_rows(d / "rf_by_cow.csv")
    assert len(mc) == 30 and sum(float(r["window_minus_global_macro_pp"]) < 0 for r in mc) == 28
    rvec = lambda m, i, sc, met="lying_f1": np.array(
        [{r["cow_number"]: float(r[met]) for r in rf if r["method"] == m and r["input"] == i and r["scaling"] == sc}[k] for k in order]
    )
    for m, did in (("Zero extension", -8.60), ("Reflection", -7.73), ("Recorded context", -5.01)):
        assert round(paired_contrast((rvec(m, "nine", "window") - rvec(m, "pad9", "window"))
                                     - (rvec(m, "nine", "global") - rvec(m, "pad9", "global")))["mean_pp"], 2) == did

    # Table 5 & Fig. 14 offset injection audit
    off = json.loads((d / "offset_audit.json").read_text(encoding="utf-8"))
    assert off["n_judgements_hydra"] == 8205 and off["n_judgements_bovifuse"] == 13675
    t5 = {(r["config"], r["axis"]): r for r in off["table5_800mG"]}
    assert (t5["zero_reflect", "+Y"]["before"], t5["zero_reflect", "+Y"]["after"], t5["zero_reflect", "+Y"]["between"]) == (1378, 0, 1378)
    assert (t5["reflect_zero", "+Y"]["before"], t5["reflect_zero", "+Y"]["after"], t5["reflect_zero", "+Y"]["between"]) == (1292, 1292, 0)
    assert (t5["reflect_reflect", "+Y"]["before"], t5["reflect_reflect", "+Y"]["after"], t5["reflect_reflect", "+Z"]["before"]) == (0, 0, 0)
    assert round(off["bovifuse_ema025_baseline_f1"], 2) == 76.47 and off["bovifuse_ema025_max_changes_up_to_800mG"] <= 1

    # Tables 4C, 6, 7A, 7B, 8A, 8B & Fig. 15 EMA continuity cross-check
    bt = json.loads((d / "bovifuse_tables.json").read_text(encoding="utf-8"))
    assert [r["diff_pp"] for r in bt["table4c_sensor_filter"]] == [2.95, 8.13, 9.96]
    t6 = {(r["input"], r["conv"], r["stats"], r["ema"]): r for r in bt["table6_components_5seed"]}
    assert t6["nine", "zero", False, 1.0]["lying_f1"] == 52.94
    assert t6["nine", "reflect", False, 1.0]["lying_f1"] == 74.32
    assert t6["nine", "reflect", True, 0.25]["lying_f1"] == 76.47
    assert t6["pad9", "reflect", True, 0.25]["lying_f1"] == 79.05

    ema_rows = load_rows(d / "ema_smoothing.csv")
    assert len(ema_rows) == 15
    ema_map = {(r["arm"], float(r["alpha"])): r for r in ema_rows}
    for arm in ("six", "pad9", "nine"):
        assert abs(float(ema_map[arm, 1.0]["lying_f1"]) - t6[arm, "reflect", True, 1.0]["lying_f1"]) < 0.01
        assert abs(float(ema_map[arm, 0.25]["lying_f1"]) - t6[arm, "reflect", True, 0.25]["lying_f1"]) < 0.01
    assert round(float(ema_map["nine", 1.0]["split_pct"]), 2) == 64.00
    assert round(float(ema_map["nine", 0.25]["split_pct"]), 2) == 18.18
    assert round(float(ema_map["nine", 0.25]["miss_pct"]), 2) == 8.73

    t7b = {(r["conv"], r["branch"]): r for r in bt["table7b_nine_10seed"]}
    assert round(t7b["zero", "all12"]["lying_f1"], 2) == 55.20
    assert round(t7b["reflect", "all12"]["lying_f1"], 2) == 77.65
    assert round(t7b["reflect", "all12"]["recall_same_cow_5fpr"], 2) == 76.98
    assert round(t7b["reflect", "none"]["recall_same_cow_5fpr"], 2) == 70.73
    assert round(t7b["reflect", "acc_mean"]["recall_same_cow_5fpr"], 2) == 76.77
    assert round(t7b["reflect", "gyro_mean"]["recall_same_cow_5fpr"], 2) == 71.34
    assert round(bt["table7b_contrasts_10seed"]["reflect_minus_zero_lying_f1"]["diff_pp"], 2) == 22.45
    assert round(bt["table7b_contrasts_10seed"]["all12_minus_none_5fpr_same_cow"]["diff_pp"], 2) == 6.25
    assert round(bt["table7b_contrasts_10seed"]["acc_minus_gyro_5fpr_same_cow"]["diff_pp"], 2) == 5.43

    bm = json.loads((d / "benchmarks.json").read_text(encoding="utf-8"))
    assert [round(r["equal_cow_macro"], 3) for r in bm["v2_models"]["records"]] == [0.569, 0.607, 0.671, 0.646]

    return {
        "eq1_unit_step_800mG_mG": [-199.90, 53.46],
        "cohorts": "V2=13632, Batch2=3834 (Primary-11=2735)",
        "baseline_mrh_lying_f1_loss_pp": -13.01,
        "boundary_interactions_pp": {"macro_f1": 1.29, "lying_f1": 3.39},
        "sensor_filter_mag_minus_inert_pp": [2.95, 8.13, 9.96],
        "table5_800mG_zero_reflect_posY_flips": {"before": 1378, "after": 0},
        "bovifuse_5seed_lying_f1_pct": {"zeros": 52.94, "reflect": 74.32, "bovifuse_ema025": 76.47, "pad9": 79.05},
        "bovifuse_10seed_lying_f1_pct": {"zeros": 55.20, "bovifuse": 77.65, "gain_pp": 22.45},
        "fixed_5pct_fpr_recall_gain_pp": {"all12_vs_none": 6.25, "acc_vs_gyro": 5.43},
        "ema_continuity_nine_pct": {"splits": [64.00, 18.18], "misses": [4.73, 8.73]},
    }
