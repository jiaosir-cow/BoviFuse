import csv
import json
import math
import warnings
from pathlib import Path
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy.signal import butter, sosfiltfilt
from scipy.stats import kurtosis, skew
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import RidgeClassifierCV
from sklearn.preprocessing import StandardScaler
from .metrics import evaluate_predictions
from .preprocess import oneway_eta2, scale_arm, spectral_metrics

ALPHAS = np.logspace(-3, 3, 10)
ARMS_6 = ("six_global", "pad9_global", "nine_global", "six_window", "pad9_window", "nine_window")
BOUNDARY_FILES = {
    "constant": ("X_tr_const.npy", "X_b2_const.npy"),
    "reflect": ("X_tr_reflect.npy", "X_b2_reflect.npy"),
    "context": ("X_tr_ctx50.npy", "X_b2_ctx50.npy"),
    "causal": ("X_tr_causal_past50.npy", "X_b2_causal_past50.npy"),
}


class _SparseScaler:
    def __init__(self, mask=True, exponent=4):
        self.mask = mask
        self.exponent = exponent
        self.mu = None
        self.sd = None

    def fit_transform(self, x):
        arr = np.maximum(np.asarray(x, dtype=np.float64), 0.0) ** 0.5
        eps = ((arr == 0.0).mean(axis=0) ** self.exponent) + 1e-8
        self.mu = arr.mean(axis=0) if self.mask else np.zeros(arr.shape[1])
        self.sd = arr.std(axis=0) + eps
        return ((arr - self.mu) / self.sd).astype(np.float32)

    def transform(self, x):
        arr = np.maximum(np.asarray(x, dtype=np.float64), 0.0) ** 0.5
        return ((arr - self.mu) / self.sd).astype(np.float32)


class ReflectHydra:
    def __init__(self, n_kernels=8, n_groups=64, dilations=(1, 2, 4, 8), conv_pad="reflect",
                 draws=None, mask_prob=0.0, seed=0):
        if conv_pad not in ("reflect", "zero"):
            raise ValueError(f"unsupported conv_pad: {conv_pad}")
        self.k = int(n_kernels)
        self.n_groups = int(n_groups)
        self.dilations = tuple(int(d) for d in dilations)
        self.conv_pad = conv_pad
        self.draws = draws
        self.mask_prob = float(mask_prob)
        self.seed = int(seed)
        self.h = None
        self.divisor = None
        self.weights = None
        self.channel_map = None

    def fit(self, x):
        arr = np.asarray(x)
        if arr.ndim != 3:
            raise ValueError("expected shape (N, C, T)")
        _, n_ch, length = arr.shape
        self.divisor = min(2, self.n_groups)
        self.h = self.n_groups // self.divisor
        m = self.draws if self.draws is not None else min(4, max(1, n_ch // 2))
        rng = np.random.default_rng(self.seed)
        n_d = len(self.dilations)
        w = rng.standard_normal((n_d, self.divisor, self.h, self.k, 9))
        w -= w.mean(axis=-1, keepdims=True)
        w /= np.maximum(np.abs(w).sum(axis=-1, keepdims=True), 1e-12)
        self.weights = w.astype(np.float64)
        cmap = rng.integers(0, n_ch, size=(n_d, self.divisor, self.h, m))
        if self.mask_prob > 0.0:
            drop = rng.random(cmap.shape) < self.mask_prob
            cmap = np.where(drop, -1, cmap)
        self.channel_map = cmap
        self._max_d = max(self.dilations)
        if length <= 4 * self._max_d:
            raise ValueError(f"sequence length {length} too short for max dilation {self._max_d}")
        return self

    def transform(self, x, batch_size=256, dtype=np.float32):
        arr = np.asarray(x, dtype=np.float64)
        n_ex = arr.shape[0]
        diff_x = np.diff(arr, axis=2) if self.divisor > 1 else None
        pad_mode = "reflect" if self.conv_pad == "reflect" else "constant"
        chunks = []
        for start in range(0, n_ex, batch_size):
            xb = arr[start : start + batch_size]
            db = diff_x[start : start + batch_size] if diff_x is not None else None
            bsz = xb.shape[0]
            zero_pad = np.zeros((bsz, 1, xb.shape[2]), dtype=np.float64)
            xb_ext = np.concatenate([xb, zero_pad], axis=1)
            db_ext = np.concatenate([db, zero_pad[:, :, :-1]], axis=1) if db is not None else None
            feats = []
            for di, d in enumerate(self.dilations):
                p = 4 * d
                for fi in range(self.divisor):
                    src_ext = xb_ext if fi == 0 else db_ext
                    cidx = self.channel_map[di, fi]
                    idx = np.where(cidx >= 0, cidx, src_ext.shape[1] - 1)
                    grouped = src_ext[:, idx, :].sum(axis=2)
                    padded = np.pad(grouped, ((0, 0), (0, 0), (p, p)), mode=pad_mode)
                    views = sliding_window_view(padded, 8 * d + 1, axis=2)[:, :, :, ::d]
                    resp = np.einsum("bhtl,hkl->bhkt", views, self.weights[di, fi], optimize=True)
                    mi = np.argmax(resp, axis=2)
                    mv = np.take_along_axis(resp, mi[:, :, None, :], axis=2)[:, :, 0, :]
                    ni = np.argmin(resp, axis=2)
                    cm = np.zeros((bsz, self.h, self.k), dtype=np.float64)
                    cn = np.zeros((bsz, self.h, self.k), dtype=np.float64)
                    b_ix = np.arange(bsz)[:, None, None]
                    h_ix = np.arange(self.h)[None, :, None]
                    np.add.at(cm, (b_ix, h_ix, mi), mv)
                    np.add.at(cn, (b_ix, h_ix, ni), 1.0)
                    feats.append(cm.reshape(bsz, -1))
                    feats.append(cn.reshape(bsz, -1))
            chunks.append(np.concatenate(feats, axis=1).astype(dtype))
        return np.concatenate(chunks, axis=0)


def inertial_stats(z, branch="all12"):
    u = np.asarray(z, dtype=np.float64)[:, :6, :]
    if branch == "none":
        return np.empty((u.shape[0], 0), dtype=np.float32)
    means = u.mean(axis=2)
    sds = u.std(axis=2)
    if branch == "acc_mean":
        out = means[:, :3]
    elif branch == "gyro_mean":
        out = means[:, 3:6]
    elif branch == "six_mean":
        out = means
    elif branch == "six_sd":
        out = sds
    elif branch == "all12":
        out = np.concatenate([means, sds], axis=1)
    else:
        raise ValueError(f"unsupported branch: {branch}")
    return out.astype(np.float32)


def ema_smooth(scores, segments=None, alpha=0.25):
    sc = np.asarray(scores, dtype=np.float64)
    if alpha >= 1.0:
        return sc.copy()
    if segments is None:
        segments = [list(range(len(sc)))]
    out = np.empty_like(sc, dtype=np.float64)
    for seg in segments:
        if not seg:
            continue
        state = sc[seg[0]].copy()
        out[seg[0]] = state
        for idx in seg[1:]:
            state = alpha * sc[idx] + (1.0 - alpha) * state
            out[idx] = state
    return out


class BoviFuse:
    def __init__(self, conv_pad="reflect", branch="all12", alpha=0.25, n_groups=64, n_kernels=8,
                 draws=None, mask_prob=0.0, alphas=ALPHAS, seed=0):
        self.conv_pad = conv_pad
        self.branch = branch
        self.alpha = float(alpha)
        self.n_groups = int(n_groups)
        self.n_kernels = int(n_kernels)
        self.draws = draws
        self.mask_prob = float(mask_prob)
        self.alphas = np.asarray(alphas, dtype=np.float64)
        self.seed = int(seed)
        self.mu_ = None
        self.sd_ = None
        self.hydra_ = None
        self.hydra_scaler_ = None
        self.stats_scaler_ = None
        self.clf_ = None

    def _standardise(self, x):
        return np.ascontiguousarray((np.asarray(x, dtype=np.float32) - self.mu_) / self.sd_, dtype=np.float32)

    def _features(self, z, fit=False):
        h = self.hydra_.fit(z).transform(z) if fit else self.hydra_.transform(z)
        hs = self.hydra_scaler_.fit_transform(h) if fit else self.hydra_scaler_.transform(h)
        if self.branch == "none":
            return hs
        j = inertial_stats(z, self.branch)
        js = self.stats_scaler_.fit_transform(j).astype(np.float32) if fit else self.stats_scaler_.transform(j).astype(np.float32)
        return np.concatenate([hs, js], axis=1)

    def fit(self, x, y):
        arr = np.asarray(x, dtype=np.float32)
        self.mu_ = arr.mean(axis=(0, 2), keepdims=True)
        self.sd_ = np.maximum(arr.std(axis=(0, 2), keepdims=True), np.float32(1e-6))
        z = self._standardise(arr)
        self.hydra_ = ReflectHydra(
            n_kernels=self.n_kernels, n_groups=self.n_groups, conv_pad=self.conv_pad,
            draws=self.draws, mask_prob=self.mask_prob, seed=self.seed,
        )
        self.hydra_scaler_ = _SparseScaler()
        self.stats_scaler_ = StandardScaler()
        feats = self._features(z, fit=True)
        self.clf_ = RidgeClassifierCV(alphas=self.alphas, class_weight="balanced").fit(feats, np.asarray(y, dtype=np.int64))
        return self

    def decision_function(self, x, segments=None, smooth=True):
        z = self._standardise(x)
        feats = self._features(z, fit=False)
        scores = np.asarray(self.clf_.decision_function(feats), dtype=np.float64)
        if scores.ndim == 1:
            scores = np.column_stack([-scores, scores])
        if smooth and self.alpha < 1.0:
            return ema_smooth(scores, segments=segments, alpha=self.alpha)
        return scores

    def predict(self, x, segments=None, smooth=True):
        scores = self.decision_function(x, segments=segments, smooth=smooth)
        return self.clf_.classes_[np.argmax(scores, axis=1)].astype(np.int64)


def _time_stats(x):
    q25, med, q75 = np.quantile(x, (0.25, 0.5, 0.75))
    sd = float(np.std(x))
    sk = float(skew(x, bias=False, nan_policy="omit")) if x.size >= 3 and sd >= 1e-12 else 0.0
    ku = float(kurtosis(x, fisher=True, bias=False, nan_policy="omit")) if x.size >= 4 and sd >= 1e-12 else 0.0
    return [
        float(np.mean(x)), sd, float(np.min(x)), float(np.max(x)), float(med), float(q75 - q25),
        float(np.sqrt(np.mean(x * x))), float(np.mean(np.abs(x))), float(np.median(np.abs(x - med))),
        float(np.max(x) - np.min(x)), sk if math.isfinite(sk) else 0.0, ku if math.isfinite(ku) else 0.0,
    ]


def _channel_features(x, fs):
    d = np.diff(x) if x.size > 1 else np.zeros(1)
    dstats = [float(np.mean(d)), float(np.std(d)), float(np.sqrt(np.mean(d * d))),
              float(np.mean(np.abs(d))), float(np.max(np.abs(d)))]
    xc = x - np.mean(x)
    win = np.hanning(len(xc)) if len(xc) > 1 else np.ones_like(xc)
    pw = np.abs(np.fft.rfft(xc * win)) ** 2
    fr = np.fft.rfftfreq(len(xc), d=1.0 / fs)
    if pw.size:
        pw[0] = 0.0
    tot = float(pw.sum())
    if tot <= 1e-18:
        dom = cen = ent = 0.0
    else:
        dom = float(fr[int(np.argmax(pw))])
        cen = float(np.sum(fr * pw) / tot)
        pn = pw / tot
        pos = pn[pn > 0]
        ent = float(-np.sum(pos * np.log(pos)) / math.log(max(len(pn), 2)))
    nyq = fs / 2.0
    bands = [
        float(pw[(fr >= lo) & (fr < min(hi, nyq))].sum() / tot) if tot > 0 and min(hi, nyq) > lo else 0.0
        for lo, hi in ((0.1, 0.5), (0.5, 2.0), (2.0, 5.0), (5.0, 10.0))
    ]
    return _time_stats(x) + dstats + [tot / max(len(x), 1), dom, cen, ent, *bands]


def extract_rf_features(windows, fs=25):
    sos = butter(2, min(0.3 / (fs / 2.0), 0.95), btype="lowpass", output="sos")
    padlen = 3 * (2 * sos.shape[0])
    rows = []
    for w in np.asarray(windows, dtype=np.float64):
        feats = [v for ch in w for v in _channel_features(ch, fs)]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            corr = np.nan_to_num(np.corrcoef(w), nan=0.0, posinf=0.0, neginf=0.0)
        feats.extend(float(corr[i, j]) for i in range(w.shape[0]) for j in range(i + 1, w.shape[0]))
        acc = w[:3].T
        if len(acc) > max(15, padlen + 1):
            static = sosfiltfilt(sos, acc, axis=0)
        else:
            static = np.repeat(acc.mean(0, keepdims=True), len(acc), axis=0)
        dyn = acc - static
        derived = [
            np.linalg.norm(acc, axis=1), np.linalg.norm(dyn, axis=1), np.sum(np.abs(dyn), axis=1),
            np.degrees(np.arctan2(static[:, 0], np.hypot(static[:, 1], static[:, 2]))),
            np.degrees(np.arctan2(static[:, 1], np.hypot(static[:, 0], static[:, 2]))),
            np.linalg.norm(w[3:6].T, axis=1),
        ]
        if w.shape[0] >= 9:
            derived.append(np.linalg.norm(w[6:9].T, axis=1))
        for s in derived:
            feats.extend(_time_stats(s))
        rows.append(np.nan_to_num(np.asarray(feats, dtype=np.float32), nan=0.0, posinf=1e6, neginf=-1e6))
    return np.stack(rows)


def _save_preds(path, meta, y_ev, yp):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["window_id", "cow", "primary", "y_true", "y_pred"])
        w.writerows([m["window_id"], m["cow"], bool(m["primary"]), int(yt), int(y)] for m, yt, y in zip(meta, y_ev, yp))


def _load_stage(stage_dir, boundary):
    sdir = Path(stage_dir)
    f1 = sdir / "farm1_gaoyou" / f"windows_25hz_{boundary}.npz"
    f2 = sdir / "farm2_nwafu" / f"windows_25hz_{boundary}.npz"
    if f1.is_file() and f2.is_file():
        with np.load(f1, allow_pickle=False) as z1, np.load(f2, allow_pickle=False) as z2:
            x_tr, y_tr = z1["X"], z1["y"].astype(np.int64)
            x_ev, y_ev = z2["X"], z2["y"].astype(np.int64)
        meta_path = sdir / "farm2_nwafu" / "meta.json"
        seg_path = sdir / "farm2_nwafu" / "causal_segments.json"
        return x_tr, y_tr, x_ev, y_ev, meta_path, (seg_path if seg_path.is_file() else None)
    f_tr, f_ev = BOUNDARY_FILES[boundary]
    x_tr = np.load(sdir / f_tr, allow_pickle=False)
    x_ev = np.load(sdir / f_ev, allow_pickle=False)
    y_tr = np.load(sdir / "y_tr.npy", allow_pickle=False).astype(np.int64)
    y_ev = np.load(sdir / "y_new.npy", allow_pickle=False).astype(np.int64)
    return x_tr, y_tr, x_ev, y_ev, sdir / "meta_new.json", None


def _run_model(stage_dir, out_dir, boundaries, arms, seeds, prefix, fit_predict):
    odir = Path(out_dir)
    results = {}
    for bd in boundaries:
        x_tr, y_tr, x_ev, y_ev, meta_path, _ = _load_stage(stage_dir, bd)
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        for arm in arms:
            z_tr, z_ev = scale_arm(x_tr, x_ev, arm)
            paths = []
            for seed, yp in fit_predict(z_tr, y_tr, z_ev, arm, seeds):
                p = odir / f"{prefix}_{arm}_{bd}_s{seed}.csv"
                _save_preds(p, meta, y_ev, yp)
                paths.append(p)
            results[f"{bd}:{arm}"] = evaluate_predictions(paths, meta_path)[1]["primary_11"]
    return results


def run_bovifuse(stage_dir, out_dir, boundaries=("causal",), arms=("nine_global", "six_global", "pad9_global"),
                 seeds=(0, 1, 2, 3, 4), conv_pad="reflect", branch="all12", alpha=0.25, segments_path=None):
    if segments_path is not None:
        segs = json.loads(Path(segments_path).read_text(encoding="utf-8"))
    else:
        auto_seg = Path(stage_dir) / "farm2_nwafu" / "causal_segments.json"
        segs = json.loads(auto_seg.read_text(encoding="utf-8")) if auto_seg.is_file() else None

    def fit_predict(z_tr, y_tr, z_ev, arm, sds):
        draws = 3 if arm.startswith("six_") else 4
        for s in sds:
            clf = BoviFuse(conv_pad=conv_pad, branch=branch, alpha=alpha, draws=draws, seed=s).fit(z_tr, y_tr)
            yield s, clf.predict(z_ev, segments=segs, smooth=(alpha < 1.0))

    return _run_model(stage_dir, out_dir, boundaries, arms, seeds, f"bovifuse_{conv_pad}_{branch}", fit_predict)


def run_rf(stage_dir, out_dir, boundaries=("constant", "reflect"), arms=ARMS_6, seeds=(0, 1, 2), n_jobs=4):
    def fit_predict(z_tr, y_tr, z_ev, arm, sds):
        ftr, fev = extract_rf_features(z_tr), extract_rf_features(z_ev)
        if arm.startswith("pad9_"):
            assert int(np.sum((ftr == 0.0).all(0) & (fev == 0.0).all(0))) == 108
        for s in sds:
            clf = RandomForestClassifier(n_estimators=500, max_features="sqrt", min_samples_leaf=2,
                                         random_state=s, n_jobs=n_jobs)
            yield s, clf.fit(ftr, y_tr).predict(fev).astype(np.int64)

    return _run_model(stage_dir, out_dir, boundaries, arms, seeds, "rf", fit_predict)


def run_mrh(stage_dir, out_dir, boundaries=("constant", "reflect"),
            arms=("six_global", "pad9_global", "nine_global"), seeds=(0, 1, 2), n_jobs=4):
    try:
        from aeon.classification.convolution_based._hydra import _SparseScaler as AeonSparseScaler
        from aeon.transformations.collection.convolution_based import MultiRocket
        from aeon.transformations.collection.convolution_based._hydra import HydraTransformer
    except ImportError as exc:
        raise RuntimeError("MRH recomputation requires aeon, torch, and numba") from exc

    def fit_predict(z_tr, y_tr, z_ev, _arm, sds):
        for s in sds:
            th = HydraTransformer(n_kernels=8, n_groups=64, n_jobs=n_jobs, random_state=s)
            tm = MultiRocket(n_jobs=n_jobs, random_state=s)
            sh, sm = AeonSparseScaler(), StandardScaler(copy=False)
            xtr = np.concatenate([np.asarray(sh.fit_transform(th.fit_transform(z_tr)), np.float32),
                                  np.asarray(sm.fit_transform(tm.fit_transform(z_tr)), np.float32)], axis=1)
            xev = np.concatenate([np.asarray(sh.transform(th.transform(z_ev)), np.float32),
                                  np.asarray(sm.transform(tm.transform(z_ev)), np.float32)], axis=1)
            yield s, RidgeClassifierCV(alphas=ALPHAS, class_weight="balanced").fit(xtr, y_tr).predict(xev).astype(np.int64)

    return _run_model(stage_dir, out_dir, boundaries, arms, seeds, "mrh", fit_predict)


def run_spectral(stage_dir, boundaries=("constant", "reflect", "context")):
    out = {}
    for bd in boundaries:
        x_tr, _, x_ev, _, meta_path, _ = _load_stage(stage_dir, bd)
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        prim = np.array([bool(m["primary"]) for m in meta])
        mask = prim & np.array([m["code"] == "LYING" for m in meta])
        cows = np.array([str(m["cow"]) for m in meta])
        codes = np.array([str(m["code"]) for m in meta])
        _, z_ev = scale_arm(x_tr, x_ev, "nine_global")
        out[bd] = {
            "mag_z": spectral_metrics(z_ev[mask, 6:9, :]),
            "acc_z": spectral_metrics(z_ev[mask, 0:3, :]),
            "mag_mean_eta2_cow": oneway_eta2(x_ev[prim, 6:9, :].mean(2), cows[prim]),
            "mag_mean_eta2_class": oneway_eta2(x_ev[prim, 6:9, :].mean(2), codes[prim]),
        }
    return out
