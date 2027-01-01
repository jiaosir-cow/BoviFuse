import json
from itertools import combinations
from pathlib import Path
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap, LogNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Patch, Rectangle
from matplotlib.ticker import MaxNLocator
from scipy.signal import resample_poly
from .metrics import load_rows

# Unified palette matching the final manuscript
G, R, P, O = "#3B7059", "#975636", "#715D7D", "#C8A96B"
G_FILL, R_FILL, P_FILL = "#648B76", "#B37853", "#857391"
G_PALE, R_PALE, P_PALE = "#DDE9DF", "#F0DFD2", "#E4DDE8"
G_MID = "#96B29E"
K, AXIS, GRAY, GRID, BAND = "#111111", "#393935", "#5A605C", "#DDDED8", "#F2F1EA"

SAGE = LinearSegmentedColormap.from_list("sage", ["#FCFCF9", "#DDE9DF", "#96B29E", "#3B7059"])
BUBBLE = LinearSegmentedColormap.from_list("foliage", ["#EEF3EE", "#CADBCD", "#648B76", "#345E4D"])

ALL_FIGURES = [
    "Trace_STANDING", "Trace_LYING", "Trace_WALKING", "Trace_FEEDING",
    "Fig04_cohort_support_splits", "Fig05_real_signals", "Fig07_v2_state_models",
    "Fig08_v2_normalisation", "Fig09_baseline_collapse_and_lying_flow", "Fig10_resampling_stft",
    "Fig11_resampling_boundary_audit", "Fig12_mag_ablation_and_boundary_control",
    "Fig13_cross_scope_sensitivity", "Fig14_offset", "Fig15_smoothing",
]


def _setup():
    avail = {f.name for f in font_manager.fontManager.ttflist}
    serif = next((x for x in ("Times New Roman", "Liberation Serif", "STIXGeneral", "DejaVu Serif") if x in avail), "DejaVu Serif")
    mpl.rcParams.update({
        "font.family": serif, "font.size": 8.2, "mathtext.fontset": "stix",
        "axes.linewidth": 0.55, "axes.edgecolor": AXIS, "axes.labelcolor": K, "text.color": K,
        "xtick.color": AXIS, "ytick.color": AXIS, "xtick.labelcolor": K, "ytick.labelcolor": K,
        "xtick.major.width": 0.5, "ytick.major.width": 0.5, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
        "legend.frameon": False, "pdf.fonttype": 42, "savefig.facecolor": "white", "axes.unicode_minus": True,
    })


def _save(fig, out, stem, dpi=260, pdf=True):
    if pdf:
        fig.savefig(out / f"{stem}.pdf", metadata={"CreationDate": None})
    fig.savefig(out / f"{stem}.png", dpi=dpi)
    plt.close(fig)


def _ax(ax, grid="y", box=False, title=None, pad=5):
    if not box:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    ax.set_axisbelow(True)
    if grid:
        ax.grid(axis=grid, color=GRID, lw=0.42)
    if title:
        ax.set_title(title, loc="left", fontweight="bold", fontsize=8.8, pad=pad)


def _heat(ax, mat, xlabels, ylabels, fmt="{:.3f}", vmin=0.0, vmax=1.0, colmax=False, fs=7.8, white=0.72):
    arr = np.asarray(mat, dtype=float)
    cm = SAGE.copy()
    cm.set_bad("#EAE8E1")
    ax.imshow(np.ma.masked_invalid(arr), aspect="auto", cmap=cm, vmin=vmin, vmax=vmax)
    ax.set_xticks(range(len(xlabels)), xlabels, fontsize=fs)
    ax.set_yticks(range(len(ylabels)), ylabels, fontsize=fs)
    ax.xaxis.tick_top()
    ax.tick_params(length=0, pad=3)
    cmax = np.nanmax(arr, axis=0) if colmax else None
    for i in range(arr.shape[0]):
        for j in range(arr.shape[1]):
            v = arr[i, j]
            if np.isnan(v):
                ax.text(j, i, "–", ha="center", va="center", color=GRAY, fontsize=fs)
            else:
                norm = (v - vmin) / max(vmax - vmin, 1e-12)
                bold = colmax and abs(v - cmax[j]) < 1e-12
                ax.text(j, i, fmt.format(v), ha="center", va="center", fontsize=fs,
                        fontweight="bold" if bold else "normal", color="white" if norm > white else K)
    for x in np.arange(arr.shape[1] - 1) + 0.5:
        ax.axvline(x, color="white", lw=0.8)
    for y in np.arange(arr.shape[0] - 1) + 0.5:
        ax.axhline(y, color="white", lw=0.8)


def _plot_signals(d, out, want):
    rows = load_rows(d / "signals_50hz.csv")
    keys = list(rows[0])[5:]
    x50 = np.array([[r[k] for k in keys] for r in rows], dtype=np.float32).reshape(4, 250, 9)
    x25 = resample_poly(x50, 1, 2, axis=1, padtype="constant")
    names = [r["behaviour"] for r in rows[::250]]
    t50, t25 = np.arange(250) / 50.0, np.arange(125) / 25.0

    for i, tag in enumerate(names):
        if want and f"Trace_{tag}" not in want:
            continue
        fig, axs = plt.subplots(3, 1, figsize=(3.45, 1.42), sharex=True)
        fig.subplots_adjust(left=0.22, right=0.97, top=0.96, bottom=0.16, hspace=0.16)
        specs = (
            ("Acc. (g)", (-1.45, 1.08), [-1, 0, 1]),
            ("Gyro (°/s)", (-82, 82), [-70, 0, 70]),
            ("Mag. (G)", (-0.42, 0.42), [-0.35, 0, 0.35]),
        )
        for j, (lab, lim, ticks) in enumerate(specs):
            axs[j].axhline(0, color="#D3D0C7", lw=0.4)
            for k, c in enumerate((G, R, P)):
                axs[j].plot(t25, x25[i, :, j * 3 + k], color=c, lw=0.72)
            axs[j].set(xlim=(0, 5), ylim=lim, yticks=ticks, xticks=range(6))
            axs[j].tick_params(labelsize=6.8, pad=1.2, length=2, direction="in")
            axs[j].set_ylabel(lab, fontsize=7.0, rotation=0, ha="right", va="center", labelpad=5)
        axs[-1].set_xlabel("Time (s)", fontsize=7.2, labelpad=1.5)
        _save(fig, out, f"Trace_{tag}")

    if not want or "Fig05_real_signals" in want:
        fig, ax = plt.subplots(figsize=(3.35, 2.15))
        fig.subplots_adjust(left=0.16, right=0.97, top=0.86, bottom=0.19)
        v, u = x50[2, :, 0], x25[2, :, 0]
        ax.plot(t50, v, color=K, lw=0.8, label="Recorded, 50 Hz")
        ax.plot(t25, u, color=R, ls="--", marker="o", ms=2.1, mfc="white", mew=0.45, lw=0.7, label="Resampled, 25 Hz")
        ax.set(xlim=(0, 5), ylim=(-1.5, 1.35), xlabel="Time (s)", ylabel="Acceleration along X (g)")
        ax.tick_params(direction="in")
        fig.legend(*ax.get_legend_handles_labels(), ncol=2, loc="upper center", bbox_to_anchor=(0.55, 0.99), fontsize=7.9)
        sel = (t50 >= 4.44) & (t50 <= 4.96)
        ins = ax.inset_axes([0.56, 0.63, 0.40, 0.32], facecolor=BAND)
        ins.plot(t50, v, color=K, lw=0.75)
        ins.plot(t25, u, color=R, ls="--", marker="o", ms=2.0, mfc="white", mew=0.4, lw=0.65)
        ins.set(xlim=(4.44, 4.96), ylim=(v[sel].min() - 0.08, v[sel].max() + 0.08), xticks=[4.5, 4.7, 4.9])
        ins.yaxis.set_major_locator(MaxNLocator(2))
        ins.tick_params(labelsize=6.3, length=1.6, pad=1, direction="in")
        ax.indicate_inset_zoom(ins, edgecolor=AXIS, lw=0.6, alpha=0.9)
        _save(fig, out, "Fig05_real_signals")


def _plot_cohorts(d, out, want):
    if want and "Fig04_cohort_support_splits" not in want:
        return
    coh = json.loads((d / "cohorts.json").read_text(encoding="utf-8"))
    b2 = coh["batch2"]
    fig = plt.figure(figsize=(7.2, 3.85))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.05, 1.15, 1.25], left=0.075, right=0.985, top=0.81, bottom=0.22, wspace=0.35)

    ax1 = fig.add_subplot(gs[0])
    mat = np.array(coh["v2_mat"], float)
    cm = SAGE.copy()
    cm.set_bad("#EAE8E1")
    im = ax1.imshow(np.ma.masked_equal(mat, 0), cmap=cm, norm=LogNorm(1, 5000), aspect="auto")
    ax1.set_xticks(range(4), ["Stand", "Lie", "Walk", "Feed"], fontsize=7.5)
    ax1.xaxis.tick_top()
    ax1.set_yticks(range(8), coh["v2_cows"], fontsize=7.3)
    ax1.tick_params(length=0, pad=3)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            v = int(mat[i, j])
            ax1.text(j, i, str(v), ha="center", va="center", fontsize=7.3,
                     fontweight="bold" if v else "normal", color="white" if v >= 350 else (K if v else GRAY))
    for x in np.arange(3) + 0.5:
        ax1.axvline(x, color="white", lw=0.8)
    for y0 in np.arange(7) + 0.5:
        ax1.axhline(y0, color="white", lw=0.8)
    cax = fig.add_axes([0.075, 0.125, 0.245, 0.023])
    cb = fig.colorbar(im, cax=cax, orientation="horizontal", ticks=[1, 10, 100, 1000, 5000])
    cb.ax.set_xticklabels(["1", "10", "100", "1000", "5000"], fontsize=6.7)
    cb.ax.set_xlabel("Windows (log scale)", fontsize=7.1, labelpad=1.5)

    ax2 = fig.add_subplot(gs[1])
    _ax(ax2, grid="x")
    y = np.array([i + (0.6 if i >= 11 else 0.0) for i in range(20)])
    ly, st, wk = [np.array([r[k] for r in b2]) for k in ("lying_win", "stand_win", "walk_win")]
    ax2.barh(y, ly, height=0.68, color=G, label="Lying")
    ax2.barh(y, st, left=ly, height=0.68, color=R, label="Standing")
    ax2.barh(y, wk, left=ly + st, height=0.68, color=P_FILL, label="Walking")
    for yy, tot in zip(y, [r["total_win"] for r in b2]):
        ax2.text(tot + 16, yy, str(tot), va="center", ha="left", fontsize=6.9, color=K, fontweight="bold")
    ax2.invert_yaxis()
    ax2.axhline(10.8, color=GRAY, lw=0.7, ls="--")
    ax2.text(1060, 5.2, "Primary-11\n2,735 windows", ha="right", va="center", fontsize=7.1, color=G, fontweight="bold")
    ax2.text(1060, 16.0, "Partial-9\n1,099 windows", ha="right", va="center", fontsize=7.1, color=R, fontweight="bold")
    ax2.set_yticks(y, [f"Cow {r['cow_number']}" + ("†" if r["shared_s1"] else "") for r in b2], fontsize=6.7)
    ax2.set(xlim=(0, 1140), xticks=[0, 250, 500, 750, 1000], xlabel="5 s windows")
    ax2.legend(ncol=3, loc="lower center", bbox_to_anchor=(0.48, 1.005), fontsize=7.1, handlelength=1.0, columnspacing=0.8)

    ax3 = fig.add_subplot(gs[2])
    fills = {"T": BAND, "E": G_PALE, "X": R_PALE, "R": P_PALE, "-": "#FAFAF8"}
    inks = {"T": AXIS, "E": G, "R": P, "X": R, "-": "#8B8981"}
    ax3.set(xlim=(0, 8), ylim=(7, 0))
    for i, row in enumerate(coh["grid"]):
        for j, tag in enumerate(row):
            ax3.add_patch(Rectangle((j, i), 1, 1, fc=fills[tag], ec="white", lw=0.8))
            ax3.text(j + 0.5, i + 0.5, "–" if tag == "-" else tag, ha="center", va="center", fontsize=7.5,
                     fontweight="bold" if tag in "ERX" else "normal", color=inks[tag])
    ax3.axvline(4, color=GRAY, lw=0.8)
    for k in (3, 5):
        ax3.axhline(k, color=GRAY, lw=0.6, ls="--")
    ax3.set_xticks(np.arange(8) + 0.5, coh["cols"], fontsize=7.1)
    ax3.xaxis.tick_top()
    ax3.set_yticks(np.arange(7) + 0.5, coh["protocols"], fontsize=7.2)
    ax3.tick_params(length=0, pad=3)
    ax3.legend(
        handles=[Patch(fc=fills[k], ec="#AAA79B", lw=0.4, label=s) for k, s in (("T", "Train"), ("E", "Test"), ("R", "Six roles"), ("X", "Excluded"))],
        ncol=2, loc="upper center", bbox_to_anchor=(0.48, -0.025), fontsize=7.0, handlelength=1.0, columnspacing=0.9,
    )
    for x, t in ((0.075, "(a)  Source cohort (V2)"), (0.395, "(b)  Test cohort (Batch 2)"), (0.695, "(c)  Evaluation splits")):
        fig.text(x, 0.94, t, fontweight="bold", fontsize=8.8)
    fig.text(0.015, 0.015, "* V1 shared within V2    † S1 shared across cohorts    Others = C, D, E, F, H", fontsize=7.0, color=GRAY)
    _save(fig, out, "Fig04_cohort_support_splits")


def _plot_benchmarks(d, out, want):
    bm = json.loads((d / "benchmarks.json").read_text(encoding="utf-8"))
    recs, classes = bm["v2_models"]["records"], bm["v2_models"]["classes"]
    models = [r["model"] for r in recs]

    if not want or "Fig07_v2_state_models" in want:
        fig, ax = plt.subplots(figsize=(3.4, 2.0))
        fig.subplots_adjust(left=0.19, right=0.98, top=0.85, bottom=0.05)
        _heat(ax, [r["class_f1"] + [r["equal_cow_macro"]] for r in recs], classes + ["Mean"], models, colmax=True, fs=8.0)
        ax.axvline(3.5, color=K, lw=0.8)
        _save(fig, out, "Fig07_v2_state_models")

    if not want or "Fig08_v2_normalisation" in want:
        # Compact 50-version layout: Lying and Feeding F1 change (9 minus 6 axes)
        delta = np.asarray(bm["v2_norm"]["class_deltas_pp"])  # rows: global A, global B, window A, window B; cols: S, L, W, F
        fig, ax = plt.subplots(figsize=(3.35, 2.15))
        fig.subplots_adjust(left=0.145, right=0.98, top=0.84, bottom=0.22)
        _ax(ax)
        ax.axhline(0, color=AXIS, lw=0.65, zorder=2)
        ax.axvline(1.75, color=GRID, lw=0.7, zorder=1)
        centres = [0.45, 1.30, 2.20, 3.05]
        vals_a = [delta[0, 1], delta[0, 3], delta[2, 1], delta[2, 3]]
        vals_b = [delta[1, 1], delta[1, 3], delta[3, 1], delta[3, 3]]
        dx, bw = 0.17, 0.30
        for cx, va, vb, show_lbl in zip(centres, vals_a, vals_b, (False, True, False, True)):
            ax.bar(cx - dx, va, width=bw, fc="#A6C0AC", ec=G, lw=0.55, zorder=3)
            ax.bar(cx + dx, vb, width=bw, fc=R, ec=R, lw=0.55, zorder=3)
            if show_lbl or abs(va) < 0.1:
                ax.text(cx - dx, va + (1.6 if va >= 0 else -1.8), f"{va:+.2f}".replace("-", "−"),
                        ha="center", va="bottom" if va >= 0 else "top", fontsize=7.0, color=K,
                        bbox={"fc": "white", "ec": "none", "pad": 0.4})
            if show_lbl:
                ax.text(cx + dx, vb + (1.6 if vb >= 0 else -1.8), f"{vb:+.2f}".replace("-", "−"),
                        ha="center", va="bottom" if vb >= 0 else "top", fontsize=7.0, color=K,
                        bbox={"fc": "white", "ec": "none", "pad": 0.4})
        ax.set(xlim=(-0.05, 3.55), ylim=(-52, 48), yticks=[-40, -20, 0, 20, 40], xticks=centres,
               xticklabels=["Lying", "Feeding", "Lying", "Feeding"])
        ax.tick_params(axis="x", length=0, pad=3, labelsize=7.9)
        ax.set_title("F1 change (pp)", loc="left", fontweight="bold", fontsize=8.4, pad=7)
        for xc, tag in ((0.875, "Global scaling"), (2.625, "Window normalisation")):
            ax.plot([xc - 0.72, xc + 0.72], [-0.15, -0.15], transform=ax.get_xaxis_transform(), clip_on=False, c=AXIS, lw=0.55)
            ax.text(xc, -0.25, tag, ha="center", va="center", transform=ax.get_xaxis_transform(), fontsize=7.9, fontweight="bold")
        ax.legend(handles=[Patch(fc="#A6C0AC", ec=G, lw=0.55, label="Cow A"), Patch(fc=R, ec=R, lw=0.55, label="Cow B")],
                  ncol=2, loc="lower right", bbox_to_anchor=(1.0, 1.01), fontsize=7.8, handlelength=1.1, columnspacing=1.0)
        _save(fig, out, "Fig08_v2_normalisation")

    if not want or "Fig09_baseline_collapse_and_lying_flow" in want:
        data = bm["lying_flow"]["outcomes"]
        fig, ax = plt.subplots(figsize=(3.4, 2.35))
        fig.subplots_adjust(left=0.155, right=0.98, top=0.84, bottom=0.22)
        _ax(ax, box=True)
        x, bot = np.array([0, 1, 2, 3.5, 4.5, 5.5]), np.zeros(6)
        for k, col, lab in (("correct_lying_pct", G, "Lying"), ("as_standing_pct", R, "Standing"), ("as_walking_pct", P_FILL, "Walking")):
            v = np.array([r[k] for r in data])
            ax.bar(x, v, bottom=bot, color=col, width=0.76, label=lab)
            if lab != "Walking":
                for xx, val, b in zip(x, v, bot):
                    ax.text(xx, b + val / 2, f"{val:.1f}", color="white", ha="center", va="center", fontsize=7.6)
            bot += v
        ax.set(xlim=(-0.6, 6.1), ylim=(0, 100), xticks=x, yticks=range(0, 101, 20), ylabel="True lying windows (%)")
        ax.set_xticklabels(["6-axis", "Pad9", "9-axis"] * 2, fontsize=7.4)
        ax.tick_params(axis="x", length=0)
        for xc, tag in ((1.0, "Global scaling"), (4.5, "Window scaling")):
            ax.plot([xc - 1.35, xc + 1.35], [-0.15, -0.15], transform=ax.get_xaxis_transform(), clip_on=False, c=K, lw=0.55)
            ax.text(xc, -0.25, tag, ha="center", va="center", transform=ax.get_xaxis_transform(), fontsize=8.0)
        fig.legend(*ax.get_legend_handles_labels(), ncol=3, loc="upper center", bbox_to_anchor=(0.55, 0.99), fontsize=8.0)
        _save(fig, out, "Fig09_baseline_collapse_and_lying_flow")


def _plot_resampling(d, out, want):
    if not want or "Fig10_resampling_stft" in want:
        v = json.loads((d / "stft_example.json").read_text(encoding="utf-8"))
        fig = plt.figure(figsize=(6.9, 3.45))
        for i, (k, lab, c) in enumerate((("constant", "Zero extension", R), ("reflect", "Reflection", G))):
            ax1 = fig.add_axes([0.09 + i * 0.435, 0.785, 0.39, 0.145])
            ax1.set_title(f"({'ab'[i]})  {lab}", loc="left", fontweight="bold", fontsize=8.8, pad=4)
            ax1.plot(v["time_s"], v["deviation_G"][k], color=c, lw=0.82)
            for u in (0.0, 4.6):
                ax1.axvspan(u, u + 0.4, fc=BAND, alpha=0.85, zorder=0)
            ax1.set(xlim=(0, 5), ylim=(-0.155, 0.061), yticks=[-0.1, 0])
            ax1.tick_params(labelbottom=False, labelleft=(i == 0), direction="in")
            if i == 0:
                ax1.set_ylabel("ΔY (G)")
            ax2 = fig.add_axes([0.09 + i * 0.435, 0.52, 0.39, 0.245])
            spec = v["STFT"]
            im = ax2.pcolormesh(spec["time_s"], spec["frequency_Hz"], np.asarray(spec["db"][k]),
                                vmin=-105, vmax=-35, cmap="inferno", shading="nearest", rasterized=True)
            ax2.axhline(3, lw=0.55, color="white", ls="--")
            ax2.set(xlim=(0, 5), ylim=(0, 12.5), xlabel="Time (s)", yticks=[0, 3, 6, 9, 12])
            ax2.tick_params(labelleft=(i == 0), direction="in")
            if i == 0:
                ax2.set_ylabel("Frequency (Hz)")
        cax = fig.add_axes([0.925, 0.52, 0.014, 0.245])
        fig.colorbar(im, cax=cax, ticks=[-105, -70, -35]).ax.tick_params(labelsize=7.2)
        cax.set_title("dB", fontsize=7.6, pad=3)
        ax3 = fig.add_axes([0.09, 0.115, 0.825, 0.215])
        ax3.set_title("(c)  Power spectral density", loc="left", fontweight="bold", fontsize=8.8, pad=5)
        ff = np.asarray(v["PSD"]["frequency_Hz"])[1:]
        for k, lab, c, lw, ls, mk in (
            ("constant", "Zero extension", R, 0.95, "-", ""),
            ("reflect", "Reflection", G, 0.85, "--", ""),
            ("context", "Recorded context", K, 0.0, "none", "o"),
        ):
            ax3.plot(ff, 10 * np.log10(np.asarray(v["PSD"]["PSD_G2_per_Hz"][k])[1:]),
                     color=c, lw=lw, ls=ls, marker=mk, ms=2.6, mfc="none", mew=0.5, label=lab)
        ax3.axvline(3, color=GRAY, lw=0.6, ls="--")
        ax3.set(xlim=(0, 12.5), ylim=(-95, -35), xlabel="Frequency (Hz)", ylabel="dB re 1 G²/Hz")
        ax3.tick_params(direction="in")
        ax3.legend(loc="lower right", bbox_to_anchor=(1.0, 1.02), ncol=3, fontsize=7.6)
        _save(fig, out, "Fig10_resampling_stft")

    if not want or "Fig11_resampling_boundary_audit" in want:
        dev = (resample_poly(np.ones(250), 1, 2, padtype="constant") - 1.0) * 100.0
        fig, ax = plt.subplots(figsize=(3.4, 2.35))
        fig.subplots_adjust(left=0.165, right=0.97, top=0.84, bottom=0.18)
        _ax(ax)
        ax.axhline(0, ls="--", color=GRAY, lw=0.75, zorder=1)
        for j, (vals, col, lab) in enumerate(((dev[:10], R, "Zero, start"), (dev[-10:][::-1], G, "Zero, end"))):
            ax.bar(np.arange(10) + (j - 0.5) * 0.35, vals, width=0.31, color=col, label=lab, zorder=3)
        ax.annotate("−24.99%", (-0.17, dev[0]), xytext=(1.0, -23.2), color=R, fontsize=8.0, va="center",
                    arrowprops={"arrowstyle": "->", "lw": 0.6, "color": R})
        ax.annotate("+6.68%", (0.17, dev[-1]), xytext=(1.8, 7.8), color=G, fontsize=8.0, va="center",
                    arrowprops={"arrowstyle": "->", "lw": 0.6, "color": G})
        ax.add_patch(Rectangle((3.55, -1.8), 5.9, 3.6, lw=0.55, ec=AXIS, fc=BAND, alpha=0.85, zorder=1.5))
        ax.set(xlim=(-0.6, 9.6), ylim=(-28.2, 10.2), xticks=range(10), yticks=[-25, -20, -15, -10, -5, 0, 5, 10],
               xlabel="Samples from the nearest edge", ylabel="Deviation from unit input (%)")
        ins = ax.inset_axes([0.41, 0.16, 0.57, 0.42], facecolor="#FAFAF8")
        ins.axhline(0, color=GRAY, ls="--", lw=0.55)
        for j, (vals, col) in enumerate(((dev[:10], R), (dev[-10:][::-1], G))):
            ins.bar(np.arange(4, 10) + (j - 0.5) * 0.35, vals[4:], width=0.31, color=col, zorder=2)
        ins.set(xlim=(3.55, 9.45), ylim=(-1.65, 1.65), yticks=[-1, 0, 1], xticks=range(4, 10))
        ins.tick_params(labelsize=6.9, pad=1.2, length=2)
        for sp in ins.spines.values():
            sp.set(color=AXIS, linewidth=0.45)
        fig.legend(
            handles=[Patch(fc=R, label="Zero, start"), Patch(fc=G, label="Zero, end"), Line2D([], [], color=GRAY, ls="--", lw=0.8, label="Reflection")],
            ncol=3, loc="upper center", bbox_to_anchor=(0.54, 0.99), fontsize=7.6, handlelength=1.4, columnspacing=1.0,
        )
        _save(fig, out, "Fig11_resampling_boundary_audit")


def _plot_ablation_and_cows(d, out, want):
    bm = json.loads((d / "benchmarks.json").read_text(encoding="utf-8"))["magnetic"]
    if not want or "Fig12_mag_ablation_and_boundary_control" in want:
        labels, obs = ["Six axes", "Global", "Centred", "Scaled"], load_rows(d / "paired_counts.csv")
        perc = np.zeros((4, 4))
        for i, j in combinations(range(4), 2):
            perc[i, j] = perc[j, i] = 100.0 * float(np.mean([int(r["disagree"]) / 1962.0 for r in obs if r["first"] == labels[i] and r["second"] == labels[j]]))
        fig = plt.figure(figsize=(6.9, 2.95))
        fig.text(0.02, 0.93, "(a)  Prediction disagreement", fontweight="bold", fontsize=9.2)
        ax = fig.add_axes([0.045, 0.14, 0.30, 0.71], xlim=(0, 4), ylim=(4, 0))
        ax.axis("off")
        for j in range(4):
            for k in range(4):
                ax.add_patch(Rectangle((k, j), 1, 1, fc=BAND if j == k else "white", ec="#C5CABC", lw=0.55, clip_on=False))
                if j == k:
                    ax.text(k + 0.5, j + 0.5, "Six axes" if j == 0 else f"9-axis\n{labels[j]}", ha="center", va="center", fontsize=7.9, fontweight="bold")
                elif j > k:
                    ax.text(k + 0.5, j + 0.5, f"{perc[j, k]:.1f}%", ha="center", va="center", fontsize=8.8)
                else:
                    ax.add_patch(Circle((k + 0.5, j + 0.5), 0.37 * np.sqrt(perc[j, k] / 20.0), fc=BUBBLE(perc[j, k] / 20.0), ec="none"))
        cb = mpl.colorbar.ColorbarBase(fig.add_axes([0.365, 0.14, 0.015, 0.71]), cmap=BUBBLE, norm=mpl.colors.Normalize(0, 20), ticks=[0, 5, 10, 15, 20])
        cb.ax.set_yticklabels(["0%", "5%", "10%", "15%", "20%"], fontsize=7.6)
        cb.outline.set_visible(False)
        fig.text(0.195, 0.045, "Different labels on the same windows", ha="center", fontsize=8.0)

        fig.text(0.46, 0.93, "(b)  Lying recall with nine axes", fontweight="bold", fontsize=9.2)
        ax2 = fig.add_axes([0.545, 0.17, 0.43, 0.59])
        _ax(ax2)
        val = np.asarray(bm["b"]["pooled_lying_recall_pct"])[:, :3]
        for j, (name, col) in enumerate(zip(("Global", "Centred", "Scaled"), (R, P, G))):
            x = np.arange(3) + (j - 1) * 0.25
            ax2.bar(x, val[j], width=0.22, color=col, label=name)
            for xx, vv in zip(x, val[j]):
                ax2.text(xx, vv + 1.2, f"{vv:.1f}", ha="center", va="bottom", fontsize=7.4, color=col)
        ax2.set(ylim=(0, 66), xlim=(-0.55, 2.55), xticks=range(3), xticklabels=["Low", "Middle", "High"],
                yticks=range(0, 61, 15), ylabel="Recall (%)", xlabel="Magnetic variability")
        ax2.tick_params(axis="x", length=0)
        ax2.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.22), fontsize=8.2)
        _save(fig, out, "Fig12_mag_ablation_and_boundary_control")

    if not want or "Fig13_cross_scope_sensitivity" in want:
        rows = load_rows(d / "per_cow.csv")
        fig, axs = plt.subplots(2, 1, figsize=(3.4, 3.25), sharex=True)
        fig.subplots_adjust(left=0.15, right=0.97, top=0.86, bottom=0.11, hspace=0.20)
        for i, (met, ylab) in enumerate((("macro_f1", "Macro-F1"), ("lying_f1", "Lying F1"))):
            grp = [r for r in rows if r["metric"] == met]
            _ax(axs[i])
            series = (
                ("six_global_constant", P_PALE, P, "6-axis zero"),
                ("six_global_reflect", P, P, "6-axis reflect"),
                ("nine_global_constant", R_PALE, R, "9-axis zero"),
                ("nine_global_reflect", R, R, "9-axis reflect"),
            )
            for j, (ck, fc, ec, lab) in enumerate(series):
                axs[i].bar(np.arange(11) + (j - 1.5) * 0.20, [float(r[ck]) for r in grp], width=0.18, fc=fc, ec=ec, lw=0.48, label=lab)
            axs[i].set(ylim=(0, 1.04), xlim=(-0.6, 10.6), yticks=[0, 0.25, 0.5, 0.75, 1.0], xticks=range(11), ylabel=ylab)
            axs[i].tick_params(axis="x", length=0)
            if i == 1:
                axs[i].set_xticklabels([f"{r['cow_number']}†" if r["cow_number"] == "8" else r["cow_number"] for r in grp], fontsize=7.6)
                axs[i].set_xlabel("Cow number")
        fig.legend(*axs[0].get_legend_handles_labels(), ncol=2, loc="upper center", bbox_to_anchor=(0.55, 0.99), fontsize=7.9, columnspacing=1.5)
        _save(fig, out, "Fig13_cross_scope_sensitivity")


def _plot_offset(d, out, want):
    if want and "Fig14_offset" not in want:
        return
    off = json.loads((d / "offset_audit.json").read_text(encoding="utf-8"))
    doses = off["doses_mG"]
    cfgs = ("zero_zero", "zero_reflect", "reflect_zero", "reflect_reflect")
    pkeys = ("common_before", "common_after", "cow_before", "cow_after")
    curves = np.array([[off["curves"][c][p]["flip_pct"] for p in pkeys] for c in cfgs])
    mat800 = curves[:, :, -1]

    dirs = ("pos_X", "neg_X", "pos_Y", "neg_Y", "pos_Z", "neg_Z")
    axes_lbl = ["+X", "−X", "+Y", "−Y", "+Z", "−Z"]
    zr = off["cardinal_800mG_zero_reflect"]
    pre = np.array([zr[k]["changed_before_pct"] for k in dirs])
    mean = np.array([zr[k]["diff_pp"] for k in dirs])
    lo = np.array([zr[k]["ci95"][0] for k in dirs])
    hi = np.array([zr[k]["ci95"][1] for k in dirs])

    W, H = 6.85 * 72, 268.0
    fig = plt.figure(figsize=(W / 72, H / 72))

    def box(x, y, w, h):
        return fig.add_axes([x / W, 1.0 - (y + h) / H, w / W, h / H])

    def txt(x, y, s, size=8.3, bold=False, color=K, align="center"):
        fig.text(x / W, 1.0 - y / H, s, ha=align, va="center", fontsize=size,
                 weight="bold" if bold else "normal", color=color)

    fills = [R, R_PALE, G_MID, G_PALE]
    edges = [R, R, G, G]
    marks = ["o", "o", "s", "s"]
    for j, (x, lab) in enumerate(zip((35, 145, 251, 372), ("Common, before", "Common, after", "Cow-specific, before", "Cow-specific, after"))):
        fig.add_artist(Line2D([x / W, (x + 17) / W], [1.0 - 20 / H, 1.0 - 20 / H],
                              transform=fig.transFigure, color=edges[j], lw=1.0, ls="--" if j % 2 else "-"))
        fig.add_artist(Line2D([(x + 8.5) / W], [1.0 - 20 / H], transform=fig.transFigure,
                              marker=marks[j], color=edges[j], mfc=fills[j], mew=0.65, ms=5.0, lw=0))
        txt(x + 21, 20, lab, 8.3, align="left")

    txt(2, 6, "(a)  Boundary rules at 800 mG", 9.1, True, align="left")
    txt(254, 6, "(b)  Offset magnitude", 9.1, True, align="left")
    txt(2, 145, "(c)  Changed predictions at 800 mG", 9.1, True, align="left")
    txt(254, 145, "(d)  Lying F1 at 800 mG", 9.1, True, align="left")

    x0, x1, aw, ay, by, hh = 34, 286, 202.0, 32, 166, 76.0
    a, b, c, dd = box(x0, ay, aw, hh), box(x1, ay, aw, hh), box(x0, by, aw, hh), box(x1, by, aw, hh)
    for ax in (a, b, c, dd):
        _ax(ax)
        ax.tick_params(labelsize=8.1, pad=2.0)
    for ax in (a, c):
        ax.set(ylim=(0, 25), yticks=[0, 5, 10, 15, 20, 25])
    for ax in (a, b, c):
        ax.set_ylabel("Predictions changed (%)", labelpad=1.6, fontsize=7.8)

    a.set(xlim=(-0.5, 3.5), xticks=[])
    a.axvspan(0.5, 1.5, color=BAND, zorder=0)
    groups = (("Zero", "Zero"), ("Zero", "Reflect"), ("Reflect", "Zero"), ("Reflect", "Reflect"))
    for j, word in enumerate(("Filter", "Conv.")):
        txt(x0 - 4, 118 + j * 9.5, word, 7.8, True, align="right")
        for k, s in enumerate(groups):
            txt(x0 + (k + 0.5) * aw / 4, 118 + j * 9.5, s[j], 8.0, k == 1)
    for j in range(4):
        xx = np.arange(4) + (j - 1.5) * 0.19
        a.bar(xx, mat800[:, j], width=0.165, fc=fills[j], ec=edges[j], lw=0.48, zorder=3)
        if mat800[1, j] == 0:
            a.text(xx[1], 0.45, "0", ha="center", va="bottom", fontsize=7.6, color=edges[j])
    a.text(3, 1.0, "All zero", fontsize=7.9, ha="center", va="bottom", color=AXIS, style="italic")

    b.set_xscale("symlog", base=2, linthresh=25, linscale=0.5)
    b.set(xlim=(-4, 1620), ylim=(-0.6, 12.8), xticks=doses, yticks=[0, 3, 6, 9, 12])
    b.set_xticklabels([str(x) for x in doses])
    b.xaxis.set_minor_locator(mpl.ticker.NullLocator())
    b.set_xlabel("Offset (mG, log₂ scale from 25)", labelpad=1.5, fontsize=8.1)
    for j in range(4):
        yy = curves[1, j]
        b.plot(doses, yy, color=edges[j], lw=1.05 if j % 2 == 0 else 0.72, ls="--" if j % 2 else "-",
               marker=marks[j], mfc=fills[j], mec=edges[j], ms=(3.5, 5.0, 3.6, 2.5)[j], mew=0.6, zorder=(4, 2, 4, 3)[j])
        if j % 2 == 0:
            b.annotate(f"{yy[-1]:.2f}", (800, yy[-1]), xytext=(4, 0), textcoords="offset points",
                       va="center", color=edges[j], weight="bold", fontsize=7.9)
    for dose in (200, 400):
        b.plot([dose, dose], [0.35, 1.35], color=G, lw=0.52)
    b.text(360, 1.50, "Cow-specific, after (0.012%)", fontsize=7.5, color=G, ha="center", va="bottom")

    for ax in (c, dd):
        ax.set(xlim=(-0.5, 5.5), xticks=range(6))
        ax.set_xticklabels(axes_lbl)
        ax.axvspan(1.5, 3.5, color=BAND, zorder=0)
        ax.set_xticks([1.5, 3.5], minor=True)
        ax.tick_params(axis="x", which="minor", length=0)
        ax.grid(axis="x", which="minor", color=GRID, lw=0.45)
    txt(x0 + aw / 2, 157, "Before filtering", 8.1)
    txt(x1 + aw / 2, 157, "Before − after, paired 95% CI", 8.1)

    for i in range(6):
        c.bar(i, pre[i], width=0.57, fc=R_FILL, ec=R, lw=0.5, zorder=3)
        c.text(i, pre[i] + 0.75, f"{pre[i]:.2f}", fontsize=7.9, ha="center", va="bottom", color=R,
               bbox={"fc": BAND if i in (2, 3) else "white", "ec": "none", "pad": 0.1})
    c.set_xlabel("After filtering: 0% (+X,+Y,+Z), 0.012% (−X,−Y,−Z)", fontsize=7.7, labelpad=1.8)
    dd.set_xlabel("Direction of the offset", fontsize=8.0, labelpad=1.8)
    dd.set_ylabel("ΔF1 (pp)", labelpad=1.4, fontsize=8.2)
    dd.axhline(0, lw=0.65, color=AXIS, zorder=2)
    dd.set(ylim=(-35, 26), yticks=[-30, -20, -10, 0, 10, 20])
    for i in range(6):
        fc = G_FILL if mean[i] > 0 else R_FILL
        ec = G if mean[i] > 0 else R
        dd.bar(i, mean[i], width=0.57, fc=fc, ec=ec, lw=0.48, zorder=3)
        dd.errorbar(i, mean[i], yerr=[[mean[i] - lo[i]], [hi[i] - mean[i]]], fmt="none",
                    ecolor=K, elinewidth=0.72, capsize=3.2, capthick=0.72, zorder=4)
        dd.annotate(f"{mean[i]:+.2f}".replace("-", "−"), (i, hi[i] if mean[i] > 0 else lo[i]),
                    xytext=(0, 2.0 if mean[i] > 0 else -2.0), textcoords="offset points",
                    va="bottom" if mean[i] > 0 else "top", color=ec, ha="center", fontsize=7.9, weight="bold",
                    bbox={"fc": BAND if i in (2, 3) else "white", "ec": "none", "pad": 0.1})
    _save(fig, out, "Fig14_offset")


def _plot_smoothing(d, out, want):
    if want and "Fig15_smoothing" not in want:
        return
    rows = load_rows(d / "ema_smoothing.csv")
    data = {(r["arm"], float(r["alpha"])): r for r in rows}
    alphas = (1.0, 0.7, 0.5, 0.35, 0.25)
    arms = (("six", "Six axes", P, P, "s", "white"), ("pad9", "Pad9", G, G_MID, "^", G), ("nine", "Nine axes", R, R_FILL, "o", R))
    panels = (
        ("lying_f1", "(a)  Lying F1 (%)", "11 cows", (74, 80), [74, 76, 78, 80]),
        ("split_pct", "(b)  Split intervals (%)", "55 intervals", (0, 70), [0, 20, 40, 60]),
        ("miss_pct", "(c)  Missed intervals (%)", "55 intervals", (0, 12), [0, 4, 8, 12]),
    )
    W, H = 3.45 * 72, 232.0
    fig = plt.figure(figsize=(W / 72, H / 72))
    # Right-hand readout band for alpha = 0.25
    fig.add_artist(Rectangle((0.835, 0.105), 0.155, 0.885, fc=BAND, ec="none", transform=fig.transFigure, zorder=0))
    fig.add_artist(Line2D([0.02, 0.99], [0.925, 0.925], color=GRID, lw=0.55, transform=fig.transFigure))
    fig.text(0.912, 0.958, "α = 0.25", ha="center", va="center", fontsize=8.1, weight="bold")
    handles = [Line2D([], [], color=c, lw=1.1, marker=mk, mfc=mfc, mec=c, ms=4.2, label=lab) for _, lab, c, _, mk, mfc in arms]
    fig.legend(handles=handles, ncol=3, loc="upper left", bbox_to_anchor=(0.01, 0.995), fontsize=7.6, handlelength=1.4, columnspacing=0.8)

    xs = np.array([(1.0 - a) / 0.75 for a in alphas])
    for idx, (field, ttl, note, ylim, yticks) in enumerate(panels):
        bottom = 0.68 - idx * 0.285
        ax = fig.add_axes([0.115, bottom, 0.695, 0.185])
        _ax(ax)
        ax.axvspan(xs[-1] - 0.065, xs[-1] + 0.065, color=BAND, zorder=0)
        for j, (akey, _, col, fill, mk, mfc) in enumerate(arms):
            ys = [float(data[akey, a][field]) for a in alphas]
            if idx == 0:
                ax.plot(xs, ys, color=col, lw=1.1, marker=mk, mfc=mfc, mec=col, ms=4.2, zorder=4)
            else:
                ax.bar(xs + (j - 1) * 0.032, ys, width=0.028, color=fill, ec="none", zorder=3)
            # Right-hand alpha = 0.25 value readout
            ry = bottom + 0.092 + (1 - j) * 0.052
            fig.add_artist(Line2D([0.858], [ry], transform=fig.transFigure, marker=mk, color=col, mfc=mfc, mec=col, ms=3.8, lw=0))
            fig.text(0.978, ry, f"{ys[-1]:.2f}", ha="right", va="center", fontsize=8.0, color=col, weight="bold")
        ax.set(xlim=(-0.08, 1.08), ylim=ylim, yticks=yticks, xticks=xs)
        ax.tick_params(labelsize=7.6, pad=2.0)
        if idx < 2:
            ax.set_xticklabels([])
        else:
            ax.set_xticklabels(["1.0", "0.7", "0.5", "0.35", "0.25"])
            ax.get_xticklabels()[-1].set_fontweight("bold")
        ax.text(0.0, 1.08, ttl, transform=ax.transAxes, ha="left", va="bottom", fontsize=8.5, weight="bold")
        ax.text(1.0, 1.08, note, transform=ax.transAxes, ha="right", va="bottom", fontsize=7.6, color=GRAY, style="italic")
        if idx < 2:
            fig.add_artist(Line2D([0.835, 0.99], [bottom - 0.04, bottom - 0.04], color=GRID, lw=0.45, transform=fig.transFigure))
    fig.text(0.46, 0.032, "Current score weight, α  (1.0 = no smoothing)", ha="center", va="center", fontsize=8.2)
    _save(fig, out, "Fig15_smoothing")


def generate_overview_diagram(out_path):
    """Photo-free vector schematic of the BoviFuse pipeline and boundary fix."""
    _setup()
    fig = plt.figure(figsize=(9.6, 3.55), dpi=240)
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0], xlim=(0, 960), ylim=(0, 355))
    ax.axis("off")

    def card(x, y, w, h, fc, ec, title, lines, title_color=K, lw=1.0, step=16.0):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=7", fc=fc, ec=ec, lw=lw))
        ax.text(x + 12, y + h - 14, title, fontsize=8.8, fontweight="bold", color=title_color, va="top", ha="left")
        for idx, line in enumerate(lines):
            ax.text(x + 12, y + h - 34 - idx * step, line, fontsize=7.65, color=AXIS, va="top", ha="left")

    def arrow(x1, y1, x2, y2, col=AXIS):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>,head_length=5,head_width=3",
                                     color=col, lw=1.15, mutation_scale=1.0))

    ax.text(18, 336, "BoviFuse: boundary-safe nine-axis tail posture recognition", fontsize=10.6, fontweight="bold", color=K, va="center")
    ax.text(942, 336, "50 Hz → 25 Hz  |  4,108 features  |  causal EMA (α = 0.25)", fontsize=8.2, color=GRAY, va="center", ha="right")

    card(18, 108, 196, 206, BAND, AXIS, "1. Causal Downsampling", [
        r"5 s tail window $X$ ($250 \times 9$, 50 Hz)",
        r"Prepend even past buffer $P$ ($\leq 50$)",
        "Polyphase 1/2 with reflection",
        "Retain target 125 samples (25 Hz)",
        r"Train-only channel scale ($\mu, \sigma$)",
        "Eliminates Eq. 1 edge step",
    ], title_color=K, step=22.0)

    card(244, 208, 252, 106, G_PALE, G, "2a. Reflection-Padded Hydra (9 axes)", [
        r"Dilations $d \in \{1, 2, 4, 8\}$, pad $= 4d$ (reflect)",
        r"64 groups $\times$ 8 zero-sum $L_1$ kernels ($Z, \Delta Z$)",
        r"Max-value + min-count $\rightarrow$ 4,096 features",
        r"Exact Eq. 2 offset invariance ($c\sum w_j = 0$)",
    ], title_color=G, lw=1.15, step=16.0)

    card(244, 108, 252, 86, P_PALE, P, "2b. Inertial Statistics (6 axes only)", [
        r"Acc. & gyro. means (6) + SDs (6) $\rightarrow$ 12 features",
        "Retains gravity tilt cue lost under Eq. 2",
        "Excludes magnetic DC baselines by design",
    ], title_color=P, lw=1.15, step=16.0)

    card(526, 108, 198, 206, "#FAFAF8", AXIS, "3. Ridge & Causal EMA", [
        "Concatenate [4,096 + 12] = 4,108",
        "Class-balanced RidgeClassifierCV",
        r"LOO-CV penalty grid $10^{-3}$ to $10^{3}$",
        "Causal score smoothing (Eq. 3):",
        r"  $q_t = 0.25\,s_t + 0.75\,q_{t-1}$",
        r"Resets on new file or gap $> 5$ s",
    ], title_color=K, step=22.0)

    card(754, 108, 188, 206, "#F7FAF8", G, "Cross-Farm Effect (11 cows)", [
        "Zero-pad 9-axis:  52.94% Lying F1",
        "+ Reflect conv.:  74.32% (+21.39 pp)",
        "+ Inertial stats: 75.00% (+3.14 prec.)",
        r"+ EMA ($\alpha = 0.25$): 76.47% (5 seeds)",
        "10-seed BoviFuse: 77.65% (+22.45 pp)",
        r"Bout splits cut:  64.0% $\rightarrow$ 18.2%",
    ], title_color=G, lw=1.15, step=22.0)

    arrow(214, 245, 244, 260, G)
    arrow(214, 175, 244, 152, P)
    arrow(496, 260, 526, 245, G)
    arrow(496, 152, 526, 175, P)
    arrow(724, 211, 754, 211, G)

    ax.add_patch(FancyBboxPatch((18, 16), 924, 74, boxstyle="round,pad=0,rounding_size=6", fc="#FAFAF8", ec=GRID, lw=0.8))
    ax.text(32, 73, "Why zero padding breaks nine-axis lying detection:", fontsize=8.4, fontweight="bold", color=R, va="center")
    ax.text(32, 50, r"A steady magnetic baseline $b\mathbf{1}$ creates a $-24.99\%$ / $+6.68\%$ step under zero-padded polyphase filtering (82.4% sample-0 variance) and edge spikes under zero-padded", fontsize=7.65, color=AXIS, va="center")
    ax.text(32, 32, r"convolution. Reflection at both stages satisfies $D(x + b\mathbf{1}) = D(x) + b\mathbf{1}$ and $c\sum w_j = 0$, cutting 800 mG offset flips from 1,378 to 0 while retaining acc. tilt cues.", fontsize=7.65, color=AXIS, va="center")

    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=240)
    plt.close(fig)


def generate_figures(data_dir, out_dir, only=None):
    _setup()
    d, out = Path(data_dir), Path(out_dir)
    want = set(only) if only else None
    out.mkdir(parents=True, exist_ok=True)
    if not want or want & {"Trace_STANDING", "Trace_LYING", "Trace_WALKING", "Trace_FEEDING", "Fig05_real_signals"}:
        _plot_signals(d, out, want)
    if not want or "Fig04_cohort_support_splits" in want:
        _plot_cohorts(d, out, want)
    if not want or want & {"Fig07_v2_state_models", "Fig08_v2_normalisation", "Fig09_baseline_collapse_and_lying_flow"}:
        _plot_benchmarks(d, out, want)
    if not want or want & {"Fig10_resampling_stft", "Fig11_resampling_boundary_audit"}:
        _plot_resampling(d, out, want)
    if not want or want & {"Fig12_mag_ablation_and_boundary_control", "Fig13_cross_scope_sensitivity"}:
        _plot_ablation_and_cows(d, out, want)
    if not want or "Fig14_offset" in want:
        _plot_offset(d, out, want)
    if not want or "Fig15_smoothing" in want:
        _plot_smoothing(d, out, want)
    return [f for f in ALL_FIGURES if not want or f in want]


def generate_readme_assets(data_dir, assets_dir):
    assets = Path(assets_dir)
    assets.mkdir(parents=True, exist_ok=True)
    generate_overview_diagram(assets / "fig_overview.png")
    generate_figures(data_dir, assets, only=["Fig10_resampling_stft", "Fig14_offset", "Fig15_smoothing"])
    for src, dst in (
        ("Fig10_resampling_stft", "fig_spectrum.png"),
        ("Fig14_offset", "fig_offset.png"),
        ("Fig15_smoothing", "fig_smoothing.png"),
    ):
        (assets / f"{src}.png").replace(assets / dst)
        pdf_p = assets / f"{src}.pdf"
        if pdf_p.exists():
            pdf_p.unlink()
    return ["fig_overview.png", "fig_spectrum.png", "fig_offset.png", "fig_smoothing.png"]
