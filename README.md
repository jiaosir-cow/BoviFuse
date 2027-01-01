<div align="center">
  <p>
    <a href="https://www.cowmata.com/">
      <img src="assets/brand/company-logo.svg" height="48" alt="YuanShangYuan"><img src="assets/brand/cowmata-pro.svg" height="48" alt="COWMATA Pro">
    </a>
  </p>

  <h1>BoviFuse</h1>

  <p><b>Identifying and mitigating signal processing artefacts in dairy cow lying detection using tail-mounted sensors</b></p>

  <p>
    Tengyu Jiao<sup>1</sup> · Jianqi Zhang<sup>3</sup> · Xiangqing Zhang<sup>1,5,*</sup> · Yalong Zhang<sup>2</sup> · Qinglin Jiang<sup>4</sup> · Zhanhai Yang<sup>1</sup> · Yihui Zhang<sup>4</sup> · Yue Cheng<sup>1</sup>
  </p>

  <p>
    <sub>
      <sup>1</sup>Yan'an University &nbsp;·&nbsp;
      <sup>2</sup>Yangling Yuanshangyuan Intelligent Technology Co., Ltd. &nbsp;·&nbsp;
      <sup>3</sup>Xi'an University of Posts and Telecommunications &nbsp;·&nbsp;
      <sup>4</sup>Experimental Farm of Yangzhou University &nbsp;·&nbsp;
      <sup>5</sup>Northwestern Polytechnical University
    </sub>
  </p>

  <p>
    <a href="https://www.cowmata.com/"><img src="https://img.shields.io/badge/COWMATA%20Pro-cowmata.com-3B7059" alt="COWMATA Pro"></a>
    <a href="https://github.com/jiaosir-cow/cow-behavior"><img src="https://img.shields.io/badge/Dataset-cow--behavior%20(9--axis)-975636" alt="Dataset"></a>
    <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB" alt="Python">
    <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-2ea44f" alt="License"></a>
  </p>
</div>

**BoviFuse** provides the model implementation, boundary-artefact diagnostics, statistical verification suite, and figure-generation code for cross-farm dairy cow lying detection from 9-axis tail-root IMU recordings (`50 Hz` downsampled to `25 Hz`, `5 s` windows). Zero padding during polyphase downsampling and dilated convolution converts steady magnetic offsets into edge transients that resemble standing or motion. BoviFuse replaces zero padding with reflection at both stages, pairs 4,096 reflection-padded Hydra temporal features with 12 inertial statistics (6 means and 6 SDs from acceleration and angular velocity only), and applies causal exponential score smoothing.

<p align="center">
  <img src="assets/fig_overview.png" width="100%" alt="BoviFuse architecture and boundary-artefact mitigation">
</p>

## Results at a glance

Cross-farm transfer from 8 cows at the source farm (10,011 windows) to 11 primary cows at a second farm (2,735 windows; 1,962 lying, 629 standing, 144 walking):

| Configuration (9-axis unless noted) | Seeds | Macro-F1 (%) | Lying F1 (%) | Precision (%) | L → S (%) | S → L (%) |
|---|---:|---:|---:|---:|---:|---:|
| Archived MRH baseline (6-axis, global) | 3 | 58.46 | 58.85 | 96.97 | 49.71 | — |
| Archived MRH baseline (9-axis, global) | 3 | 52.33 | 45.84 | 93.94 | 62.00 | — |
| Hydra (zeros conv., no stats, raw) | 5 | 53.56 | 52.94 | 94.51 | 54.80 | 0.55 |
| Hydra (reflect conv., no stats, raw) | 5 | 60.72 | 74.32 | 91.04 | 28.91 | 7.49 |
| **BoviFuse** (reflect + 12 inertial stats + EMA 0.25) | 5 | 64.32 | **76.47** | **95.75** | 29.47 | 4.74 |
| **BoviFuse** (reflect + 12 inertial stats + EMA 0.25) | 10 | 64.70 | **77.65** | **95.60** | 27.76 | 5.22 |
| Pad9 control (6 inertial + 3 zero channels + BoviFuse) | 5 | 64.85 | 79.05 | 94.82 | 25.12 | 5.80 |

## Method

### 1. Boundary artefacts under constant offsets

Let $D$ be linear polyphase filtering and decimation (`50 -> 25 Hz`) including boundary extension. Adding a constant magnetic offset $b$ before or after filtering differs by the unit-step response:

```text
D(x + b * 1) - [D(x) + b * 1] = b * [D(1) - 1]                              (Eq. 1)
```

Under zero extension, `D(1)` drops to `0.7501` at sample 0 and overshoots to `1.0668` at sample 124 (`82.44%` of centred variance at sample 0). Reflection preserves constants to machine precision (`D(1) = 1`).

In Hydra, each length-9 kernel satisfies $\sum_j w_j = 0$. Under zero padding, a constant channel sum shift $c$ leaks into edge outputs:

```text
Delta r_t = c * sum_{j=-4}^{4} w_j * 1{0 <= t + j*d < T}                    (Eq. 2)
```

With reflection padding of $4d$ at both ends, every tap sees the same constant shift, giving $c \sum_j w_j = 0$ identically across all dilations $d \in \{1, 2, 4, 8\}$.

### 2. BoviFuse pipeline (Algorithm 1)

1. **Causal reflective downsampling:** prepend an even past buffer $p = 2\lfloor\min(50, |P|)/2\rfloor$ from the same continuous recording, apply reflective polyphase `1/2` decimation, and keep the target 125 samples (`25 Hz`), scaled by training-set channel mean and SD.
2. **Reflection-padded Hydra (4,096 features):** 4 dilations ($d \in \{1,2,4,8\}$) × 64 groups (32 on $Z$, 32 on $\Delta Z$) × 8 zero-sum $L_1$-normalised Gaussian kernels with reflection padding, max-value sum and min-count pooling, and sparse scaling.
3. **Inertial statistics branch (12 features):** 6 means and 6 SDs of the 6 scaled inertial channels only (retaining static gravity tilt cues without re-introducing magnetic DC offsets), standardised on the training set.
4. **Ridge classification and causal EMA smoothing:** class-balanced `RidgeClassifierCV` (`alphas = 10^-3 .. 10^3`) on 4,108 features, smoothed causally as:

```text
q_t = alpha * s_t + (1 - alpha) * q_{t-1},    alpha = 0.25                  (Eq. 3)
```

resetting $q_t = s_t$ at each new recording or gap $> 5\text{ s}$ between window starts.

## Main results

### 1. Edge transients and synthetic offset injection

Zero-padded downsampling raises the median magnetic AC power share at $\ge 3\text{ Hz}$ in lying windows from `9.00%` (recorded-neighbour reference) to `71.23%`; reflection brings it to `8.96%` and cuts edge MAE from `7.201` to `0.076 mG`. Injecting an `800 mG` constant magnetic offset before vs after filtering separates filter and convolution artefacts (Table 5, 8,205 window-seed decisions):

| Filter rule | Conv. rule | `+Y` flips before / after / between | `+Y` Lying F1: orig / before / after (%) | `+Z` flips before / after / between |
|---|---|---:|---:|---:|
| Zero | Zero | 1,794 / 800 / 1,406 | 50.72 / 18.12 / 40.65 | 2,837 / 2,892 / 315 |
| Zero | Reflection | 1,378 / **0** / 1,378 | 60.32 / 37.21 / 60.32 | 1,700 / **0** / 1,700 |
| Reflection | Zero | 1,292 / 1,292 / **0** | 52.86 / 26.61 / 26.61 | 2,746 / 2,746 / **0** |
| **Reflection** | **Reflection** | **0 / 0 / 0** | **73.89 / 73.89 / 73.89** | **0 / 0 / 0** |

<p align="center">
  <img src="assets/fig_spectrum.png" width="96%" alt="Magnetic Y-axis edge transient, STFT, and power spectral density">
</p>

<p align="center">
  <img src="assets/fig_offset.png" width="96%" alt="Prediction changes and lying F1 under 800 mG offsets before and after filtering">
</p>

### 2. Inertial branch ablation at matched false-positive limits (10 seeds, 9-axis, $\alpha = 0.25$)

With reflection fixed, matching within-cow false-positive rates at the `5%` limit (`2.40%` actual mean FPR) confirms that static **acceleration means** carry the posture gain rather than angular velocity means (Table 7B):

| Conv. padding | Inertial statistics | Lying F1 (%) | Precision (%) | Recall (%) | Recall @ 5% FPR (same cow) | Recall @ 5% FPR (other cows) | Lying AP (%) |
|---|---|---:|---:|---:|---:|---:|---:|
| Zeros | All 12 | 55.20 | 95.44 | 42.27 | 71.86 | 63.99 | — |
| Reflection | None | 76.92 | 92.14 | 67.36 | 70.73 | 61.91 | 91.83 |
| Reflection | Gyro means (3) | 77.09 | 92.39 | 67.47 | 71.34 | 62.74 | 91.87 |
| Reflection | Acc means (3) | **78.18** | 95.42 | **67.70** | 76.77 | 67.23 | 94.20 |
| Reflection | Six means (6) | 78.12 | 95.31 | 67.74 | 76.73 | **67.74** | 94.20 |
| **Reflection** | **All 12 (BoviFuse)** | 77.65 | **95.60** | 66.88 | **76.98** | 66.78 | **94.33** |

Paired 10-seed contrasts (crossed cow × seed 95% CI):
- Reflection vs zero padding (BoviFuse): **+22.45 pp** `[11.28, 35.46]` lying F1 (10/11 cows, 10/10 seeds).
- All 12 inertial stats vs none at 5% FPR: **+6.25 pp** `[2.85, 10.04]` recall (10/11 cows, 10/10 seeds).
- Acceleration means vs angular velocity means at 5% FPR: **+5.43 pp** `[1.38, 9.72]` recall (9/11 cows, 10/10 seeds).

### 3. Temporal smoothing and bout continuity

Across 55 eligible lying intervals from 5 cows, lowering $\alpha$ from `1.0` to `0.25` reduces split intervals from `64.00%` to `18.18%` while missed intervals rise from `4.73%` to `8.73%`. At $\alpha = 0.25$, adding inertial statistics reduces both splits (`20.73% -> 18.18%`) and misses (`9.82% -> 8.73%`).

<p align="center">
  <img src="assets/fig_smoothing.png" width="54%" alt="Effect of EMA weight alpha on lying F1, split intervals, and missed intervals">
</p>

<details>
<summary><b>Additional diagnostic controls (Tables 4C and 8)</b></summary>

- **Sensor-specific filter test (Table 4C):** reflecting magnetic channels alone minus inertial channels alone improves 9-axis MRH lying F1 by `+2.95 pp` `[0.93, 4.97]` (refitted), `+8.13 pp` `[2.95, 12.76]` (fixed zero-trained), and `+9.96 pp` `[6.47, 13.58]` (fixed reflect-trained).
- **Training composition (Table 8A, 5 seeds):** reflection minus zero padding gains `+21.39 pp` `[8.64, 35.43]` under class weighting (`+21.91 pp` on Iso-10 without the shared device), `+20.34 pp` `[8.94, 32.73]` under equal-cow-within-class weighting, `+3.60 pp` omitting source cow A, and `+26.71 pp` omitting source cow B.
- **Channel draws and posture coverage (Table 8B, 5 seeds, $\alpha = 0.25$):** 9-axis (`76.47%`), 6-axis 3 draws (`75.86%`), 6-axis 4 draws (`73.91%`), 6-axis random masking `p=1/3` (`79.39%`), Pad9 (`79.05%`); lying recall across all 20 second-farm cows is `66.04%` (9-axis) and `70.44%` (Pad9).

</details>

## Install

Python 3.10+ with `numpy`, `scipy`, `matplotlib`, and `scikit-learn`:

```bash
pip install -e .
```

Optional MultiRocketHydra baseline recomputation additionally requires `aeon`, `torch`, and `numba` (`pip install -e ".[mrh]"`).

## CLI

Run all verification checks against frozen tables and regenerate all 11 main data figures plus the 4 Table 1 behaviour traces:

```bash
python -m bovifuse all --out figures
```

Run verification or specific figures individually:

```bash
python -m bovifuse verify
python -m bovifuse figures --out figures --only Fig10_resampling_stft Fig14_offset Fig15_smoothing
```

To recompute models or spectral audits directly from the public two-farm 9-axis dataset ([jiaosir-cow/cow-behavior](https://github.com/jiaosir-cow/cow-behavior)):

```bash
git clone https://github.com/jiaosir-cow/cow-behavior.git
python -m bovifuse recompute --task spectral --stage-dir cow-behavior --boundaries constant reflect context
python -m bovifuse recompute --task bovifuse --stage-dir cow-behavior --out runs/bovifuse --boundaries causal --arms nine_global six_global pad9_global --seeds 0 1 2 3 4
python -m bovifuse recompute --task rf --stage-dir cow-behavior --out runs/rf --boundaries constant reflect context
python -m bovifuse recompute --task mrh --stage-dir cow-behavior --out runs/mrh --boundaries constant reflect --arms six_global pad9_global nine_global
python -m bovifuse recompute --task eval --stage-dir cow-behavior --preds runs/bovifuse/*.csv
```

## Python

```python
import numpy as np
from bovifuse import BoviFuse, downsample_causal

# 1. Causal 50 -> 25 Hz downsampling for a 5 s window (250 x 9) with past context
x25 = downsample_causal(window_50hz, past=past_50hz)        # (125, 9)

# 2. Fit and run BoviFuse on 25 Hz windows shaped (N, 9, 125)
model = BoviFuse(conv_pad="reflect", branch="all12", alpha=0.25, seed=0)
model.fit(X_train_25hz, y_train)
scores = model.decision_function(X_test_25hz, segments=recording_segments)
preds = model.predict(X_test_25hz, segments=recording_segments)
```

## Tests

```bash
python -m unittest -v tests/test_bovifuse.py
```

## Repository structure

```text
├── assets/
│   ├── brand/                # Official YuanShangYuan and COWMATA Pro SVGs
│   ├── fig_overview.png      # Photo-free BoviFuse pipeline schematic
│   ├── fig_spectrum.png      # Magnetic edge transient, STFT & PSD (Fig. 10)
│   ├── fig_offset.png        # 800 mG offset injection before vs after filtering (Fig. 14)
│   └── fig_smoothing.png     # EMA weight, lying F1 & bout continuity (Fig. 15)
├── bovifuse/
│   ├── __init__.py           # Public API exports
│   ├── __main__.py           # python -m bovifuse entry point
│   ├── preprocess.py         # Causal/reflective downsampling, scaling arms, Eq. 1 offsets, FFT/eta2
│   ├── model.py              # ReflectHydra (Eq. 2), inertial_stats, ema_smooth, BoviFuse, RF & MRH runners
│   ├── metrics.py            # Rational per-cow metrics, paired/crossed bootstrap, 5%-FPR ROC, bout continuity, verify_all
│   ├── figures.py            # Unified Matplotlib generator for all 15 data figures + README overview
│   └── cli.py                # Command-line interface
├── data/                     # Sanitized frozen summary tables and four 50/25 Hz example traces
├── tests/
│   └── test_bovifuse.py      # Mathematical & functional invariant tests (Eqs. 1-3, ROC, bouts, verify_all)
├── CITATION.cff
├── LICENSE
└── pyproject.toml
```

## Data and scope

This repository bundles the lightweight frozen summary tables and four 50 Hz / 25 Hz example recordings in `data/` so all statistical checks, invariant tests, and data figures run immediately after cloning. The full de-identified two-farm 9-axis dataset and related tools are maintained in dedicated repositories:

- **Two-farm 9-axis dataset & annotations (this study):** [jiaosir-cow/cow-behavior](https://github.com/jiaosir-cow/cow-behavior) (Farm 1 Gaoyou `Cow A–H`, 10,011 windows; Farm 2 NWAFU `Cow 1–20`, 3,834 windows; plus 1,410 interval annotations, CC BY 4.0)
- **Annotation software:** [COWMATA Pro](https://www.cowmata.com/)
- **Single-farm 3-axis dataset (separate study):** [jiaosir-cow/cowtail](https://github.com/jiaosir-cow/cowtail) (`5.12 s` triaxial acceleration)

Barn and hardware photographs (Figs. 1–3, Table 1 portraits), raw identifiable animal/device exports, and unpublished manuscript files are omitted.

## Citation

```bibtex
@article{jiao2026bovifuse,
  title   = {Identifying and mitigating signal processing artefacts in dairy cow lying detection using tail-mounted sensors},
  author  = {Jiao, Tengyu and Zhang, Jianqi and Zhang, Xiangqing and Zhang, Yalong and Jiang, Qinglin and Yang, Zhanhai and Zhang, Yihui and Cheng, Yue},
  year    = {2026},
  url     = {https://github.com/jiaosir-cow/BoviFuse},
  note    = {Manuscript under review}
}
```

Machine-readable citation metadata is in [`CITATION.cff`](CITATION.cff).

## License

MIT License — see [`LICENSE`](LICENSE). The company emblem, COWMATA name, and brand SVGs in [`assets/brand/`](assets/brand/) remain company brand assets.

## Contact

Xiangqing Zhang (corresponding author) — zxq1991@mail.nwpu.edu.cn
