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

Official implementation of **BoviFuse** for cross-farm dairy cow lying detection using 9-axis tail-root IMU recordings (`50 -> 25 Hz`, `5 s` windows). Zero padding in polyphase downsampling and dilated convolution converts steady magnetic offsets into broadband edge transients. BoviFuse enforces reflection padding across both stages, fuses 4,096 reflection-padded Hydra competition features with 12 inertial statistics (means and SDs of acceleration and angular velocity), and applies causal exponential score smoothing ($\alpha = 0.25$).

<p align="center">
  <img src="assets/fig_framework.png" width="100%" alt="BoviFuse architecture">
</p>

## Results

Cross-farm transfer from 8 cows at the source farm (10,011 windows) to 11 target-farm cows (2,735 windows):

| Model (9-axis) | Seeds | Macro-F1 (%) | Lying F1 (%) | Precision (%) | L → S (%) |
|---|---:|---:|---:|---:|---:|
| MRH baseline | 3 | 52.33 | 45.84 | 93.94 | 62.00 |
| Hydra (zero conv.) | 5 | 53.56 | 52.94 | 94.51 | 54.80 |
| Hydra (reflect conv.) | 5 | 60.72 | 74.32 | 91.04 | 28.91 |
| **BoviFuse** (reflect + 12 inertial stats + EMA 0.25) | 5 | 64.32 | 76.47 | **95.75** | 29.47 |
| **BoviFuse** (reflect + 12 inertial stats + EMA 0.25) | 10 | **64.70** | **77.65** | 95.60 | **27.76** |

Key gains (10 seeds, crossed cow × seed 95% CI):
- **Reflection vs zero padding:** **+22.45 pp** `[11.28, 35.46]` lying F1 (10/11 cows, 10/10 seeds); median ≥3 Hz magnetic power drops from `71.23%` to `8.96%` (offline context reference `9.00%`), with **0 / 8,205** prediction changes under `800 mG` offsets (`+Y` and `+Z`).
- **Inertial statistics branch (at 5% FPR):** **+6.25 pp** `[2.85, 10.04]` lying recall over Hydra alone (`76.98%` vs `70.73%`; lying AP `94.33%` vs `91.83%`).
- **Causal EMA smoothing ($\alpha = 0.25$):** cuts fragmented lying intervals from `64.00%` to `18.18%`.

<p align="center">
  <img src="assets/fig_spectrum.png" width="96%" alt="Zero extension vs reflection edge transient, STFT, and PSD">
</p>

<p align="center">
  <img src="assets/fig_offset.png" width="96%" alt="Prediction invariance and lying F1 under 800 mG magnetic offsets">
</p>

## Quick start

```bash
pip install -e .
python -m bovifuse all --out figures
python -m unittest -v tests/test_bovifuse.py
```

Recompute models or spectral audits directly from [jiaosir-cow/cow-behavior](https://github.com/jiaosir-cow/cow-behavior) (optional MRH baseline: `pip install -e ".[mrh]"`):

```bash
git clone https://github.com/jiaosir-cow/cow-behavior.git
python -m bovifuse recompute --task spectral --stage-dir cow-behavior --boundaries constant reflect context
python -m bovifuse recompute --task bovifuse --stage-dir cow-behavior --out runs/bovifuse --boundaries causal --arms nine_global six_global pad9_global --seeds 0 1 2 3 4
python -m bovifuse recompute --task eval --stage-dir cow-behavior --preds runs/bovifuse/*.csv
```

```python
from bovifuse import BoviFuse, downsample_causal

x25 = downsample_causal(window_50hz, past=past_50hz)  # (125, 9)
model = BoviFuse(conv_pad="reflect", branch="all12", alpha=0.25, seed=0)
model.fit(X_train_25hz, y_train)
preds = model.predict(X_test_25hz, segments=recording_segments)
```

## Dataset & tools

- **Two-farm 9-axis dataset:** [jiaosir-cow/cow-behavior](https://github.com/jiaosir-cow/cow-behavior) (Farm 1 `Cow A–H`, 10,011 windows; Farm 2 `Cow 1–20`, 3,834 windows; 1,410 multi-layer intervals; CC BY 4.0)
- **Annotation platform:** [COWMATA Pro](https://www.cowmata.com/)
- **Single-farm 3-axis dataset:** [jiaosir-cow/cowtail](https://github.com/jiaosir-cow/cowtail) (`5.12 s` triaxial acceleration)

## Structure

```text
├── assets/          # Paper figures and brand SVGs
├── bovifuse/        # Core package (preprocess, model, metrics, figures, cli)
├── data/            # Frozen summary tables and 50/25 Hz example traces
├── tests/           # Unit and mathematical invariant tests
├── CITATION.cff
├── LICENSE
└── pyproject.toml
```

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

## License & contact

Code: [MIT License](LICENSE). Brand assets in [`assets/brand/`](assets/brand/) remain company brand assets.  
Contact: Xiangqing Zhang (corresponding author) — zxq1991@mail.nwpu.edu.cn
