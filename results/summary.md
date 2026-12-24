| Arm | n | Test acc. mean ± std (%) | 95% CI | Train s / run | Diverged | Tuning: best val / median val (12 trials) |
|---|---|---|---|---|---|---|
| dense | 10 | 89.90 ± 0.20 | [89.75, 90.05] | 68 | 0 | 89.58 / 88.23 |
| dense+dense | 10 | 89.30 ± 0.18 | [89.18, 89.43] | 68 | 0 | 89.36 / 86.39 |
| dense+dense@w16 | 10 | 89.19 ± 0.24 | [89.02, 89.36] | 68 | 0 | 89.00 / 87.49 |
| dense+tropical | 10 | 89.84 ± 0.28 | [89.65, 90.04] | 89 | 0 | 89.60 / 86.63 |
| dense+tropical@w16 | 10 | 89.28 ± 0.33 | [89.05, 89.52] | 69 | 0 | 88.88 / 87.75 |
| dense+tropical_gate | 10 | 89.99 ± 0.25 | [89.81, 90.16] | 89 | 0 | 89.64 / 87.00 |
| dense@w16 | 10 | 88.78 ± 0.18 | [88.65, 88.90] | 66 | 0 | 88.98 / 87.58 |

Treatment minus baseline (accuracy points; Welch; Holm within each family of 2 (width 256; width 16); TOST margin ±1.0 pp)

| Arm | Δ (pp) | 95% CI | Cohen's d | p (raw) | p (Holm) | p (TOST) | Equivalent? |
|---|---|---|---|---|---|---|---|
| dense+tropical_vs_dense | -0.06 | [-0.29, +0.17] | -0.24 | 0.6002 | 0.6002 | 0.0000 | yes |
| dense+tropical_vs_dense+dense | +0.54 | [+0.32, +0.76] | +2.33 | 0.0001 | 0.0002 | 0.0002 | yes |
| dense+tropical@w16_vs_dense@w16 | +0.50 | [+0.25, +0.76] | +1.91 | 0.0008 | 0.0016 | 0.0005 | yes |
| dense+tropical@w16_vs_dense+dense@w16 | +0.09 | [-0.18, +0.37] | +0.33 | 0.4708 | 0.4708 | 0.0000 | yes |

Exploratory / ablation comparisons (uncorrected)

| Comparison | Δ (pp) | 95% CI | Cohen's d | p (raw) | p (TOST) | Equivalent? |
|---|---|---|---|---|---|---|
| dense+tropical_gate_vs_dense | +0.09 | [-0.13, +0.30] | +0.38 | 0.4120 | 0.0000 | yes |
| dense+tropical_gate_vs_dense+dense | +0.68 | [+0.48, +0.88] | +3.19 | 0.0000 | 0.0020 | yes |
| dense+dense_vs_dense | -0.60 | [-0.78, -0.42] | -3.12 | 0.0000 | 0.0001 | yes |
