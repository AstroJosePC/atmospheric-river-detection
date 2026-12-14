Fidelity report card (pre-registered thresholds: median Spearman with the fully randomized model < 0.5; deletion and insertion gains over a random order with CI above 0; median cross-seed Spearman >= 0.5).

| Method | ρ head-random | ρ full-random | Deletion gain [CI] | Insertion gain [CI] | ρ cross-seed | Pass |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|
| occlusion | 0.78 | 0.20 | 0.047 [0.036, 0.056] | 0.297 [0.273, 0.317] | 0.65 | yes |
| ig_climatology | 0.82 | 0.44 | 0.077 [0.066, 0.087] | 0.273 [0.252, 0.290] | 0.59 | yes |
| ig_low_ivt | 0.82 | 0.30 | 0.076 [0.066, 0.085] | 0.115 [0.099, 0.129] | 0.50 | no |
| lrp | 0.80 | 0.26 | 0.012 [0.000, 0.021] | 0.129 [0.108, 0.152] | 0.60 | yes |
| gradcam | -0.58 | 0.03 | -0.072 [-0.086, -0.059] | 0.116 [0.096, 0.138] | 0.92 | no |
| smoothgrad | 0.69 | 0.25 | 0.056 [0.049, 0.063] | 0.217 [0.204, 0.230] | 0.47 | no |
| input_x_gradient | 0.73 | 0.09 | -0.001 [-0.008, 0.005] | 0.040 [0.034, 0.046] | 0.31 | no |
