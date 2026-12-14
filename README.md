# Atmospheric River Detection & Mechanistic CNN Dissection

A two-part scientific study of North Pacific atmospheric river (AR) detection from ERA5 reanalysis using a lightweight convolutional neural network (`SimpleCNN`):

1. **Leakage-Free Detection & Operational Verification (`01`–`05`):** Trains and verifies an AR detector across **13 cool seasons (2010–11 through 2022–23)** using full-field geometric AR labels (length, aspect ratio, and latitude criteria following Rutz et al. 2014 and Guan & Waliser 2015), whole-season splits with 6-month warm-season buffers, explicit meteorological baselines, Brier skill scores, reliability diagnostics, and full-sample saliency concentration checks.
2. **Five-Phase Mechanistic Dissection (`06`–`10`):** Opens the trained network under a pre-registered hypothesis protocol (`configs/interpret_13winter.json`) replicated across **5 independent training seeds (42–46)** with 1D-block bootstrap confidence intervals (`2,000` resamples), testing first-layer physical thresholding (`H1`), representational progression (`H2`), whole-river geometric decodability (`H3`), positional shortcutting (`H8`), attribution fidelity, and dry-flank evidence (`H4`).

---

## Experimental Design

- **Domain & Resolution:** North Pacific (`10°N–60°N`, `180°W–110°W`), ERA5 6-hourly fields (`00`, `06`, `12`, `18` UTC) for October–March cool seasons (`2010-10-01` to `2023-03-31`), coarsened from `0.25°` to `0.5°` and tiled into `64 × 64` (`32° × 32°`) patches with stride `32` (`50%` overlap).
- **Geometric Ground Truth:** Connected components with `IVT ≥ 250 kg m⁻¹ s⁻¹`, major-axis length `≥ 2,000 km`, length/width aspect ratio `≥ 2.0`, centroid latitude `≥ 20°N`, and `≥ 20` grid cells. A patch is positive when `≥ 25%` of its pixels intersect the full-field AR mask.
- **IVT Physics Verification:** Labels and inputs use ERA5 native vertically integrated moisture flux; surface-pressure-masked trapezoidal quadrature over 13 pressure levels (`1000`–`300 hPa`) verified on January 2023 (`80` six-hourly steps) agrees closely with the native integral (**Pearson `r = 0.9995`**, **RMSE = `5.23 kg m⁻¹ s⁻¹`**, **bias = `+0.16 kg m⁻¹ s⁻¹`**).
- **Leakage-Free Seasonal Splits (`56,592` patches total):**
  - **Train:** 9 seasons (`2010–11` to `2018–19`), `39,360` patches, base rate `0.193`
  - **Validation:** 2 seasons (`2019–20` to `2020–21`), `8,760` patches, base rate `0.188`
  - **Test:** 2 seasons (`2021–22` to `2022–23`), `8,472` patches (`1,412` map times, `1,910` positives), base rate `0.225`
- **Model (`SimpleCNN`):** Three `Conv2d(3×3)-ReLU-MaxPool2d(2)` blocks (`16 → 32 → 64` channels; `pool3` receptive field `22 px = 11.0°`) feeding a dense head (`4096 → 64 → 1` with Dropout `0.5`, `285,569` parameters total, `91.8%` in the dense head). Trained with unweighted `BCEWithLogitsLoss` for calibrated probabilities; decision threshold `p*` is selected on `val` by Youden's *J*.

---

## Headline Results

### 1. Thirteen-Season Held-Out Test Verification (`2021–22` & `2022–23`, `N = 8,472`)

`BSS_test` uses the test-sample climatology as reference; `BSS_ref` uses the training climatology (`0.193`), matching operational availability.

| Model | AUC | BS | BSS_test | BSS_ref | p* | POD | FAR | CSI | ETS | F1 | Bias |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| Climatology | 0.500 | 0.1757 | -0.006 | +0.000 | 0.193 | 1.000 | 0.775 | 0.225 | — | 0.368 | 4.44 |
| Pixel-fraction ≥ 10% (legacy 0/1 rule) | 0.799 | 0.6706 | -2.840 | -2.816 | 0.500 | 1.000 | 0.748 | 0.252 | — | 0.402 | 3.97 |
| Pixel-fraction rule (calibrated) | 0.799 | 0.1564 | +0.105 | +0.110 | 0.136 | 0.987 | 0.584 | 0.414 | 0.244 | 0.585 | 2.37 |
| Logistic (max, mean, ecc) | 0.826 | 0.1372 | +0.215 | +0.219 | 0.163 | 0.829 | 0.560 | 0.404 | 0.248 | 0.575 | 1.88 |
| **SimpleCNN (seed 42)** | **0.917** | **0.0987** | **+0.435** | **+0.438** | 0.192 | 0.903 | 0.468 | 0.503 | 0.369 | 0.670 | 1.70 |
| **SimpleCNN (5-seed ensemble mean)** | **0.921** | **0.0962** | **+0.449** | **+0.453** | 0.210 | 0.905 | 0.459 | 0.512 | 0.380 | 0.678 | 1.67 |

- **Season-to-season stability (`SimpleCNN` seed 42):** `2021–22` (`N = 4,368`, base rate `0.215`): AUC `0.918`, BS `0.0958`, `BSS_ref = +0.434`; `2022–23` (`N = 4,104`, base rate `0.237`): AUC `0.917`, BS `0.1019`, `BSS_ref = +0.442`.
- **95% 1D-block bootstrap CIs (`2,000` resamples, `353` daily blocks):**
  - `SimpleCNN` seed 42: AUC `0.917 [0.905, 0.929]`, `BSS_ref = 0.438 [0.392, 0.480]`, `ETS = 0.369 [0.327, 0.412]`, `ΔAUC` vs. logistic `+0.092 [0.076, 0.108]`, `ΔBSS_ref` vs. logistic `+0.219 [0.178, 0.258]`.
  - `SimpleCNN` 5-seed ensemble mean: AUC `0.921 [0.909, 0.933]`, `BSS_ref = 0.453 [0.409, 0.493]`, `ETS = 0.380 [0.338, 0.425]`, `ΔAUC` vs. logistic `+0.096 [0.079, 0.112]`, `ΔBSS_ref` vs. logistic `+0.233 [0.193, 0.272]`.

| ROC Curves (`data/figures/fig_roc.png`) | Reliability Diagram (`data/figures/fig_reliability.png`) |
|:---:|:---:|
| ![ROC curves on held-out 2021-23 test seasons](data/figures/fig_roc.png) | ![Reliability diagram on held-out 2021-23 test seasons](data/figures/fig_reliability.png) |

### 2. Five-Seed Spread & January 2023 Refill Sensitivity

Retraining four additional independent seeds (`43`–`46`) confirms tight variance across initializations (`AUC` range `0.0039`, well below the pre-registered `0.02` gate). Refilling the final 11 days of January 2023 (`2023-01-21` to `2023-01-31`, adding `44` map times / `264` test patches; `N = 8,736`, base rate `0.223`, `configs/filled_jan2023.json`) shifts every test metric by `≤ 0.004`:

| Model / Summary | Primary Test (`N = 8,472`) | Refilled Test (`N = 8,736`) |
|:---|:---:|:---:|
| SimpleCNN 5-seed spread (mean ± sd, range) — AUC | `0.916 ± 0.002` (`0.914`–`0.918`) | `0.917 ± 0.002` (`0.915`–`0.919`) |
| SimpleCNN 5-seed spread (mean ± sd, range) — BSS_ref | `0.438 ± 0.005` (`0.430`–`0.443`) | `0.439 ± 0.005` (`0.432`–`0.444`) |
| SimpleCNN seed 42 (AUC / BS / BSS_ref / ETS) | `0.917` / `0.0987` / `+0.438` / `0.369` | `0.918` / `0.0978` / `+0.439` / `0.369` |
| SimpleCNN ensemble mean (AUC / BS / BSS_ref / ETS) | `0.921` / `0.0962` / `+0.453` / `0.380` | `0.922` / `0.0951` / `+0.454` / `0.382` |
| Logistic (AUC / BS / BSS_ref / ETS) | `0.826` / `0.1372` / `+0.219` / `0.248` | `0.826` / `0.1364` / `+0.218` / `0.250` |

### 3. Why Multi-Season Splits Matter: 51-Day Base-Rate Shift Contrast

In the short 51-day experiment (`2022-12-01` to `2023-01-20`, `configs/trackb_51day.json`, 48 h split buffers, `10%` patch coverage), validation and test landed inside the late-December 2022 / mid-January 2023 West Coast AR family, producing severe non-stationarity (`train` base rate `0.485`, `val` `0.804`, `test` `0.856`, `N_test = 720`). Every model had negative Brier skill on test:

| Experiment | Base Rate (Train / Val / Test) | SimpleCNN AUC | SimpleCNN BS | SimpleCNN BSS_test | Logistic AUC / BSS_test |
|:---|:---:|:---:|:---:|:---:|:---:|
| 51-day window (`trackb_51day.json`) | `0.485` / `0.804` / `0.856` | 0.589 | 0.1575 | -0.275 | `0.771` / `-0.541` |
| **13 cool seasons (default)** | **`0.193` / `0.188` / `0.225`** | **0.917** | **0.0987** | **+0.435** | **`0.826` / `+0.215`** |

### 4. Full-Sample Saliency Concentration Ratio (`N = 1,910` Positive Test Patches)

Saliency Concentration Ratio (SCR) compares mean absolute attribution inside the geometric AR mask against the rest of the patch (`SCR > 1` indicates concentration on the AR):

| Attribution Method | Valid Patches (`n`) | Mean SCR | Median SCR (IQR) | Fraction `SCR > 1` |
|:---|:---:|:---:|:---:|:---:|
| **SmoothGrad (trained)** | **1,910** | **1.444** | **1.452** (`1.342`–`1.551`) | **99.9%** |
| SmoothGrad (random weights) | 1,910 | 1.009 | 1.009 (`0.986`–`1.032`) | 59.6% |
| Raw Gradient (trained) | 1,831 | 1.092 | 1.092 (`0.968`–`1.217`) | 69.6% |
| Input × Gradient (trained) | 1,831 | 1.233 | 1.233 (`1.081`–`1.381`) | 85.9% |
| Input × Gradient (random weights) | 1,910 | 1.331 | 1.319 (`1.250`–`1.402`) | 100.0% |

Trained vs. random SmoothGrad maps have median Spearman `ρ = 0.181` (mean `0.189`), confirming learned spatial focus. By contrast, Input × Gradient scores *higher* SCR on an untrained random network (`1.319`) than on the trained detector (`1.233`) because multiplication by the input field reflects IVT magnitude regardless of learned weights.

### 5. Pre-Registered Mechanistic Dissection Verdicts (Phases 1–4)

Every hypothesis requires consistent support or falsification in at least **4 of 5 seeds** (`data/interpret/hypotheses.json`):

| ID | Pre-Registered Hypothesis | Verdict | Key Quantitative Evidence (5 Seeds) |
|:---:|:---|:---:|:---|
| **H1** | Layer-1 level filters (`L ≥ 0.2`, `∑w > 0`) have effective thresholds `IVT*` in `[200.0, 312.5] kg m⁻¹ s⁻¹` | **Inconclusive** (`1/5` support, `0/5` falsify) | Only seed 44 (`212.5`) falls in the support band; seeds 42, 43, 45, 46 sit at `154.7`–`196.5 kg m⁻¹ s⁻¹`, while several `on_below` dryness filters sit near `271`–`290 kg m⁻¹ s⁻¹`. |
| **H2** | Depth shifts channels from `IVT ≥ 250` toward `inside an AR` (`conv3` gap > `conv1` gap & more `AR`-labelled `conv3` units) | **Inconclusive** (`0/5` support, `0/5` falsify) | Best-channel `IoU(AR) − IoU(IVT ≥ 250)` is slightly positive at all depths (`+0.0060`–`+0.0064` at `conv1`, `+0.0041`–`+0.0057` at `conv3`), and `0` `conv3` channels take `AR` or `IVT ≥ 250` as top concept (`core750` dominates). On seed 42, ablation impact vs. IoU has `ρ = 0.024`, though two `core750` channels (`ch 1`, `ch 62`) drive large drops (`ΔBSS_ref = -0.468`, `-0.119`). |
| **H3** | Whole-river parent length & aspect are decodable beyond in-patch geometry | **Supported** (`4/5` seeds) | Adding `hidden_pre` to in-patch geometry increases test `R²` on `log_parent_length` from `0.364` by `+0.027` to `+0.036` (`5/5` seeds, CI > 0, > random `+0.021`) and on `log_parent_aspect` from `0.304` by `+0.006` to `+0.009` (`4/5` seeds, CI > 0, > random `+0.004`). |
| **H8** | Network does not exploit patch position as a base-rate shortcut | **Supported** (`0/5` shortcuts) | Position accuracy from `hidden_pre` (`56.1%`–`61.3%`) is *lower* than untrained random CNNs (`64.6%`–`65.7%`), and adding position to the logit model changes test `R²` by `-0.00001` to `+0.00029` (threshold `> 0.01`). Linear physical features explain `R² = 0.934`–`0.948` of the CNN logit (`rule` alone: `0.897`–`0.917`, `95.9%`–`96.9%` of explained variance). |
| **H4** | Network uses dry air along river flanks as positive evidence | **Inconclusive** (mixed) | Only 3 of 7 attribution methods pass the fidelity report card (`occlusion`, `ig_climatology`, `lrp`; `n = 500`). Passing methods place `69.8%`–`81.3%` of hit relevance inside the AR mask and `3.7%`–`8.0%` on flanks; LRP hit flank enrichment is `0.642 [0.597, 0.684]` (`< 1`). `strong_dry_flank` TCAV at `hidden_pre` is significantly `> 0.5` in only `2/5` seeds, and CRP flank channel (`ch 39`, `0.874`) exceeds the random median (`0.675`) but not the random max (`1.882`). |

| Layer-by-Concept Probe Matrix (`data/interpret/phase3/fig_probe_matrix.png`) | Attribution Relevance Budgets (`data/interpret/phase4/fig_relevance_budget.png`) |
|:---:|:---:|
| ![Linear probe R2 and accuracy matrix across layers](data/interpret/phase3/fig_probe_matrix.png) | ![Attribution relevance budgets by outcome](data/interpret/phase4/fig_relevance_budget.png) |

---

## Quickstart (Zero-Download Synthetic Verification)

Create the environment using Conda/Mamba (recommended) or `pip`:

```bash
conda env create -f environment.yml
conda activate ar_forecast
# or: pip install -r requirements.txt
```

Run the end-to-end synthetic smoke test (generates ERA5-shaped data in a temporary directory and exercises **all 10 pipeline and dissection stages** without CDS credentials, completing in ~1 minute):

```bash
python smoke_test.py --interpret
```

To also verify the 13-pressure-level quadrature path:

```bash
python smoke_test.py --ivt-source computed
```

---

## Running the Full ERA5 Pipeline & Dissection

### Prerequisites (CDS API)

ERA5 downloads use the Copernicus Climate Data Store (`cdsapi`). Store credentials locally in `~/.cdsapirc` (never committed to Git):

```text
url: https://cds.climate.copernicus.eu/api
key: <your-personal-access-token>
```

Verify connectivity with `python test_connection.py`.

### Part I — 13-Season Detection Pipeline (`01`–`05`)

```bash
python 01_fetch_data.py --dry-run   # inspect CDS requests (78 SL months + 1 PL verification month, ~3 GB)
python 01_fetch_data.py             # resumable ERA5 download (skips completed months)
python 02_process_physics.py        # IVT verification, geometric AR mask, patches, seasonal splits
python 03_train_model.py            # SimpleCNN + 3 baselines, val-tuned p*, held-out verification
python 04_explain_physics.py        # SmoothGrad, Input x Gradient, SCR, randomization control
python 05_generate_plots.py         # ROC, reliability, IVT check, label maps, saliency figures
```

- **51-day comparison experiment:** pass `--config configs/trackb_51day.json` to stages `01`–`05`.
- **Lead-time forecasting variant (e.g., 12 h):** run `python 02_process_physics.py --lead-hours 12` followed by stages `03`–`05`.

### Part II — Five-Phase Mechanistic Dissection (`06`–`10`)

```bash
python 06_interp_freeze.py --steps freeze                         # freeze hashes, architecture audit, reproduce table
python 01_fetch_data.py --lsm                                     # fetch land-sea mask for landfall concepts
python 06_interp_freeze.py --steps seeds,concepts,scores          # train seeds 43-46, concepts, 5-seed bootstrap
python 01_fetch_data.py --only-months 2023-01 --overwrite         # refill 21-31 Jan 2023 (*.partial.bak preserved)
python 02_process_physics.py --config configs/filled_jan2023.json # build refilled split in data_filled/
python 06_interp_freeze.py --steps filled                         # evaluate all seeds on refilled test set
python 07_interp_filters.py                                       # Phase 1: layer-1 filters & IVT* (H1)
python 08_interp_dissect.py                                       # Phase 2: Network Dissection, ablation, head (H2)
python 09_interp_probes.py                                        # Phase 3: probes, logit decomposition, TCAV (H3, H8)
python 10_interp_attribution.py                                   # Phase 4: fidelity report card, budgets, CRP (H4)
```

Every dissection script defaults to `--config configs/interpret_13winter.json` and accepts `--variant primary|filled`, `--device`, and `--seeds`.

---

## Repository Layout

```text
.
├── 01_fetch_data.py ... 05_generate_plots.py       # Part I thin CLI entry points
├── 06_interp_freeze.py ... 10_interp_attribution.py # Part II dissection entry points
├── smoke_test.py, test_connection.py               # Synthetic E2E verification & CDS check
├── ar_pipeline/                                    # Reusable physics, modeling & verification package
│   ├── config.py, cli.py, fetch.py, io_era5.py
│   ├── ivt.py, labeling.py, patches.py, processing.py
│   ├── models.py, train.py, baselines.py, metrics.py
│   ├── saliency.py, plotting.py, synthetic.py
│   └── interpret/                                  # Dissection Phases 0-4 modules
│       ├── config.py, common.py, freeze.py, filters.py
│       ├── dissection.py, head.py, concepts.py, probes.py
│       ├── attribution.py, fidelity.py, grading.py
│       ├── bootstrap.py, plots.py
├── configs/
│   ├── interpret_13winter.json                     # Pre-registered dissection thresholds & seeds
│   ├── filled_jan2023.json                         # Refilled Jan 2023 test-split override
│   └── trackb_51day.json                           # 51-day base-rate-shift comparison config
├── data/
│   ├── models/simple_cnn.pth                       # Reference seed-42 checkpoint (Git LFS)
│   ├── figures/, results/                          # Verification figures, metrics JSON/MD
│   ├── interpret/                                  # hypotheses.json, phase0..phase4, seeds/
│   ├── interpret_filled/phase0/                    # Jan 2023 refill comparison outputs
│   └── trackb_51day_outputs/                       # 51-day comparison figures, model, results
├── environment.yml, requirements.txt
└── LICENSE
```

Raw ERA5 NetCDF files (`data/raw/`), processed patch arrays (`data/processed/`, `data_filled/`), and per-patch attribution caches (`data/interpret*/cache/`) are gitignored and fully reproducible via stages `01`–`02` and `06`–`10`.

---

## Reproducibility & Numerical Notes

- **Standardization & Zero-Padding Level:** `SimpleCNN` operates on standardized inputs `z = (log1p(IVT) − 4.9952) / 0.8711` (natural log). Consequently, convolution zero-padding (`z = 0`) represents **`IVT = expm1(4.9952) ≈ 146.7 kg m⁻¹ s⁻¹`**, not zero moisture transport (`0 kg m⁻¹ s⁻¹`). Attribution methods wrap the detector in `NormalizedModel` (`ar_pipeline/models.py`) so gradients are taken with respect to physical `log1p(IVT)`, and Phase 1 effective filter thresholds `IVT*` invert this standardization explicitly.
- **Apple Silicon (MPS) Batched Gradient Fallback:** On Apple MPS, batched input gradients returned `NaN` for all but every 16th sample during full-sample saliency attribution. `models.gradient_device` now compares device input gradients against CPU on a verification batch before any gradient-based attribution and falls back to CPU automatically on mismatch; stage `04` also asserts that `≥ 99%` of saliency maps are finite.
- **Deterministic Checkpoints & Git LFS:** All checkpoints (`*.pth`), arrays (`*.npz`), and concept tables (`*.parquet`) are stored via Git LFS and loaded with `torch.load(..., weights_only=True)`. Random seeds (`random`, `numpy`, `torch`) are explicitly controlled via `models.set_seed`.

## License

Released under the [MIT License](LICENSE).
