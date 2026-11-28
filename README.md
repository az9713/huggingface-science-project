# Hugging Science and a Bay Area temperature benchmark

A public research record of learning about Hugging Science, implementing and evaluating a small weather project, and creating a verified **private** Hugging Face dataset.

**[Live project site](https://az9713.github.io/huggingface-science-project/)** · [Results](https://az9713.github.io/huggingface-science-project/results.html) · [Code walkthrough](https://az9713.github.io/huggingface-science-project/implementation.html) · [Participation](https://az9713.github.io/huggingface-science-project/participation.html) · [Full checksum receipt](https://az9713.github.io/huggingface-science-project/verification.html)

Published November 27, 2026. Data vintage: summers 2024–2025. Independent, AI-assisted work by **az9713**, without independent peer review or official endorsement. **No project license has been selected.** This is a public research/code record, not an openly licensed release.

## Hugging Science, the Hub and our participation

[Hugging Science](https://huggingface.co/hugging-science) is an AI-for-science community using Hugging Face. Its stated work includes shared benchmarks, reusable tools, collaborative scientific problems and interdisciplinary learning. Curation and infrastructure are useful contributions alongside new models.

The **Hugging Face Hub** hosts models, datasets and applications called Spaces. **Hugging Science** is a community using that ecosystem. **Our project** is an independent airport forecast benchmark in a personal namespace. A personal repository does not establish formal organization membership, a collaboration or endorsement.

As checked November 27, 2026, the Hub organization is active; its [old GitHub organization](https://github.com/hugging-science) was archived April 27, 2026. Use the current community links on the Hub card. We have not applied for membership or submitted a community message. Our completed participation so far is learning, building, evaluating and documenting this artifact.

## From sources to development

The starting sources were a supplied transcript of [AI for Science at Hugging Face](https://www.youtube.com/watch?v=oFI3ohzJDTY), a saved organization page, and an initial Bay Area proposal notebook/HTML. The video features Emma Scharfmann and Aritra Roy Gosthipaty. Its title and Hugging Face channel were verified against YouTube metadata; the local transcript does not establish its publication date, and no complete audio/visual audit is claimed.

Two primary articles supplied weather context:

- [Making open-source AI weather forecasting models easy to run](https://huggingface.co/blog/hugging-science/earthmover-hf), September 8, 2026: practical data access, inference and evaluation around open weather models.
- [Do we really need bigger AI weather forecasting models to improve resolution?](https://huggingface.co/blog/EmmaScharfmann/downscaling-a-weather-forecasting-model), October 20, 2026: local refinement of coarse forecasts; its [France neural downscaler](https://github.com/EmmaScharfmann/weather-forecast-model-downscaler) is a separate implementation.

Our adaptation was to measure simple post-processing first. We did not execute Aurora, AIFS or the France neural downscaler. Their reported improvements are not our results. Full supplied transcripts, saved third-party pages and raw downloads are not redistributed here. The [source register](https://az9713.github.io/huggingface-science-project/sources.html) records roles, dates, coverage limits and original-file fingerprints.

The initial notebook compared nearest-grid, bilinear, fixed-elevation and station-bias forecasts. A concurrent smoke run hit a fatal native ecCodes parsing failure. The repair places one reentrant lock around the **entire native handle lifetime**, from message construction through lazy reads to release. Four workers can still download concurrently.

Development strengthened the references with station mean/median corrections, land-aware sampling, seasonal-median and persistence baselines, ridge candidates, GFS MOS and HRRR. Training fits parameters; validation chooses model identities. A local design freeze records code, protocol, training-row and parameter hashes before the first recorded 2025 retrieval. This is traceability, not external preregistration.

## What is the Bay Area airport temperature project?

It tests two questions:

1. Does a fixed elevation correction improve a 24-hour GFS temperature forecast relative to bilinear interpolation?
2. Does a small residual model using forecast temperature, wind, humidity and station identity improve on a strong calibrated baseline?

Each case is one airport and one afternoon. Sites: **SFO, HAF, OAK, SJC, LVK, CCR, STS and APC**. Forecast: **00 UTC initialization, +24 hours, 2 m air temperature**, verified at **17:00 PDT**. The 0.25° GFS output grid is sampled at known airports. This does not create a high-resolution neighborhood map or predict daily maximum temperature.

| Split | Local verification period | Expected cases | Matched targets |
|---|---|---:|---:|
| Train | June–August 2024 | 736 | 732 |
| Validation | September 2024 | 240 | 239 |
| Test | June–September 2025 | 976 | 969 |

There are 1,952 planned station-days and 1,940 matched targets. Missing targets remain in the private full ledger. The 2025 test is now open; further model selection using it would require a new untouched period for confirmatory claims.

## How the code works

[benchmark.py](benchmark.py) is the frozen implementation; [benchmark-protocol.json](benchmark-protocol.json) defines the study. The [illustrated walkthrough](https://az9713.github.io/huggingface-science-project/implementation.html) explains the pipeline and includes a synthetic correction calculator.

| Component | Responsibility |
|---|---|
| `read_url` | Public source access, content-checked cache, bounded retries, IEM pacing, strict HTTP byte-range checks and retrieval receipts. |
| `field_range`, `validate_time`, `decode_global` | Locate GRIB messages and enforce the requested cycle, lead, validity, units, parameter and output-grid geometry. Native decoding is locked. |
| `sample_forecast` | Nearest and four-corner bilinear sampling; land-only weight renormalization with the frozen fallback rule and recorded distance. |
| `get_gfs`, `get_hrrr`, `get_mos` | GFS fields, nearest-native-grid HRRR and exact-cycle/valid-time MOS guidance. |
| `observations`, `collect` | IEM routine reports and metadata; target matching within ±10 minutes; offsets, QC and missingness. Persistence never uses a report after initialization. |
| `feature_matrix`, `fit_models`, `predict` | Training-only station corrections, standardization and residual ridge models; frozen prediction on validation/test. |
| `select_models`, `run` | Validation model selection; freeze checks before release/test execution. |
| `summarize`, `block_interval`, `export_results` | MAE/RMSE/signed bias, paired day-block intervals, coverage and auditable outputs. |

The fixed terrain correction is:

```text
T_fixed = T_bilinear - 6.5 × (z_station - z_GFS) / 1000
```

Temperature is Celsius and height is metres. A station below the model terrain is warmed by that assumption. Coastal inversions make its usefulness an empirical question.

Station mean-bias calibration adds `mean_train(observed - bilinear | station)`; a median variant is also tested. It corrects known-site error, rather than recovering unobserved spatial detail.

The flow model learns `observed - bilinear` from eight station indicators, forecast temperature, 10 m u/v wind, 2 m humidity and interactions of temperature/wind with `1 - land_weight`. Features use training means and standard deviations. Ridge penalties are 1, 10 and 100, with an unpenalized global intercept. Validation selected alpha 100 and bilinear mean bias as the simple reference. Neither is refitted on validation. There is no ablation isolating wind/humidity from the other features.

## Results and conclusions

MAE is average absolute error; lower is better. Bias is forecast minus observation.

| Test method | Cases | MAE °C | RMSE °C | Bias °C |
|---|---:|---:|---:|---:|
| Bilinear GFS | 969 | 1.918 | 2.463 | +0.136 |
| Fixed elevation | 969 | 2.096 | 2.778 | +0.882 |
| Bilinear mean bias | 969 | 1.576 | 1.983 | +0.456 |
| Bilinear median bias | 969 | 1.582 | 1.994 | +0.453 |
| Flow ridge, alpha 100 | 969 | 1.588 | 1.995 | +0.462 |
| GFS MOS | 953 | 1.279 | 1.674 | -0.014 |
| HRRR nearest | 969 | 2.138 | 2.703 | -1.067 |

There **are** useful conclusions, within this study's narrow scope:

- **Fixed elevation worsened error:** paired MAE change +0.178°C versus bilinear; seven-day block-bootstrap 95% interval [+0.098,+0.268]°C.
- **Calibration was a strong reference:** MAE fell 17.8% versus raw bilinear; paired change -0.342°C, interval [-0.481,-0.232]°C. Improved absolute error need not imply reduced signed bias.
- **The selected flow model did not demonstrate additional skill:** +0.012°C versus calibration, interval [-0.033,+0.042]°C. It did not reach the frozen 0.2°C practical-improvement threshold. This is not proof that these predictors can never help.
- **MOS was stronger on common availability:** 1.279°C versus calibration's 1.556°C on the same 953 cases. Comparing against calibration's 969-case score would be the wrong paired comparison.
- **Validation rankings can reverse:** ridge beat calibration on validation but not test; fixed elevation similarly improved slightly on validation and worsened on test.

Intervals use 5,000 non-circular moving blocks of calendar days, jointly across stations; seven days is primary, with three-/14-day sensitivity checks. Weather persistence and spatial correlation mean 969 station-days are not 969 independent realizations. Secondary comparisons are exploratory. [All methods and aggregate evidence](https://az9713.github.io/huggingface-science-project/results.html).

### What remains unresolved

Eight known airports, one afternoon hour and one held-out summer cannot establish neighborhood-scale skill, unseen-site transfer, other seasons or interannual robustness. HRRR is sampled at its nearest point; its score is not a general ranking of forecast systems. MOS has a different training history, so its practical advantage is not an isolated architecture comparison. Actual dissemination latency is not modeled.

The land fallback at HAF moved about 22 km and may sample a different local climate. Marine layers and inversions are plausible explanations, not causally established mechanisms. Station observations retain QC and representativeness limitations. No neural downscaler, probabilistic forecast or rare-event reliability claim was evaluated.

A stronger next study would freeze another period before examining it, test held-out stations separately, and ablate wind/humidity against the same model with station identity and temperature alone.

## Run the benchmark

The recorded environment was Windows with Python 3.13.5. Linux/Colab execution remains unverified. Use a virtual environment:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-benchmark.txt
python -m unittest -v test_benchmark
python benchmark.py --stage smoke
python benchmark.py --stage develop
python benchmark.py --stage release
```

Public NOAA/IEM inputs require **no weather API key, Hugging Face login or GPU**. Network access, native ecCodes support, disk and runtime are required. The full original execution took about 26.5 minutes across 244 dates, without failed dates; that timing is not a guarantee. Archive revisions can change reproduction.

After a full rerun, `python verify_benchmark_results.py` audits local scores, the freeze and source payloads; it needs the raw cache. The script's output folder is created when needed. The six focused tests, Windows Jupyter smoke execution, separate recalculation of 30 overall scores and 2,315 successful source-receipt checks support execution and traceability. They are not external peer review. Reproducing 2025 does not create a new untouched test.

## Creation of the private Hugging Face dataset

The artifact is [az9713/bay-area-airport-temperature-benchmark](https://huggingface.co/datasets/az9713/bay-area-airport-temperature-benchmark). The link requires owner authorization.

![Private Hugging Face dataset page for az9713/bay-area-airport-temperature-benchmark, showing the private badge and dataset card](docs/assets/huggingface_dataset_screenshot.png)

*Evidence of our independent AI-for-science project on the Hugging Face Hub. The screenshot shows the personal repository under `az9713`, its **private** badge, dataset card and 4.21 MB file size.*

1. Create a dataset under `az9713` with **Private** selected.
2. Add a card with explicit train/validation/test paths, a consistent 37-column nullable schema, sources and limits.
3. Upload 36 reviewed files with nested paths preserved, excluding credentials and raw caches.
4. Check the hosted card and the private status in Settings.
5. Download all files and compare SHA-256 with the prepared snapshot; separately test anonymous access.

**Full verification passed:** 36/36 prepared files match, including the upload manifest. The extra Hub-generated `.gitattributes` was downloaded and fingerprinted separately. Revision `cb9310f91315d32148a268f885b85f1e67988b67` remained unchanged. Anonymous requests to the repository and README returned HTTP 401. [Complete HTML receipt](https://az9713.github.io/huggingface-science-project/verification.html).

The private web viewer currently requires PRO or a Team/Enterprise organization. Its absence is separate from file storage and the locally verified split schema. This GitHub repository and Pages site publish **code, documentation and aggregate results only**. Detailed CSVs, raw downloads and private snapshots remain excluded. The Hugging Face repository stays private.

## Provenance and responsibilities before a public dataset release

NOAA GFS/HRRR and IEM station/MOS archives provide the scientific inputs. Corrected forecasts and paired exports are derived products, not original unaltered NOAA data. Preserve attribution, identify modifications and avoid implied endorsement. See [NOAA terms](https://registry.opendata.aws/noaa-gfs-bdp-pds/) and the [IEM usage policy](https://mesonet.agron.iastate.edu/disclaimer.php).

**The project license remains undecided.** Public visibility is not a general redistribution license; do not assume MIT or Creative Commons. Upstream rights remain separate. [GitHub explains the distinction](https://docs.github.com/en/repositories/managing-your-repositorys-settings-and-features/customizing-your-repository/licensing-a-repository).

Before making the detailed dataset public, the owner should choose deliberate licenses, confirm source rights, inspect files/history for unintended disclosures, and document data vintage, schema, units, matching, missingness, source hashes, AI assistance and scientific limits. Preserve the frozen record, explain substantive corrections and clearly state that test targets are already open. Decide a realistic best-effort maintenance policy rather than promising continuous updates or support.

The owner remains responsible for scientific claims. Follow Hub terms and the current community guidance; formal membership, collaboration and endorsement must only be claimed when they exist. A short reproducibility or negative-result report could be a future community contribution, after deciding what to share. No such message or application has been sent. [Responsibilities and next steps](https://az9713.github.io/huggingface-science-project/participation.html).

The frozen protocol's `publication` field records its earlier local-only phase. This later public repository is a limited code/documentation/aggregate export; the scientific protocol bytes are unchanged.

## Repository layout

```text
benchmark.py                    Frozen scientific implementation
benchmark-protocol.json         Frozen study settings
bay-area-microclimate.ipynb      Self-contained notebook, no executed outputs
test_benchmark.py               Six focused tests
verify_benchmark_results.py     Local rerun/source audit
requirements-benchmark.txt      Pinned scientific dependencies
docs/                          Live HTML site and aggregate evidence
scripts/verify_publication.py   Public-file and local-link checks
```

The site is static HTML/CSS/JavaScript and does not execute forecasts or accept credentials. The specifically approved dataset screenshot is included. Supplied source copies, other screenshots, detailed CSVs, downloaded data, private snapshots and local credentials remain excluded by the publication allowlist.
