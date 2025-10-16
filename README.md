# DDoS Detection via Behavioral Windowing (Systems + ML/DL)

A practical DDoS detector that works at the **destination‑window** level (200 packets or N‑second bins).
It computes **behavioral features** (UDP/TCP mix, source‑entropy, fan‑in spikes, bursts, rolling deltas), trains **leakage‑safe** ML models, and reports an **operator‑friendly low‑FPR** operating point.

- **Systems**: reproducible CLI (`train / eval / cv / stream`), sklearn Pipelines, Makefile, tests.
- **ML/DL**: Logistic Regression / HistGradientBoosting baselines; **optional one‑class fallback**; **time‑windowing** when `Time` exists; hook for a temporal CNN.

## Why this repo

Per‑packet models that see raw IPs/ports can look “perfect” on local splits yet collapse on new captures.
This project enforces **cross‑capture** evaluation, **no raw IP features**, and **low‑FPR thresholds**, so reported numbers reflect **real‑world generalization**, not memorization.

## Data

Place your dataset ZIP at:

```
data/Ann (1).zip
```

The code reads CSVs directly from the ZIP (no extraction).

**Default split**

- **Train**: `CSV Files/Combined.csv`, `CSV Files/Normal Traffic Formatted.csv`, `CSV Files/LoicUDP.csv`, `CSV Files/LoicTCP.csv`
- **Test (unseen)**: `CSV Files/NewComb2.csv`, `TestingData.csv`

You can change which files are used via `--include "FileA.csv,FileB.csv"`.

## Install

```bash
python -m venv .venv
# macOS/Linux
. .venv/bin/activate
# Windows PowerShell
# .\.venv\Scripts\Activate.ps1

pip install -U pip
pip install -r requirements.txt
```

**Requirements**: Python 3.10+; recent `scikit‑learn`, `pandas`, `numpy`, `click`, `rich`.

## Quickstart

```bash
# Train on default train set and evaluate on unseen captures
python -m ddospipeline.cli train --zip "data/Ann (1).zip" --out artifacts --model lr
python -m ddospipeline.cli eval  --zip "data/Ann (1).zip" --out artifacts
```

Outputs (in `artifacts/`):

- `model.pkl` – trained sklearn pipeline
- `metrics.txt` – ROC‑AUC, PR‑AUC, F1/BalAcc @ 0.5, and **≤1% FPR operating point** with confusion matrices
- `window_features.csv.gz` – window‑level feature table

## CLI Reference (most used)

**Train**

```bash
python -m ddospipeline.cli train   --zip "data/Ann (1).zip"   --out artifacts   --model lr   --window 200   --time-secs 2   --include "CSV Files/Combined.csv,CSV Files/LoicUDP.csv,CSV Files/Normal Traffic Formatted.csv"
```

- `--model`: `lr` (default) or `hgb`
- `--window`: packet‑count windows when no `Time` column
- `--time-secs`: prefer **time windows** when `Time` exists (falls back to packet windows otherwise)
- `--include`: restrict to specific CSVs inside the ZIP

> If your train slice becomes **single‑class**, the CLI **fails fast** with a clear message.

**Evaluate saved model**

```bash
python -m ddospipeline.cli eval --zip "data/Ann (1).zip" --out artifacts
```

**Grouped Cross‑Validation (by destination IP)**

```bash
# Narrow experiment (as a demo): only Data.csv + TestingData.csv
python -m ddospipeline.cli cv --zip "data/Ann (1).zip" --include "Data.csv,TestingData.csv" > artifacts/cv.json

# Default broader CV (recommended)
python -m ddospipeline.cli cv --zip "data/Ann (1).zip" > artifacts/cv_default.json
```

- Uses **GroupKFold** by `dst_ip`.
- **Auto one‑class fallback** (IsolationForest) if a fold’s train is single‑class.
- Prints a JSON with per‑fold and mean metrics.

**Streaming simulation (window‑by‑window alerts)**

```bash
python -m ddospipeline.cli stream --zip "data/Ann (1).zip" --out artifacts --dst-ip 10.0.0.1
```

## Features (high level)

- **Behavioral**: packet count, mean/std packet length, UDP/TCP fractions, UDP↔TCP ratio, dominant app‑layer fraction
- **Dispersion**: unique source IPs/ports, Shannon entropy of source IP/port
- **Temporal context**: lag‑1, 3‑window rolling mean/std, z‑scores, deltas; burst flag (packets > 2× recent mean)
- **No raw IPs** fed into the model; ports are **bucketed** (well‑known / registered / ephemeral)
- **Window label**: `1` if ≥ 40% of packets in the window have `target=1` (configurable in code)

## Interpreting the metrics

- The detector picks a **threshold** that yields **FPR ≤ 1%** and reports TPR/F1/Confusion at that **low‑FPR operating point** (operator‑friendly).
- It also reports standard ROC‑AUC/PR‑AUC and F1/BalAcc at threshold 0.5 for orientation.

## Reproduced results (from real runs on this repo)

**Cross‑capture hold‑out (default broader split; Logistic Regression)**
- ROC‑AUC ≈ **0.73**
- TPR ≈ **0.42** @ **FPR ≤ 1%**
- (Full details appear in `artifacts/metrics.txt` after `train` + `eval`.)

**Destination‑grouped CV on only `Data.csv` + `TestingData.csv` (demo):**
- Mean ROC‑AUC ≈ **0.54**
- Mean PR‑AUC ≈ **0.70**
- Mean TPR ≈ **0.38** @ **FPR ≤ 1%**
- (Saved as `artifacts/cv_demo_only_Data_and_Testing.json` in the repo bundle I shared.)

> Narrow file selections can produce **class‑imbalanced folds**; the CV command switches to **one‑class** mode automatically for such folds.

## Repository layout

```
src/ddospipeline/
  cli.py            # train / eval / cv / stream
  io.py             # robust CSV-in-ZIP reader + normalization
  windowing.py      # packet or time windows + temporal features
  features.py       # ColumnTransformer (one-hot + scaling + impute)
  models.py         # LR / HGB + IsolationForest (fallback)
  metrics.py        # ROC/PR + low-FPR selection
artifacts/          # model, metrics, CV JSON (gitignored except .gitkeep / small JSONs)
data/               # put Ann (1).zip here (gitignored)
tests/              # smoke tests
Makefile            # setup, reproduce
```

## Troubleshooting

- **“No frames built — check `--include` and ZIP contents”**
  Don’t over‑restrict `--include`. Try without it; then add files gradually.

- **“Train windows have a single class”**
  Add both **normal** and **attack** CSVs to the train side (e.g., include `Normal Traffic Formatted.csv` and `Loic*.csv`).
  Or run `cv` (auto one‑class fallback), or use time windows (`--time-secs`) if `Time` exists.

- **Windows paths**
  Always **quote** the dataset path: `"data/Ann (1).zip"`.

- **Imports / src layout**
  Always run commands as a **module**: `python -m ddospipeline.cli ...`

## Extending

- Swap `--model lr` for `--model hgb` to try a non‑linear tree baseline.
- Add a **temporal CNN**/RNN over window sequences (hooks already present).
- Add NetFlow/sFlow ingestion if you want to move beyond CSVs.
- Plot ROC/PR curves from `artifacts/metrics.txt` and `artifacts/cv*.json` for reports.

## License

MIT
