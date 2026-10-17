# Space Debris Trajectory Forecasting & Collision Prediction

An end-to-end AI pipeline that forecasts future positions of space debris and satellites, and detects potential collision risks between objects in orbit.

## Overview

- Fetches real TLE data from [CelesTrak](https://celestrak.org) for 14,702 objects
- Propagates orbital positions using `sgp4` at 10-minute intervals over 24 hours
- Trains a GRU deep learning model to predict future positions
- Detects conjunction events (close approaches) between object pairs
- Serves results via a Flask web dashboard

## Project Structure

```
space-debris/
├── data/
│   ├── space_debris_dataset.csv     # Raw orbital data (2.48M rows) — not committed
│   ├── conjunctions.csv             # Flagged collision risks
│   └── processed/                   # Preprocessed arrays & model — not committed
├── scripts/
│   ├── download_data.py             # Fetch TLEs, propagate with sgp4
│   ├── preprocess.py                # Normalize, build sequences, split
│   ├── train_gru.py                 # GRU training with LR scheduling
│   ├── evaluate.py                  # Real-world km error metrics
│   ├── predict.py                   # Per-object trajectory forecast
│   └── collision.py                 # Pairwise conjunction detection
├── app/
│   ├── app.py                       # Flask web app
│   └── templates/index.html
├── requirements.txt
└── run_pipeline.sh                  # Run full pipeline end-to-end
```

## Setup

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

## Running the Pipeline

Run all stages in order:

```bash
bash run_pipeline.sh
```

Or run individual steps:

```bash
# 1. Download & propagate TLE data
python scripts/download_data.py

# 2. Preprocess & build sequences
python scripts/preprocess.py

# 3. Train GRU model
python scripts/train_gru.py

# 4. Evaluate on test set
python scripts/evaluate.py

# 5. Detect conjunctions (500 objects, 1-hour horizon, 50km threshold)
python scripts/collision.py --steps 6 --threshold 50 --max_objects 500

# 6. Predict trajectory for a specific object
python scripts/predict.py --object "COSMOS 2251 DEB" --steps 6
```

## Web Dashboard

```bash
cd app
python app.py
```

Open [http://localhost:5000](http://localhost:5000)

Features:
- Browse all tracked objects and predict their trajectories
- View flagged conjunction pairs with risk scores (LOW / MEDIUM / HIGH / CRITICAL)
- Visualise close approaches between any two objects

## Model

| Detail | Value |
|---|---|
| Architecture | GRU, 2 layers, hidden size 256 |
| Parameters | ~800K |
| Input | 12 timesteps × 6 features (x, y, z, vx, vy, vz) |
| Output | Predicted position (x, y, z) at next 10-min step |
| Training data | 1,843,180 sequences |
| Median position error | 31.6 km (10-min ahead) |
| Training hardware | Apple M4 (MPS backend) |

## Key Results

- 14,702 objects tracked across LEO, MEO, and GEO
- 65 conjunctions flagged (500 objects, 1-hour horizon, 50 km threshold)
- Closest approach: **6.99 km** — 2026-052D vs 2026-052E at +10 min

## Limitations

- Median error of ~31 km is sufficient for conjunction screening but not for operational collision avoidance (which requires meter-level precision)
- Velocity is held constant during autoregressive prediction — accuracy degrades beyond ~3–4 steps
- Model covers all orbital regimes with a single architecture; a regime-specific ensemble would improve accuracy
- Training targets are themselves SGP4 propagations, so the GRU learns to approximate SGP4. It has not yet been compared against simple baselines (constant-velocity extrapolation, or SGP4 propagated from an older TLE epoch); that comparison is the next step to show where a learned model adds value (e.g. learning TLE error growth from real tracking data)

## Requirements

See `requirements.txt`. Key dependencies: `torch`, `sgp4`, `pandas`, `numpy`, `scikit-learn`, `flask`.
