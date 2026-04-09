#!/bin/bash
# run_pipeline.sh — full end-to-end pipeline
# Usage: bash run_pipeline.sh

set -e  # stop on any error

PYTHON="venv/bin/python"

echo "================================================"
echo " Space Debris Trajectory & Collision Pipeline"
echo "================================================"

echo ""
echo "[1/6] Downloading TLE data and generating orbital positions..."
$PYTHON scripts/download_data.py

echo ""
echo "[2/6] Preprocessing — normalizing and building sequences..."
$PYTHON scripts/preprocess.py

echo ""
echo "[3/6] Training GRU model..."
$PYTHON scripts/train_gru.py

echo ""
echo "[4/6] Evaluating model accuracy..."
$PYTHON scripts/evaluate.py

echo ""
echo "[5/6] Running collision detection (500 objects, 50km threshold)..."
$PYTHON scripts/collision.py --steps 6 --threshold 50 --max_objects 500

echo ""
echo "[6/6] Scoring conjunction risks..."
$PYTHON scripts/risk_score.py

echo ""
echo "================================================"
echo " Pipeline complete. Outputs:"
echo "   data/space_debris_dataset.csv"
echo "   data/conjunctions.csv"
echo "   data/risk_scores.csv"
echo ""
echo " Start the dashboard:"
echo "   cd app && ../venv/bin/python app.py"
echo "   Open http://localhost:5000"
echo "================================================"
