import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import joblib
import logging
from flask import Flask, render_template, request, jsonify

logging.basicConfig(level=logging.ERROR)

DATA_DIR = "data/processed"
CSV_PATH = "data/space_debris_dataset.csv"
SEQ_LEN  = 12
HIDDEN, LAYERS = 256, 2

device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

# ── Model ─────────────────────────────────────────────────────────────────────
class GRUModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.gru = nn.GRU(input_size=6, hidden_size=HIDDEN,
                          num_layers=LAYERS, batch_first=True, dropout=0.2)
        self.fc  = nn.Linear(HIDDEN, 3)
    def forward(self, x):
        out, _ = self.gru(x)
        return self.fc(out[:, -1, :])

# ── Load once at startup ──────────────────────────────────────────────────────
scaler = joblib.load(f"{DATA_DIR}/scaler.pkl")
model  = GRUModel().to(device)
model.load_state_dict(torch.load(f"{DATA_DIR}/gru_model.pt", map_location=device))
model.eval()

df = pd.read_csv(CSV_PATH)
all_objects = sorted(df["object"].unique().tolist())

# ── Helpers ───────────────────────────────────────────────────────────────────
def predict_trajectory(name, steps):
    features = ["x", "y", "z", "vx", "vy", "vz"]
    obj = df[df["object"] == name].tail(SEQ_LEN)
    if len(obj) < SEQ_LEN:
        return None, None
    history = obj[["x", "y", "z"]].values.tolist()
    window  = scaler.transform(obj[features].values).astype(np.float32)
    preds   = []
    with torch.no_grad():
        for _ in range(steps):
            x = torch.from_numpy(window[np.newaxis]).to(device)
            p = model(x).cpu().numpy()[0]
            pos = (p * scaler.scale_[:3] + scaler.mean_[:3]).tolist()
            preds.append(pos)
            window = np.vstack([window[1:], np.concatenate([p, window[-1, 3:]])])
    return history, preds

def compute_risk(dists):
    min_d  = min(dists)
    delta  = dists[-1] - dists[0] if len(dists) > 1 else 0
    trend  = "closing" if delta < -2 else "diverging" if delta > 2 else "stable"
    score  = min(100, round(
        max(0, 70 * (1 - min_d / 50)) +
        {"closing": 20, "stable": 10, "diverging": 0}[trend] +
        (10 if min_d < 10 else 0), 1))
    level  = "CRITICAL" if score >= 80 else "HIGH" if score >= 60 else "MEDIUM" if score >= 40 else "LOW"
    return {"min_dist": round(min_d, 2), "trend": trend, "score": score, "level": level}

# ── Flask app ─────────────────────────────────────────────────────────────────
app = Flask(__name__, template_folder="templates")

@app.route("/")
def index():
    conjunctions = []
    try:
        if pd.io.common.file_exists("data/conjunctions.csv"):
            conj = pd.read_csv("data/conjunctions.csv")
            for (a, b), g in conj.groupby(["object_A", "object_B"]):
                risk = compute_risk(g.sort_values("time_ahead")["distance_km"].tolist())
                conjunctions.append({"object_A": a, "object_B": b, **risk})
            conjunctions.sort(key=lambda x: x["score"], reverse=True)
    except Exception as e:
        logging.error("Failed to load conjunctions: %s", e)
    return render_template("index.html", objects=all_objects, conjunctions=conjunctions)

@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json(silent=True)
        if not data:
            return jsonify({"error": "Invalid JSON body"}), 400
        name = data.get("object")
        if not name:
            return jsonify({"error": "Missing field: object"}), 400
        if name not in all_objects:
            return jsonify({"error": f"Unknown object: {name}"}), 404
        steps = int(data.get("steps", 6))
        if not (1 <= steps <= 144):
            return jsonify({"error": "steps must be between 1 and 144"}), 400
        history, preds = predict_trajectory(name, steps)
        if history is None:
            return jsonify({"error": "Not enough history data for this object"}), 400
        return jsonify({"object": name, "history": history, "predictions": preds})
    except Exception as e:
        logging.error("/predict error: %s", e)
        return jsonify({"error": "Internal server error"}), 500

@app.route("/conjunction", methods=["POST"])
def conjunction():
    try:
        data = request.get_json(silent=True)
        if not data:
            return jsonify({"error": "Invalid JSON body"}), 400
        obj_a = data.get("object_A")
        obj_b = data.get("object_B")
        if not obj_a or not obj_b:
            return jsonify({"error": "Missing fields: object_A and object_B required"}), 400
        if obj_a not in all_objects:
            return jsonify({"error": f"Unknown object: {obj_a}"}), 404
        if obj_b not in all_objects:
            return jsonify({"error": f"Unknown object: {obj_b}"}), 404
        if obj_a == obj_b:
            return jsonify({"error": "object_A and object_B must be different"}), 400
        steps = int(data.get("steps", 6))
        if not (1 <= steps <= 144):
            return jsonify({"error": "steps must be between 1 and 144"}), 400
        hist_a, pred_a = predict_trajectory(obj_a, steps)
        hist_b, pred_b = predict_trajectory(obj_b, steps)
        if hist_a is None or hist_b is None:
            return jsonify({"error": "Not enough history data for one or both objects"}), 400
        dists = [float(np.linalg.norm(np.array(a) - np.array(b)))
                 for a, b in zip(pred_a, pred_b)]
        risk = compute_risk(dists)
        return jsonify({
            "object_A": {"name": obj_a, "history": hist_a, "predictions": pred_a},
            "object_B": {"name": obj_b, "history": hist_b, "predictions": pred_b},
            "distances": [round(d, 2) for d in dists],
            "risk": risk
        })
    except Exception as e:
        logging.error("/conjunction error: %s", e)
        return jsonify({"error": "Internal server error"}), 500

if __name__ == "__main__":
    app.run(debug=True, port=5000)
