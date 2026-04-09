"""
collision.py — predict future positions of all objects and flag close approaches.
Usage: python scripts/collision.py --steps 6 --threshold 50
"""
import argparse
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import joblib
from itertools import combinations

DATA_DIR   = "data/processed"
CSV_PATH   = "data/space_debris_dataset.csv"
SEQ_LEN    = 12
HIDDEN, LAYERS = 256, 2

device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

class GRUModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.gru = nn.GRU(input_size=6, hidden_size=HIDDEN,
                          num_layers=LAYERS, batch_first=True, dropout=0.2)
        self.fc  = nn.Linear(HIDDEN, 3)
    def forward(self, x):
        out, _ = self.gru(x)
        return self.fc(out[:, -1, :])

def batch_predict(windows_norm, model, batch_size=512):
    """windows_norm: (N, 12, 6) → predicted next pos normalized (N, 3)"""
    preds = []
    with torch.no_grad():
        for i in range(0, len(windows_norm), batch_size):
            xb = torch.from_numpy(windows_norm[i:i+batch_size]).to(device)
            preds.append(model(xb).cpu().numpy())
    return np.concatenate(preds, axis=0)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps",     type=int,   default=6,   help="10-min steps to predict ahead")
    parser.add_argument("--threshold", type=float, default=50,  help="Conjunction distance threshold (km)")
    parser.add_argument("--max_objects", type=int, default=500, help="Max objects to check (for speed)")
    args = parser.parse_args()

    scaler = joblib.load(f"{DATA_DIR}/scaler.pkl")
    model  = GRUModel().to(device)
    model.load_state_dict(torch.load(f"{DATA_DIR}/gru_model.pt", map_location=device))
    model.eval()

    features = ["x", "y", "z", "vx", "vy", "vz"]

    print("Loading data...")
    df = pd.read_csv(CSV_PATH)

    # Keep objects that have enough history; limit for speed
    objects = [name for name, g in df.groupby("object") if len(g) >= SEQ_LEN]
    objects = objects[:args.max_objects]
    print(f"Running on {len(objects)} objects, {args.steps} steps, threshold={args.threshold} km")

    # Build initial windows for all objects
    windows = np.stack([
        scaler.transform(df[df["object"] == name].tail(SEQ_LEN)[features].values)
        for name in objects
    ]).astype(np.float32)   # (N, 12, 6)

    # Autoregressively predict `steps` ahead, storing each step's position
    all_positions = []   # list of (N, 3) arrays in km, one per step
    current_windows = windows.copy()

    for step in range(args.steps):
        pred_norm = batch_predict(current_windows, model)   # (N, 3) normalized
        pos_km    = pred_norm * scaler.scale_[:3] + scaler.mean_[:3]
        all_positions.append(pos_km)

        # slide window forward
        last_v   = current_windows[:, -1, 3:]              # (N, 3) keep last velocity
        new_rows = np.concatenate([pred_norm, last_v], axis=1)[:, np.newaxis, :]  # (N,1,6)
        current_windows = np.concatenate([current_windows[:, 1:, :], new_rows], axis=1)

    # Check all pairs at each step
    print("\nChecking conjunctions...")
    conjunctions = []
    n = len(objects)
    idx = np.arange(n)

    for step_i, pos_km in enumerate(all_positions):
        time_ahead_min = (step_i + 1) * 10
        # vectorised pairwise distance using broadcasting on chunks to save memory
        for i in range(n):
            diffs = pos_km[i+1:] - pos_km[i]              # (n-i-1, 3)
            dists = np.linalg.norm(diffs, axis=1)
            close = np.where(dists < args.threshold)[0]
            for j_rel in close:
                j = i + 1 + j_rel
                conjunctions.append({
                    "object_A":    objects[i],
                    "object_B":    objects[j],
                    "time_ahead":  f"+{time_ahead_min} min",
                    "distance_km": round(float(dists[j_rel]), 2)
                })

    if not conjunctions:
        print(f"No conjunctions found within {args.threshold} km.")
        return

    result = pd.DataFrame(conjunctions).sort_values("distance_km")
    print(f"\n{len(result)} conjunction(s) found:\n")
    print(result.to_string(index=False))
    result.to_csv("data/conjunctions.csv", index=False)
    print(f"\nSaved to data/conjunctions.csv")

if __name__ == "__main__":
    main()
