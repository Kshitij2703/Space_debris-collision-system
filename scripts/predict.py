"""
predict.py — given an object name, predict its next N positions using the trained GRU.
Usage: python scripts/predict.py --object "COSMOS 2251 DEB" --steps 6
"""
import argparse
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import joblib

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

def load_model():
    m = GRUModel().to(device)
    m.load_state_dict(torch.load(f"{DATA_DIR}/gru_model.pt", map_location=device))
    m.eval()
    return m

def predict_steps(object_name, steps, model, scaler):
    df = pd.read_csv(CSV_PATH)
    obj_df = df[df["object"] == object_name].tail(SEQ_LEN).reset_index(drop=True)

    if len(obj_df) < SEQ_LEN:
        raise ValueError(f"Not enough history for '{object_name}' (need {SEQ_LEN} rows)")

    features = ["x", "y", "z", "vx", "vy", "vz"]
    window = scaler.transform(obj_df[features].values).astype(np.float32)  # (12, 6)

    predictions = []
    with torch.no_grad():
        for _ in range(steps):
            x = torch.from_numpy(window[np.newaxis]).to(device)   # (1, 12, 6)
            pred_norm = model(x).cpu().numpy()[0]                  # (3,) normalized x,y,z

            # inverse transform position only
            pos = pred_norm * scaler.scale_[:3] + scaler.mean_[:3]
            predictions.append(pos)

            # slide window: append pred as next step (vx,vy,vz held from last known)
            last_v = window[-1, 3:]
            new_row = np.concatenate([pred_norm, last_v])
            window = np.vstack([window[1:], new_row])

    return np.array(predictions)   # (steps, 3) in km

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--object", required=True, help="Object name as in dataset")
    parser.add_argument("--steps",  type=int, default=6, help="Number of 10-min steps to predict")
    args = parser.parse_args()

    scaler = joblib.load(f"{DATA_DIR}/scaler.pkl")
    model  = load_model()

    preds = predict_steps(args.object, args.steps, model, scaler)

    print(f"\nPredicted positions for: {args.object}")
    print(f"{'Step':>4}  {'x (km)':>12}  {'y (km)':>12}  {'z (km)':>12}")
    print("-" * 46)
    for i, (x, y, z) in enumerate(preds, 1):
        print(f"{i:>4}  {x:>12.3f}  {y:>12.3f}  {z:>12.3f}")

if __name__ == "__main__":
    main()
