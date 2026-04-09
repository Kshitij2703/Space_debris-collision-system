import numpy as np
import torch
import torch.nn as nn
import joblib

DATA_DIR   = "data/processed"
HIDDEN, LAYERS = 256, 2
BATCH = 2048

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

model = GRUModel().to(device)
model.load_state_dict(torch.load(f"{DATA_DIR}/gru_model.pt", map_location=device))
model.eval()

scaler    = joblib.load(f"{DATA_DIR}/scaler.pkl")
pos_mean  = scaler.mean_[:3]
pos_scale = scaler.scale_[:3]

X_test = np.load(f"{DATA_DIR}/X_test.npy")
y_test = np.load(f"{DATA_DIR}/y_test.npy")

preds = []
with torch.no_grad():
    for i in range(0, len(X_test), BATCH):
        xb = torch.from_numpy(X_test[i:i+BATCH]).to(device)
        preds.append(model(xb).cpu().numpy())

y_pred = np.concatenate(preds, axis=0)

y_pred_km = y_pred * pos_scale + pos_mean
y_test_km = y_test * pos_scale + pos_mean

errors = np.linalg.norm(y_pred_km - y_test_km, axis=1)

print(f"Mean error  : {errors.mean():.3f} km")
print(f"Median error: {np.median(errors):.3f} km")
print(f"90th pct    : {np.percentile(errors, 90):.3f} km")
print(f"99th pct    : {np.percentile(errors, 99):.3f} km")
print(f"Max error   : {errors.max():.3f} km")
