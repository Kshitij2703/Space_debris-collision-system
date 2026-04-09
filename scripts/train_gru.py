import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

# ── Config ────────────────────────────────────────────────────────────────────
DATA_DIR   = "data/processed"
MODEL_PATH = "data/processed/gru_model.pt"
HIDDEN     = 256
LAYERS     = 2
DROPOUT    = 0.2
BATCH      = 2048
EPOCHS     = 60
LR         = 1e-3

# ── Device ────────────────────────────────────────────────────────────────────
device = (
    torch.device("mps")  if torch.backends.mps.is_available() else
    torch.device("cuda") if torch.cuda.is_available()         else
    torch.device("cpu")
)
print(f"Using device: {device}")

# ── Model ─────────────────────────────────────────────────────────────────────
class GRUModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.gru = nn.GRU(input_size=6, hidden_size=HIDDEN,
                          num_layers=LAYERS, batch_first=True,
                          dropout=DROPOUT)
        self.fc  = nn.Linear(HIDDEN, 3)

    def forward(self, x):
        out, _ = self.gru(x)
        return self.fc(out[:, -1, :])

# ── Data ──────────────────────────────────────────────────────────────────────
X_train = torch.from_numpy(np.load(f"{DATA_DIR}/X_train.npy"))
y_train = torch.from_numpy(np.load(f"{DATA_DIR}/y_train.npy"))
X_test  = torch.from_numpy(np.load(f"{DATA_DIR}/X_test.npy"))
y_test  = torch.from_numpy(np.load(f"{DATA_DIR}/y_test.npy"))

train_loader = DataLoader(TensorDataset(X_train, y_train),
                          batch_size=BATCH, shuffle=True,  pin_memory=False)
test_loader  = DataLoader(TensorDataset(X_test,  y_test),
                          batch_size=BATCH, shuffle=False, pin_memory=False)

# ── Train ─────────────────────────────────────────────────────────────────────
model     = GRUModel().to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=LR)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=3, factor=0.5)
criterion = nn.MSELoss()

best_test_loss = float("inf")

for epoch in range(1, EPOCHS + 1):
    model.train()
    train_loss = 0.0
    for xb, yb in train_loader:
        xb, yb = xb.to(device), yb.to(device)
        optimizer.zero_grad()
        loss = criterion(model(xb), yb)
        loss.backward()
        optimizer.step()
        train_loss += loss.item() * len(xb)
    train_loss /= len(X_train)

    model.eval()
    test_loss = 0.0
    with torch.no_grad():
        for xb, yb in test_loader:
            xb, yb = xb.to(device), yb.to(device)
            test_loss += criterion(model(xb), yb).item() * len(xb)
    test_loss /= len(X_test)

    scheduler.step(test_loss)
    lr_now = optimizer.param_groups[0]['lr']
    print(f"Epoch {epoch:02d}/{EPOCHS}  train={train_loss:.6f}  test={test_loss:.6f}  lr={lr_now:.2e}")

    if test_loss < best_test_loss:
        best_test_loss = test_loss
        torch.save(model.state_dict(), MODEL_PATH)

print(f"\nBest model saved to {MODEL_PATH}  (test_loss={best_test_loss:.6f})")
