import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
import joblib
import os

INPUT_PATH = "data/space_debris_dataset.csv"
OUTPUT_DIR = "data/processed"
SEQ_LEN = 12        # 12 steps of history (2 hours at 10-min intervals)
PRED_LEN = 1        # predict next position (x, y, z)
FEATURES = ["x", "y", "z", "vx", "vy", "vz"]
TARGETS = ["x", "y", "z"]


def make_sequences(group_df, scaler):
    vals = scaler.transform(group_df[FEATURES].values)
    X, y = [], []
    for i in range(len(vals) - SEQ_LEN):
        X.append(vals[i : i + SEQ_LEN])
        # target: next position only (x, y, z) — indices 0,1,2
        y.append(vals[i + SEQ_LEN, :3])
    return np.array(X, dtype=np.float32), np.array(y, dtype=np.float32)


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print("Loading data...")
    df = pd.read_csv(INPUT_PATH)
    print(f"  {len(df):,} rows, {df['object'].nunique():,} objects")

    # Fit scaler on all data
    scaler = StandardScaler()
    scaler.fit(df[FEATURES].values)
    joblib.dump(scaler, f"{OUTPUT_DIR}/scaler.pkl")

    # Build sequences per object
    all_X, all_y = [], []
    for name, group in df.groupby("object"):
        if len(group) < SEQ_LEN + PRED_LEN:
            continue
        X, y = make_sequences(group.reset_index(drop=True), scaler)
        all_X.append(X)
        all_y.append(y)

    X = np.concatenate(all_X, axis=0)
    y = np.concatenate(all_y, axis=0)
    print(f"  Total sequences: {len(X):,}  shape: {X.shape}")

    # Shuffle + split 80/20
    idx = np.random.permutation(len(X))
    split = int(0.8 * len(X))
    train_idx, test_idx = idx[:split], idx[split:]

    np.save(f"{OUTPUT_DIR}/X_train.npy", X[train_idx])
    np.save(f"{OUTPUT_DIR}/y_train.npy", y[train_idx])
    np.save(f"{OUTPUT_DIR}/X_test.npy",  X[test_idx])
    np.save(f"{OUTPUT_DIR}/y_test.npy",  y[test_idx])

    print(f"  Train: {len(train_idx):,}  Test: {len(test_idx):,}")
    print(f"Saved to {OUTPUT_DIR}/")


if __name__ == "__main__":
    main()
