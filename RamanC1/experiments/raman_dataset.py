import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from experiments.raman_config import (
    DATA_PATH,
    TARGET_COL,
    RUN_COL,
    SHOT_ORDER_COL,
    STAT_FEATURES,
    ALL_FEATURES,
    OMEGA_THR,
    THETA_MAX_DEG,
    GRAVITY,
    EPS,
    RANDOM_STATE,
    TEST_SIZE,
    WINDOW_SIZE,
    STRIDE,
)


class RamanDataset(Dataset):
    """Time-series dataset of sliding windows.

    X shape: (N, T, C)
        N = number of windows
        T = WINDOW_SIZE
        C = number of feature channels
    y shape: (N,) -- label of the LAST shot in each window
    """

    def __init__(self, X, y=None):
        self.X = np.asarray(X, dtype=np.float32)
        self.y = None if y is None else np.asarray(y, dtype=np.float32)

        if self.X.ndim != 3:
            raise ValueError(f"Expected 3D input (N, T, C); got {self.X.shape}")

    @property
    def channel_low(self):
        return self.X.reshape(-1, self.X.shape[-1]).min(axis=0)

    @property
    def channel_high(self):
        return self.X.reshape(-1, self.X.shape[-1]).max(axis=0)

    @property
    def shape(self):
        return self.X.shape  # (N, T, C)

    @property
    def n_channels(self):
        return self.X.shape[-1]

    @property
    def seq_len(self):
        return self.X.shape[1]

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        x = torch.tensor(self.X[idx], dtype=torch.float32)

        if self.y is None:
            return x

        y = torch.tensor(self.y[idx], dtype=torch.float32)
        return x, y


def add_physics_features(df):
    df = df.copy()

    vibration_threshold = df["vibration_rms_m_s2"].quantile(0.90)

    df["rho_omega"] = df["omega_abs_mrad_s"] / OMEGA_THR
    df["rho_vib"] = df["vibration_rms_m_s2"] / (vibration_threshold + EPS)
    df["rho_theta"] = df["theta_yz_abs_deg"] / THETA_MAX_DEG
    df["delta_g"] = np.abs(df["acc_yz_norm_m_s2"] - GRAVITY)
    df["rho_delta_omega"] = df["omega_x_std"] / (df["omega_abs_mrad_s"] + EPS)
    df["pg_risk_score"] = (
        df["rho_omega"]
        + df["rho_vib"]
        + df["rho_theta"]
        + df["delta_g"]
        + df["rho_delta_omega"]
    ) / 5.0

    return df


def _build_windows(df_run, feature_cols, window_size, stride):
    """Create sliding windows from a single Run's shots (already sorted)."""
    feats = df_run[feature_cols].values.astype(np.float32)   # (L, C)
    targets = df_run[TARGET_COL].values.astype(np.float32)   # (L,)
    L = feats.shape[0]

    if L < window_size:
        return None, None

    windows = []
    labels = []
    for start in range(0, L - window_size + 1, stride):
        end = start + window_size
        windows.append(feats[start:end])
        labels.append(targets[end - 1])  # label = last shot in window

    return np.stack(windows, axis=0), np.array(labels, dtype=np.float32)


def load_raman_data(feature_set="all", window_size=WINDOW_SIZE, stride=STRIDE):
    """Load Raman shots, group into per-Run sequences, and build sliding windows.

    Train/test split is performed at the Run level to avoid leakage between
    overlapping windows.
    """
    df = pd.read_csv(DATA_PATH)
    df = add_physics_features(df)

    if feature_set == "stat":
        feature_cols = STAT_FEATURES
    elif feature_set == "all":
        feature_cols = ALL_FEATURES
    else:
        raise ValueError("feature_set must be either 'stat' or 'all'")

    df = df.dropna(subset=feature_cols + [TARGET_COL, RUN_COL, SHOT_ORDER_COL])
    df = df.sort_values([RUN_COL, SHOT_ORDER_COL]).reset_index(drop=True)

    # ---- split at Run level ----
    run_ids = np.array(sorted(df[RUN_COL].unique()))
    train_runs, test_runs = train_test_split(
        run_ids, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )

    def collect(run_ids_subset):
        Xs, ys = [], []
        for run_id in run_ids_subset:
            df_run = df[df[RUN_COL] == run_id]
            xw, yw = _build_windows(df_run, feature_cols, window_size, stride)
            if xw is None:
                print(f"  [skip] Run {run_id}: length {len(df_run)} < window_size {window_size}")
                continue
            Xs.append(xw)
            ys.append(yw)
        return np.concatenate(Xs, axis=0), np.concatenate(ys, axis=0)

    X_train, y_train = collect(train_runs)
    X_test, y_test = collect(test_runs)

    # ---- per-channel standardization, fit on TRAIN ----
    n_channels = X_train.shape[-1]
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train.reshape(-1, n_channels)).reshape(X_train.shape).astype(np.float32)
    X_test = scaler.transform(X_test.reshape(-1, n_channels)).reshape(X_test.shape).astype(np.float32)

    train_ds = RamanDataset(X_train, y_train)
    test_ds = RamanDataset(X_test, y_test)

    print(f"Train runs: {sorted(train_runs.tolist())} -> {len(train_ds)} windows")
    print(f"Test  runs: {sorted(test_runs.tolist())} -> {len(test_ds)} windows")
    print(f"Window shape: ({train_ds.seq_len}, {train_ds.n_channels})")

    return train_ds, test_ds, scaler, feature_cols
