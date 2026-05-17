import numpy as np
import torch
from torch.utils.data import Dataset


class SCARFDataset(Dataset):
    """Tabular dataset (kept for backwards compatibility)."""

    def __init__(self, data, target, columns=None):
        self.data = np.array(data)
        self.target = np.array(target)
        self.columns = columns

    @property
    def features_low(self):
        return self.data.min(axis=0)

    @property
    def features_high(self):
        return self.data.max(axis=0)

    @property
    def shape(self):
        return self.data.shape

    def __getitem__(self, index):
        return torch.tensor(self.data[index], dtype=torch.float32)

    def __len__(self):
        return len(self.data)


class TimeSeriesSCARFDataset(Dataset):
    """Time-series dataset for contrastive learning.

    Each sample is a window of shape (T, C):
        T = sequence length (number of timesteps)
        C = number of channels (features per timestep)
    """

    def __init__(self, X, y=None):
        # X expected shape: (N, T, C)
        self.X = np.asarray(X, dtype=np.float32)
        self.y = None if y is None else np.asarray(y, dtype=np.float32)

        if self.X.ndim != 3:
            raise ValueError(
                f"TimeSeriesSCARFDataset expects 3D input (N, T, C); got shape {self.X.shape}"
            )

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
        x = torch.tensor(self.X[idx], dtype=torch.float32)  # (T, C)

        if self.y is None:
            return x

        y = torch.tensor(self.y[idx], dtype=torch.float32)
        return x, y
