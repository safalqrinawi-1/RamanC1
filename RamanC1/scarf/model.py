import torch
import torch.nn as nn
from torch import Tensor
from torch.distributions.uniform import Uniform


# ---------------------------------------------------------------------------
# Original tabular SCARF (kept for backwards compatibility)
# ---------------------------------------------------------------------------


class MLP(torch.nn.Sequential):
    def __init__(self, input_dim: int, hidden_dim: int, num_hidden: int, dropout: float = 0.0) -> None:
        layers = []
        in_dim = input_dim
        for _ in range(num_hidden - 1):
            layers.append(nn.Linear(in_dim, hidden_dim))
            layers.append(nn.BatchNorm1d(hidden_dim))
            layers.append(nn.ReLU(inplace=True))
            layers.append(nn.Dropout(dropout))
            in_dim = hidden_dim

        layers.append(nn.Linear(in_dim, hidden_dim))

        super().__init__(*layers)


class SCARF(nn.Module):
    def __init__(
        self,
        input_dim: int,
        features_low,
        features_high,
        dim_hidden_encoder: int,
        num_hidden_encoder: int,
        dim_hidden_head: int,
        num_hidden_head: int,
        corruption_rate: float = 0.6,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()

        self.encoder = MLP(input_dim, dim_hidden_encoder, num_hidden_encoder, dropout)
        self.pretraining_head = MLP(dim_hidden_encoder, dim_hidden_head, num_hidden_head, dropout)

        self.marginals = Uniform(torch.Tensor(features_low), torch.Tensor(features_high))
        self.corruption_rate = corruption_rate

    def forward(self, x: Tensor) -> Tensor:
        batch_size, _ = x.size()

        corruption_mask = torch.rand_like(x, device=x.device) < self.corruption_rate
        x_random = self.marginals.sample(torch.Size((batch_size,))).to(x.device)
        x_corrupted = torch.where(corruption_mask, x_random, x)

        embeddings = self.pretraining_head(self.encoder(x))
        embeddings_corrupted = self.pretraining_head(self.encoder(x_corrupted))

        return embeddings, embeddings_corrupted

    @torch.inference_mode()
    def get_embeddings(self, x: Tensor) -> Tensor:
        return self.encoder(x)


# ---------------------------------------------------------------------------
# Time-series SCARF
# ---------------------------------------------------------------------------


class TSAugment(nn.Module):
    """Stochastic time-series augmentations: jitter, scaling, time-masking.

    Input/output shape: (B, T, C)
    """

    def __init__(
        self,
        jitter_sigma: float = 0.05,
        scale_min: float = 0.9,
        scale_max: float = 1.1,
        mask_ratio: float = 0.15,
        p_jitter: float = 0.8,
        p_scale: float = 0.5,
        p_mask: float = 0.5,
    ) -> None:
        super().__init__()
        self.jitter_sigma = jitter_sigma
        self.scale_min = scale_min
        self.scale_max = scale_max
        self.mask_ratio = mask_ratio
        self.p_jitter = p_jitter
        self.p_scale = p_scale
        self.p_mask = p_mask

    def _jitter(self, x: Tensor) -> Tensor:
        return x + torch.randn_like(x) * self.jitter_sigma

    def _scale(self, x: Tensor) -> Tensor:
        # one scale factor per (sample, channel) — broadcast over time
        B, _, C = x.shape
        factors = torch.empty(B, 1, C, device=x.device).uniform_(self.scale_min, self.scale_max)
        return x * factors

    def _time_mask(self, x: Tensor) -> Tensor:
        B, T, _ = x.shape
        mask_len = max(1, int(T * self.mask_ratio))
        out = x.clone()
        # one random span per sample (different positions across the batch)
        starts = torch.randint(0, max(1, T - mask_len + 1), (B,), device=x.device)
        for i in range(B):
            s = starts[i].item()
            out[i, s : s + mask_len, :] = 0.0
        return out

    def forward(self, x: Tensor) -> Tensor:
        if torch.rand(1).item() < self.p_jitter:
            x = self._jitter(x)
        if torch.rand(1).item() < self.p_scale:
            x = self._scale(x)
        if torch.rand(1).item() < self.p_mask:
            x = self._time_mask(x)
        return x


class TimeSeriesEncoder(nn.Module):
    """1D-CNN encoder for time series.

    Input shape:  (B, T, C)   -- batch, time, channels
    Output shape: (B, emb_dim)
    """

    def __init__(
        self,
        n_channels: int,
        emb_dim: int = 64,
        conv_channels: int = 64,
        kernel_size: int = 5,
        num_blocks: int = 3,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()

        padding = kernel_size // 2
        blocks = []
        in_ch = n_channels
        for i in range(num_blocks):
            out_ch = conv_channels if i < num_blocks - 1 else emb_dim
            blocks.append(nn.Conv1d(in_ch, out_ch, kernel_size=kernel_size, padding=padding))
            blocks.append(nn.BatchNorm1d(out_ch))
            blocks.append(nn.ReLU(inplace=True))
            blocks.append(nn.Dropout(dropout))
            in_ch = out_ch

        self.conv = nn.Sequential(*blocks)
        self.pool = nn.AdaptiveAvgPool1d(1)  # global average pool over time

    def forward(self, x: Tensor) -> Tensor:
        # x: (B, T, C) -> (B, C, T) for Conv1d
        x = x.transpose(1, 2)
        x = self.conv(x)              # (B, emb_dim, T)
        x = self.pool(x).squeeze(-1)  # (B, emb_dim)
        return x


class TimeSeriesSCARF(nn.Module):
    """Contrastive SCARF variant for time-series data.

    Replaces feature corruption with stochastic time-series augmentations
    (jitter, scaling, time-masking) and replaces the MLP encoder with a
    1D-CNN. The NT-Xent loss and overall training procedure are unchanged.
    """

    def __init__(
        self,
        n_channels: int,
        seq_len: int,
        emb_dim: int = 64,
        conv_channels: int = 64,
        kernel_size: int = 5,
        num_conv_blocks: int = 3,
        dim_hidden_head: int = 64,
        num_hidden_head: int = 2,
        dropout: float = 0.1,
        # augmentation params
        jitter_sigma: float = 0.05,
        scale_min: float = 0.9,
        scale_max: float = 1.1,
        mask_ratio: float = 0.15,
        p_jitter: float = 0.8,
        p_scale: float = 0.5,
        p_mask: float = 0.5,
    ) -> None:
        super().__init__()

        self.n_channels = n_channels
        self.seq_len = seq_len
        self.emb_dim = emb_dim

        self.encoder = TimeSeriesEncoder(
            n_channels=n_channels,
            emb_dim=emb_dim,
            conv_channels=conv_channels,
            kernel_size=kernel_size,
            num_blocks=num_conv_blocks,
            dropout=dropout,
        )

        self.pretraining_head = MLP(
            input_dim=emb_dim,
            hidden_dim=dim_hidden_head,
            num_hidden=num_hidden_head,
            dropout=dropout,
        )

        self.augment = TSAugment(
            jitter_sigma=jitter_sigma,
            scale_min=scale_min,
            scale_max=scale_max,
            mask_ratio=mask_ratio,
            p_jitter=p_jitter,
            p_scale=p_scale,
            p_mask=p_mask,
        )

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor]:
        # x: (B, T, C). Produce two independently augmented views.
        view1 = self.augment(x)
        view2 = self.augment(x)

        z1 = self.pretraining_head(self.encoder(view1))
        z2 = self.pretraining_head(self.encoder(view2))

        return z1, z2

    @torch.inference_mode()
    def get_embeddings(self, x: Tensor) -> Tensor:
        return self.encoder(x)
