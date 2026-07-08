from __future__ import annotations

import torch
import torch.nn as nn


class EmbeddingMLP(nn.Module):
    def __init__(self, emb_dim: int, hidden_dim: int, targets_dim: list[int]):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(emb_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
        )
        self.projections = nn.ModuleList(
            [nn.Linear(hidden_dim, dim) for dim in targets_dim]
        )

    def forward(self, e_lag: torch.Tensor) -> list[torch.Tensor]:
        if e_lag.dim() == 3:
            e_lag = e_lag.flatten(1)
        latent = self.mlp(e_lag)
        return [projection(latent) for projection in self.projections]


class Conv1dBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv1d(in_channels, out_channels, 3, padding=1),
            nn.BatchNorm1d(out_channels),
            nn.GELU(),
            nn.Conv1d(out_channels, out_channels, 3, padding=1),
            nn.BatchNorm1d(out_channels),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class TemporalParcelPredictorUNet(nn.Module):
    def __init__(self, num_past_lags: int, emb_dim: int, base_channels: int = 64):
        super().__init__()

        c1 = base_channels
        c2 = 2 * base_channels
        c3 = 4 * base_channels

        self.enc_top = Conv1dBlock(num_past_lags, c1)
        self.enc_block2 = Conv1dBlock(c1, c2)
        self.enc_block1 = Conv1dBlock(c2, c3)
        self.pool = nn.MaxPool1d(2)

        self.mlp_conditioning = EmbeddingMLP(
            emb_dim,
            hidden_dim=8 * base_channels,
            targets_dim=[c3, c3, c2, c1],
        )

        self.up_to_dec2 = nn.ConvTranspose1d(c3, c2, 2, stride=2)
        self.dec_block2 = Conv1dBlock(2 * c2, c2)
        self.up_to_top = nn.ConvTranspose1d(c2, c1, 2, stride=2)
        self.dec_top = Conv1dBlock(2 * c1, c1)
        self.final_layer = nn.Conv1d(c1, 1, 1)

    def forward(self, brain_history: torch.Tensor, text_lags: torch.Tensor) -> torch.Tensor:
        c_z, c_dec1, c_dec2, c_top = self.mlp_conditioning(text_lags)

        s_top = self.enc_top(brain_history)
        x = self.pool(s_top)

        s_block2 = self.enc_block2(x)
        x = self.pool(s_block2)

        z = self.enc_block1(x)
        z = z + c_z.unsqueeze(-1)

        dec1_input = z + c_dec1.unsqueeze(-1)

        x = self.up_to_dec2(dec1_input)
        x = torch.cat([x, s_block2], dim=1)
        x = self.dec_block2(x)
        x = x + c_dec2.unsqueeze(-1)

        x = self.up_to_top(x)
        x = torch.cat([x, s_top], dim=1)
        x = self.dec_top(x)
        x = x + c_top.unsqueeze(-1)

        return self.final_layer(x).squeeze(1)


class BottleneckFMRIEncoder(nn.Module):
    def __init__(
        self,
        num_past_lags: int = 4,
        n_rois: int = 400,
        text_emb_dim: int = 3840,
        latent_dim: int = 64,
        dropout: float = 0.6,
    ):
        super().__init__()

        self.text_bottleneck = nn.Sequential(
            nn.Linear(text_emb_dim, latent_dim),
            nn.LayerNorm(latent_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.brain_history_encoder = nn.Sequential(
            nn.Linear(num_past_lags * n_rois, latent_dim * 2),
            nn.LayerNorm(latent_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.predictor = nn.Sequential(
            nn.Linear(latent_dim * 3, latent_dim * 2),
            nn.LayerNorm(latent_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(latent_dim * 2, n_rois),
        )

    def forward(self, brain_history: torch.Tensor, text_lags: torch.Tensor) -> torch.Tensor:
        brain_history_flat = brain_history.flatten(1)
        if text_lags.dim() == 3:
            text_lags = text_lags.flatten(1)

        text_feat = self.text_bottleneck(text_lags)
        brain_feat = self.brain_history_encoder(brain_history_flat)
        fused = torch.cat([text_feat, brain_feat], dim=1)
        return self.predictor(fused)


BottleneckfMRIEncoder = BottleneckFMRIEncoder
