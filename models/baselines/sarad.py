from __future__ import annotations
import math
import einops
import torch
from torch import nn


class Patching(nn.Module):
    def __init__(self, num_patches: int):
        super().__init__()
        self.num_patches = num_patches
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return einops.rearrange(x, 'b (p s) i -> b p i s', p=self.num_patches)


class Unpatching(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return einops.rearrange(x, 'b p i s -> b (p s) i')


class SpatialEncoding(nn.Module):
    def __init__(self, input_size: int, model_size: int):
        super().__init__()
        self.se = nn.Parameter(torch.randn(1, 1, input_size, model_size))
    def forward(self):
        return self.se


class Embedding(nn.Module):
    def __init__(self, input_size:int, patch_size: int, model_size: int, dropout: float):
        super().__init__()
        self.encoding = nn.Linear(patch_size, model_size)
        self.spatial_encoding = SpatialEncoding(input_size, model_size)
        self.dropout = nn.Dropout(dropout)
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.encoding(x) + self.spatial_encoding()
        return self.dropout(x)


class Attention(nn.Module):
    def __init__(self, input_size: int, model_size: int, n_heads: int, dropout: float, bias: bool, is_diagnoal_masked: bool):
        super().__init__()
        self.model_size = model_size
        self.n_heads = n_heads
        self.head_size = model_size // n_heads
        self.Q = nn.Linear(self.model_size, self.model_size, bias)
        self.K = nn.Linear(self.model_size, self.model_size, bias)
        self.V = nn.Linear(self.model_size, self.model_size, bias)
        self.linear = nn.Linear(self.model_size, self.model_size)
        self.dropout = nn.Dropout(dropout)
        self.is_diagnoal_masked = is_diagnoal_masked
        diag_mask = 1.0 - torch.eye(input_size, input_size).unsqueeze(0).unsqueeze(0)
        self.register_buffer('diag_mask', diag_mask)
    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, s: torch.Tensor = None):
        batch_size, input_size, _ = q.size()
        v = self.V(v).view(batch_size, input_size, self.n_heads, self.head_size)
        if s is None:
            q = self.Q(q).view(batch_size, input_size, self.n_heads, self.head_size)
            k = self.K(k).view(batch_size, input_size, self.n_heads, self.head_size)
            scores1 = torch.einsum("bqhe,bkhe->bhqk", [q, k]) / math.sqrt(self.head_size)
            s = torch.softmax(scores1, dim=-1)
            if self.is_diagnoal_masked:
                s = s * self.diag_mask
                s = s / (s.sum(dim=-1, keepdim=True)+1e-6)
        else:
            if self.is_diagnoal_masked:
                s = s * self.diag_mask
            s = s - s.min(dim=1, keepdim=True)[0]
            s = s / (s.sum(dim=-1, keepdim=True)+1e-6)
        s_d = self.dropout(s)
        attention = torch.einsum('bhql,blhd->bqhd', [s_d, v])
        attention = attention.reshape(batch_size, input_size, self.model_size)
        attention = self.linear(attention)
        return attention, s


class SpatialEncoder(nn.Module):
    def __init__(self, input_size: int, model_size: int, feedforward_size: int, num_heads: int, dropout: float, bias: bool, is_diagnoal_masked: bool):
        super().__init__()
        self.attention = Attention(input_size, model_size, num_heads, dropout, bias, is_diagnoal_masked)
        self.norm1 = nn.LayerNorm(model_size)
        self.norm2 = nn.LayerNorm(model_size)
        self.dropout = nn.Dropout(dropout)
        self.feed_forward = nn.Sequential(nn.Linear(model_size, feedforward_size, bias), nn.GELU(), nn.Dropout(dropout), nn.Linear(feedforward_size, model_size, bias), nn.Dropout(dropout))
    def forward(self, x: torch.Tensor, s: torch.Tensor = None):
        if x.dim() == 4:
            batch_size, num_patches, input_size, model_size = x.size()
            z = x.view(batch_size*num_patches, input_size, model_size)
        else:
            z = x
        attention, s = self.attention(z, z, z, s)
        z = self.norm1(z + self.dropout(attention))
        z = self.norm2(z + self.feed_forward(z))
        if x.dim() == 4:
            z = z.view(batch_size, num_patches, input_size, model_size)
            s = s.view(batch_size, num_patches, self.attention.n_heads, input_size, input_size)
        return z, s


class Decoder(nn.Module):
    def __init__(self, patch_size: int, model_size: int):
        super().__init__()
        self.ln = nn.LayerNorm(model_size)
        self.linear = nn.Linear(model_size, patch_size)
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.ln(x)
        x = self.linear(x)
        return x


class SAR73(nn.Module):
    def __init__(self, input_size: int, window_size: int, model_size: int = 128, num_layers: int = 2, num_heads: int = 4, num_patches: int = 2, dropout: float = 0.1, is_diagnoal_masked: bool = True):
        super(SAR73, self).__init__()
        feedforward_size = 4 * model_size
        patch_size = window_size // num_patches
        self.patching = Patching(num_patches)
        self.embedding = Embedding(input_size, patch_size, model_size, dropout)
        self.encoders = nn.ModuleList([SpatialEncoder(input_size, model_size, feedforward_size, num_heads, dropout, bias=True, is_diagnoal_masked=is_diagnoal_masked) for _ in range(num_layers)])
        self.decoder = Decoder(patch_size, model_size)
        self.unpatching = Unpatching()
    def forward(self, x: torch.Tensor):
        x = self.patching(x)
        z = self.embedding(x)
        s_all = []
        for encoder in self.encoders:
            z, s_layer = encoder(z)
            s_all.append(s_layer)
        s_all = torch.stack(s_all, dim=1)
        x_hat = self.decoder(z)
        x_hat = self.unpatching(x_hat)
        return x_hat, s_all


class LSTMAutoencoder(nn.Module):
    """Wrapper that exposes the original LSTMAutoencoder API but uses SAR73 internally."""
    def __init__(self, parameters, lstm_layers: int = 1, bidirectional: bool = False, seq_len: int = None, pred_len: int = 0, model_size: int = None, num_layers: int = 2, num_heads: int = 4, num_patches: int = 2, dropout: float = 0.1):
        super().__init__()
        self.input_size = getattr(parameters, 'num_features', None)
        if self.input_size is None:
            raise ValueError('parameters.num_features is required')
        self.seq_len = int(seq_len) if seq_len is not None else 1
        model_size = int(getattr(parameters, 'hidden_dim', 32)) if model_size is None else int(model_size)

        self.model = SAR73(input_size=self.input_size, window_size=self.seq_len, model_size=model_size, num_layers=num_layers, num_heads=num_heads, num_patches=num_patches, dropout=dropout)
    def forward(self, x):
        x = x.float()
        x_hat, _ = self.model(x)

        out = x_hat[:, -1, :]
        return out
