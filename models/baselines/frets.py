from __future__ import annotations
from types import SimpleNamespace
import torch
from torch import nn
from torch.nn import functional as F


class FreTSModel(nn.Module):
    """Frequency-domain MLP model from PAD FreTS implementation (trimmed for inference)."""

    def __init__(self, configs):
        super(FreTSModel, self).__init__()
        self.embed_size = int(getattr(configs, 'embed_size', 32))
        self.hidden_size = int(getattr(configs, 'hidden_size', 32))
        self.pre_length = configs.pred_len
        self.feature_size = configs.enc_in
        self.seq_length = configs.seq_len
        self.channel_independence = getattr(configs, 'channel_independence', '1')
        self.sparsity_threshold = 0.01
        self.scale = 0.02

        self.embeddings = nn.Parameter(torch.randn(1, self.embed_size))
        self.r1 = nn.Parameter(self.scale * torch.randn(self.embed_size, self.embed_size))
        self.i1 = nn.Parameter(self.scale * torch.randn(self.embed_size, self.embed_size))
        self.rb1 = nn.Parameter(self.scale * torch.randn(self.embed_size))
        self.ib1 = nn.Parameter(self.scale * torch.randn(self.embed_size))
        self.r2 = nn.Parameter(self.scale * torch.randn(self.embed_size, self.embed_size))
        self.i2 = nn.Parameter(self.scale * torch.randn(self.embed_size, self.embed_size))
        self.rb2 = nn.Parameter(self.scale * torch.randn(self.embed_size))
        self.ib2 = nn.Parameter(self.scale * torch.randn(self.embed_size))

        self.fc = nn.Sequential(
            nn.Linear(self.seq_length * self.embed_size, self.hidden_size),
            nn.LeakyReLU(),
            nn.Linear(self.hidden_size, self.pre_length)
        )

    def tokenEmb(self, x):

        x = x.permute(0, 2, 1).unsqueeze(3)
        return x * self.embeddings

    def MLP_temporal(self, x, batch_size, num_channels, seq_len):
        x = torch.fft.rfft(x, dim=2, norm='ortho')
        y = self.FreMLP(batch_size, num_channels, seq_len, x, self.r2, self.i2, self.rb2, self.ib2)
        return torch.fft.irfft(y, n=self.seq_length, dim=2, norm='ortho')

    def MLP_channel(self, x, batch_size, num_channels, seq_len):
        x = x.permute(0, 2, 1, 3)
        x = torch.fft.rfft(x, dim=2, norm='ortho')
        y = self.FreMLP(batch_size, seq_len, num_channels, x, self.r1, self.i1, self.rb1, self.ib1)
        x = torch.fft.irfft(y, n=self.feature_size, dim=2, norm='ortho')
        return x.permute(0, 2, 1, 3)

    def FreMLP(self, batch_size, nd, dimension, x, r, i, rb, ib):
        real = F.relu(
            torch.einsum('bijd,dd->bijd', x.real, r) -
            torch.einsum('bijd,dd->bijd', x.imag, i) +
            rb
        )
        imag = F.relu(
            torch.einsum('bijd,dd->bijd', x.imag, r) +
            torch.einsum('bijd,dd->bijd', x.real, i) +
            ib
        )
        y = torch.stack([real, imag], dim=-1)
        y = F.softshrink(y, lambd=self.sparsity_threshold)
        return torch.view_as_complex(y)

    def forward(self, x):

        batch_size, seq_len, num_channels = x.shape
        x = self.tokenEmb(x)
        residual = x
        if self.channel_independence == '1':
            x = self.MLP_channel(x, batch_size, num_channels, seq_len)
        x = self.MLP_temporal(x, batch_size, num_channels, seq_len)
        x = x + residual
        x = self.fc(x.reshape(batch_size, num_channels, -1)).permute(0, 2, 1)
        return x


class LSTMAutoencoder(nn.Module):
    """Compatibility wrapper: keeps original autoencoder API but delegates to FreTSModel."""

    def __init__(self, parameters, lstm_layers: int = 1, bidirectional: bool = False, seq_len: int = None, pred_len: int = 1, channel_independence: str = '1'):
        super(LSTMAutoencoder, self).__init__()
        self.input_size = getattr(parameters, 'num_features', None)
        if self.input_size is None:
            raise ValueError('parameters.num_features is required')

        self.seq_len = int(seq_len) if seq_len is not None else 1
        self.pred_len = max(1, int(pred_len))

        cfg = SimpleNamespace(
            seq_len=self.seq_len,
            pred_len=self.pred_len,
            enc_in=self.input_size,
            embed_size=int(getattr(parameters, 'hidden_dim', 32)),
            hidden_size=int(getattr(parameters, 'hidden_dim', 32)),
            channel_independence=channel_independence
        )
        self.model = FreTSModel(cfg)

    def forward(self, x):
        x = x.float()
        preds = self.model(x)
        out = preds[:, -1, :] if preds.dim() == 3 else preds
        return out
