from __future__ import annotations
from torch import nn


class TemporalConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, dilation=1, dropout=0.0):
        super(TemporalConvBlock, self).__init__()

        padding = (kernel_size - 1) * dilation // 2
        self.conv = nn.Conv1d(in_channels, out_channels, kernel_size, padding=padding, dilation=dilation)
        self.norm = nn.BatchNorm1d(out_channels)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout)
        self.downsample = nn.Conv1d(in_channels, out_channels, 1) if in_channels != out_channels else None

    def forward(self, x):
        y = self.conv(x)
        y = self.norm(y)
        y = self.relu(y)
        y = self.dropout(y)
        if self.downsample is not None:
            x = self.downsample(x)
        return self.relu(y + x)


class TCNAutoencoder(nn.Module):
    """TCN-based autoencoder that encodes a sequence per-node and reconstructs the last timestep features."""
    def __init__(self, parameters, num_levels: int = 3, kernel_size: int = 3, dropout: float = 0.1):
        super(TCNAutoencoder, self).__init__()
        self.input_size = parameters.num_features
        self.hidden_dim = parameters.hidden_dim
        self.latent_dim = parameters.latent_dim

        layers = []
        for i in range(num_levels):
            dilation = 2 ** i
            in_ch = self.input_size if i == 0 else self.hidden_dim
            layers.append(TemporalConvBlock(in_ch, self.hidden_dim, kernel_size=kernel_size, dilation=dilation, dropout=dropout))
        self.tcn = nn.Sequential(*layers)

        self.to_latent = nn.Linear(self.hidden_dim, self.latent_dim)
        self.from_latent = nn.Linear(self.latent_dim, self.hidden_dim)
        self.decoder_out = nn.Linear(self.hidden_dim, self.input_size)

    def forward(self, x):

        x = x.float()

        x = x.transpose(1, 2)
        y = self.tcn(x)

        y_last = y[:, :, -1]
        latent = self.to_latent(y_last)
        dec_hidden = self.from_latent(latent)
        out = self.decoder_out(dec_hidden)
        return out
