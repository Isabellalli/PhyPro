from torch import nn

from .gcn_lstm import _TemporalGraphAutoencoder
from .graph import GraphDecoder, GraphEncoder


class ResidualTCNBlock(nn.Module):
    """Simple residual TCN block that preserves sequence length."""
    def __init__(self, in_channels, out_channels, kernel_size, dilation, padding, dropout):
        super().__init__()
        self.conv1 = nn.Conv1d(in_channels, out_channels, kernel_size, padding=padding, dilation=dilation)
        self.conv2 = nn.Conv1d(out_channels, out_channels, kernel_size, padding=padding, dilation=dilation)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout)
        self.downsample = None
        if in_channels != out_channels:
            self.downsample = nn.Conv1d(in_channels, out_channels, kernel_size=1)

    def forward(self, x):
        out = self.conv1(x)
        out = self.relu(out)
        out = self.dropout(out)
        out = self.conv2(out)
        res = self.downsample(x) if self.downsample is not None else x
        return self.relu(out + res)


class LatentTemporalAggregator(nn.Module):
    """Temporal Convolutional Network (TCN) aggregator.

    - Accepts `z` with shape (T, latent_size) and returns the same API as the
      previous LSTM-based aggregator: tensor of shape (1, T, latent_size).
    - `hidden_size` is used as the TCN channel size; `num_layers` controls the
      number of residual TCN blocks (with exponentially increasing dilation).
    """
    def __init__(self, latent_size, hidden_size, num_layers, kernel_size=3, dropout=0.0):
        super().__init__()
        self.latent_size = latent_size
        blocks = []
        in_ch = latent_size
        for i in range(num_layers):
            dilation = 2 ** i

            padding = (kernel_size - 1) * dilation // 2
            blocks.append(ResidualTCNBlock(in_ch, hidden_size, kernel_size, dilation, padding, dropout))
            in_ch = hidden_size
        self.tcn = nn.Sequential(*blocks)
        self.head = nn.Linear(hidden_size, latent_size)

    def forward(self, z):

        x = z.unsqueeze(0).permute(0, 2, 1)
        x = self.tcn(x)
        x = x.permute(0, 2, 1)
        x = self.head(x)
        return x


class SpatioTemporalAutoencoder(_TemporalGraphAutoencoder):
    def __init__(self, params, spatial_depth=2, kernel_size=3):
        super(SpatioTemporalAutoencoder, self).__init__()
        self.enc = GraphEncoder(num_features=params.num_features, hidden_dim=params.gcn_hidden_dim, latent_dim=params.latent_dim, dropout_percentage=params.dropout, num_layers=spatial_depth)
        self.temp_agg = LatentTemporalAggregator(latent_size=params.latent_dim, hidden_size=params.lstm_hidden_dim, num_layers=params.lstm_num_layers, kernel_size=kernel_size)
        self.dec = GraphDecoder(num_features=params.num_features, hidden_dim=params.gcn_hidden_dim, latent_dim=params.latent_dim, num_nodes=params.num_nodes, num_gcn_layers=spatial_depth)

    def forward(self, temporal_graphs):
        if isinstance(temporal_graphs, list) and len(temporal_graphs) == 2 and isinstance(temporal_graphs[0], list):
            temporal_graphs = temporal_graphs[0]
        return super().forward(temporal_graphs)
