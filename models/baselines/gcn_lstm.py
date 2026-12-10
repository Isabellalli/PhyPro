import torch
from torch import nn

from .graph import GraphDecoder, GraphEncoder


class LatentTemporalAggregator(nn.Module):
    def __init__(self, latent_size, hidden_size, num_layers):
        super(LatentTemporalAggregator, self).__init__()
        self.lstm = nn.LSTM(input_size=latent_size, hidden_size=hidden_size, num_layers=num_layers, batch_first=True)
        self.head = nn.Linear(hidden_size, latent_size)

    def forward(self, z):

        z = z.unsqueeze(0)
        z, (_, _) = self.lstm(z)
        return self.head(z)


class _TemporalGraphAutoencoder(nn.Module):
    def forward(self, temporal_graphs):
        edge_index = temporal_graphs[-1].edge_index

        latent_vectors = [self.enc(graph) for graph in temporal_graphs]

        latent_mat = torch.cat(latent_vectors)

        aggregated = self.temp_agg(latent_mat).squeeze()[-1,:]

        graph_hat = self.dec(aggregated, edge_index)
        return graph_hat


class SpatioTemporalAutoencoder(_TemporalGraphAutoencoder):
    def __init__(self, params, spatial_depth=2):
        super(SpatioTemporalAutoencoder, self).__init__()
        self.enc = GraphEncoder(num_features=params.num_features, hidden_dim=params.gcn_hidden_dim, latent_dim=params.latent_dim, dropout_percentage=params.dropout, num_layers=spatial_depth)
        self.temp_agg = LatentTemporalAggregator(latent_size=params.latent_dim, hidden_size=params.lstm_hidden_dim, num_layers=params.lstm_num_layers)
        self.dec = GraphDecoder(num_features=params.num_features, hidden_dim=params.gcn_hidden_dim, latent_dim=params.latent_dim, num_nodes=params.num_nodes, num_gcn_layers=spatial_depth)
