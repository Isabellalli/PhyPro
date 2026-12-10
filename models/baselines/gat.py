from __future__ import annotations

import torch
import torch_geometric as pyg
from torch import nn
from torch.nn import functional as F
from torch_geometric.nn import GATConv
from .graph import _GraphAutoencoder


class GraphEncoder(nn.Module):
    def __init__(self, num_features, hidden_dim, latent_dim, num_layers, dropout_percentage=0.1, heads: int = 1):
        super().__init__()
        self.num_layers = num_layers
        self.heads = heads

        self.conv_layers = nn.ModuleList([GATConv(num_features, hidden_dim, heads=self.heads, concat=False)])
        for _ in range(self.num_layers - 1):
            self.conv_layers.append(GATConv(hidden_dim, hidden_dim, heads=self.heads, concat=False))

        self.fc = nn.Linear(hidden_dim, latent_dim)

        self.dropout_percentage = dropout_percentage

    def forward(self, data):
        x, edge_index = data.x, data.edge_index

        for conv_layer in self.conv_layers:
            x = conv_layer(x, edge_index)
            x = F.relu(x)

        x = F.dropout(x, p=self.dropout_percentage, training=self.training)
        x = pyg.nn.global_mean_pool(x, data.batch)
        z = self.fc(x)
        return z


class GraphDecoder(nn.Module):
    def __init__(self, num_features, hidden_dim, latent_dim, num_nodes, replicate_latent=False, num_gcn_layers=5, heads: int = 1):
        super(GraphDecoder, self).__init__()

        num_nodes = int(num_nodes)

        self.fc = nn.Linear(latent_dim, num_nodes * latent_dim)
        self.gcn_layers = nn.ModuleList([GATConv(latent_dim, hidden_dim, heads=heads, concat=False)])
        for _ in range(num_gcn_layers - 1):
            self.gcn_layers.append(GATConv(hidden_dim, hidden_dim, heads=heads, concat=False))
        self.gcn_layers.append(GATConv(hidden_dim, num_features, heads=1, concat=False))

        self.hidden_dim = hidden_dim
        self.num_features = num_features
        self.latent_dim = latent_dim
        self.replicate_latent = replicate_latent
        self.num_nodes = num_nodes

    def forward(self, z, edge_index):

        if not isinstance(edge_index, torch.Tensor):
            edge_index = torch.tensor(edge_index, dtype=torch.long, device=z.device)
        else:
            edge_index = edge_index.to(z.device)

        if self.replicate_latent:
            x = z.unsqueeze(0).expand(self.num_nodes, -1)
        else:
            x = z.unsqueeze(0)
            x = self.fc(x)
            x = F.relu(x)
            x = x.view(self.num_nodes, self.latent_dim)

        for i, layer in enumerate(self.gcn_layers):
            x = layer(x, edge_index)
            if i < len(self.gcn_layers) - 1:
                x = F.relu(x)

        return x


class GraphAE(_GraphAutoencoder):
    def __init__(self, parameters, edges, heads=1):
        super().__init__()

        reconstructed_index = edges.detach().clone()
        if not isinstance(reconstructed_index, torch.Tensor):
            reconstructed_index = torch.tensor(reconstructed_index, dtype=torch.long)
        self.register_buffer('reconstructed_index', reconstructed_index)

        self.enc = GraphEncoder(num_features=parameters.num_features, hidden_dim=parameters.gcn_hidden_dim, latent_dim=parameters.latent_dim, dropout_percentage=parameters.dropout, num_layers=parameters.num_gcn, heads=heads)
        self.dec = GraphDecoder(num_features=parameters.num_features, hidden_dim=parameters.gcn_hidden_dim, latent_dim=parameters.latent_dim, num_nodes=parameters.num_nodes, num_gcn_layers=parameters.num_gcn, heads=heads)
