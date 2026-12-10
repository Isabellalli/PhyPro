from __future__ import annotations

import torch
import torch_geometric as pyg
from torch import nn
from torch.nn import functional as F
from torch_geometric.nn import GATConv, GCNConv

from torch_geometric.nn import RGCNConv


class _GraphEncoder(nn.Module):
    def forward(self, data):
        x, edge_index, edge_attr = data.x, data.edge_index, data.edge_attr

        for conv_layer in self.conv_layers:
            x = conv_layer(x, edge_index, edge_attr)
            x = F.relu(x)

        x = F.dropout(x, p=self.dropout_percentage, training=self.training)

        batch = data.batch if hasattr(data, 'batch') and data.batch is not None else torch.zeros(x.size(0), dtype=torch.long, device=x.device)
        x = pyg.nn.global_mean_pool(x, batch)
        z = self.fc(x)
        return z


class GraphEncoder(_GraphEncoder):
    def __init__(self, num_features, hidden_dim, latent_dim, num_layers, dropout_percentage=0.1):
        super().__init__()
        self.num_layers = num_layers

        self.conv_layers = nn.ModuleList([GCNConv(num_features, hidden_dim)])
        for _ in range(self.num_layers - 1):
            self.conv_layers.append(GCNConv(hidden_dim, hidden_dim))

        self.fc = nn.Linear(hidden_dim, latent_dim)

        self.dropout_percentage = dropout_percentage


class GraphDecoder(nn.Module):
    def __init__(self, num_features, hidden_dim, latent_dim, num_nodes, replicate_latent=False, num_gcn_layers=5):
        super(GraphDecoder, self).__init__()

        num_nodes = int(num_nodes)

        self.fc = nn.Linear(latent_dim, num_nodes * latent_dim)
        self.gcn_layers = nn.ModuleList([GCNConv(latent_dim, hidden_dim)])
        for _ in range(num_gcn_layers - 1):
            self.gcn_layers.append(GCNConv(hidden_dim, hidden_dim))
        self.gcn_layers.append(GCNConv(hidden_dim, num_features))

        self.hidden_dim = hidden_dim
        self.num_features = num_features
        self.latent_dim = latent_dim
        self.replicate_latent = replicate_latent
        self.num_nodes = num_nodes

    def forward(self, z, edge_index):
        if self.replicate_latent:
            x = z.unsqueeze(0).expand(self.num_nodes, -1)
        else:
            x = z.unsqueeze(0)
            x = self.fc(x)
            x = F.relu(x)
            x = x.view(self.num_nodes, self.latent_dim)

        if isinstance(edge_index, torch.Tensor):
            edge_index = edge_index.to(x.device)

        for i, layer in enumerate(self.gcn_layers):
            x = layer(x, edge_index)
            if i < len(self.gcn_layers) - 1:
                x = F.relu(x)

        return x


class GATEncoder(nn.Module):
    def __init__(self, num_features, hidden_dim, latent_dim, num_layers, dropout_percentage=0.1, num_heads=1):
        super().__init__()
        self.num_layers = num_layers

        self.conv_layers = nn.ModuleList([GATConv(num_features, hidden_dim, heads=num_heads)])
        for _ in range(self.num_layers - 1):

            self.conv_layers.append(GATConv(hidden_dim * num_heads, hidden_dim, heads=num_heads))

        self.fc = nn.Linear(hidden_dim * num_heads, latent_dim)

        self.dropout_percentage = dropout_percentage

    def forward(self, data):
        x, edge_index = data.x, data.edge_index

        for conv_layer in self.conv_layers:
            x = conv_layer(x, edge_index)
            x = F.relu(x)

        x = F.dropout(x, p=self.dropout_percentage, training=self.training)

        batch = data.batch if hasattr(data, 'batch') and data.batch is not None else torch.zeros(x.size(0), dtype=torch.long, device=x.device)
        x = pyg.nn.global_mean_pool(x, batch)
        z = self.fc(x)
        return z


class GATDecoder(nn.Module):
    def __init__(self, num_features, hidden_dim, latent_dim, num_nodes, replicate_latent=False, num_layers=3, num_heads=1):
        super().__init__()

        num_nodes = int(num_nodes)

        self.fc = nn.Linear(latent_dim, num_nodes * latent_dim)
        self.gat_layers = nn.ModuleList([GATConv(latent_dim, hidden_dim, heads=num_heads, concat=False)])
        for _ in range(num_layers - 1):
            self.gat_layers.append(GATConv(hidden_dim, hidden_dim, heads=num_heads, concat=False))
        self.gat_layers.append(GATConv(hidden_dim, num_features, heads=num_heads, concat=False))

        self.hidden_dim = hidden_dim
        self.num_features = num_features
        self.latent_dim = latent_dim
        self.replicate_latent = replicate_latent
        self.num_nodes = num_nodes

    def forward(self, z, edge_index):
        if self.replicate_latent:
            x = z.unsqueeze(0).expand(self.num_nodes, -1)
        else:
            x = z.unsqueeze(0)
            x = self.fc(x)
            x = F.relu(x)
            x = x.view(self.num_nodes, self.latent_dim)

        if isinstance(edge_index, torch.Tensor):
            edge_index = edge_index.to(x.device)

        for i, layer in enumerate(self.gat_layers):
            x = layer(x, edge_index)
            if i < len(self.gat_layers) - 1:
                x = F.relu(x)

        return x


class RelationalGraphEncoder(_GraphEncoder):
    def __init__(self, num_features, hidden_dim, latent_dim, num_layers, dropout_percentage=0.1):
        super().__init__()
        self.num_layers = num_layers

        self.conv_layers = nn.ModuleList([RGCNConv(num_features, hidden_dim, num_relations=6)])
        for _ in range(self.num_layers - 1):
            self.conv_layers.append(RGCNConv(hidden_dim, hidden_dim, num_relations=6))

        self.fc = nn.Linear(hidden_dim, latent_dim)

        self.dropout_percentage = dropout_percentage


class _GraphAutoencoder(nn.Module):
    def forward(self, x):

        z = self.enc(x)
        xhat = self.dec(z, self.reconstructed_index)
        return xhat


class GraphAE(_GraphAutoencoder):
    def __init__(self, parameters, edges):
        super().__init__()

        self.register_buffer('reconstructed_index', edges.detach().clone())
        self.enc = GraphEncoder(num_features=parameters.num_features, hidden_dim=parameters.gcn_hidden_dim, latent_dim=parameters.latent_dim, dropout_percentage=parameters.dropout, num_layers=parameters.num_gcn)
        self.dec = GraphDecoder(num_features=parameters.num_features, hidden_dim=parameters.gcn_hidden_dim, latent_dim=parameters.latent_dim, num_nodes=parameters.num_nodes, num_gcn_layers=parameters.num_gcn)


class GATAE(_GraphAutoencoder):
    def __init__(self, parameters, edges):
        super().__init__()

        self.register_buffer('reconstructed_index', edges.detach().clone())
        self.enc = GATEncoder(num_features=parameters.num_features, hidden_dim=parameters.gcn_hidden_dim, latent_dim=parameters.latent_dim, dropout_percentage=parameters.dropout, num_layers=parameters.num_layers, num_heads=parameters.num_heads)
        self.dec = GATDecoder(num_features=parameters.num_features, hidden_dim=parameters.gcn_hidden_dim, latent_dim=parameters.latent_dim, num_nodes=parameters.num_nodes, num_layers=parameters.num_layers, num_heads=parameters.num_heads)


class RelationalSTAE(_GraphAutoencoder):
    def __init__(self, parameters, edges):
        super().__init__()

        self.register_buffer('reconstructed_index', edges.detach().clone())
        self.enc = RelationalGraphEncoder(num_features=parameters.num_features, hidden_dim=parameters.gcn_hidden_dim, latent_dim=parameters.latent_dim, dropout_percentage=parameters.dropout, num_layers=parameters.num_gcn)
        self.dec = GraphDecoder(num_features=parameters.num_features, hidden_dim=parameters.gcn_hidden_dim, latent_dim=parameters.latent_dim, num_nodes=parameters.num_nodes, num_gcn_layers=parameters.num_gcn)
