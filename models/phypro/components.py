from __future__ import annotations

import torch
import torch_geometric as pyg
from torch import nn
from torch.nn import functional as F
from torch_geometric.nn import GATConv, GCNConv


class GATEncoder(nn.Module):
    def __init__(self, num_features, hidden_dim, latent_dim, num_layers, dropout_percentage=0.1, num_heads=1):
        super().__init__()
        self.num_layers = num_layers
        self.num_heads = num_heads

        self.conv_layers = nn.ModuleList([GATConv(num_features, hidden_dim, heads=num_heads)])
        for _ in range(self.num_layers - 1):

            self.conv_layers.append(GATConv(hidden_dim * num_heads, hidden_dim, heads=num_heads))

        self.fc = nn.Linear(hidden_dim * num_heads, latent_dim)

        self.dropout_percentage = dropout_percentage

    def forward(self, data):
        device = next(self.parameters()).device
        x = data.x.to(device)
        edge_index = data.edge_index.to(device)
        edge_attr = getattr(data, "edge_attr", None)
        if edge_attr is not None:
            edge_attr = edge_attr.to(device)
        batch = getattr(data, "batch", torch.zeros(x.size(0), dtype=torch.long, device=device))
        for conv_layer in self.conv_layers:
            x = conv_layer(x, edge_index, edge_attr=edge_attr)
            x = F.relu(x)
        x = F.dropout(x, p=self.dropout_percentage, training=self.training)
        x = pyg.nn.global_mean_pool(x, batch)
        z = self.fc(x)
        return z


class GATDecoder(nn.Module):
    def __init__(self, num_features, hidden_dim, latent_dim, num_nodes, replicate_latent=False, num_layers=3, num_heads=1):
        super().__init__()

        num_nodes = int(num_nodes)

        self.fc = nn.Linear(latent_dim, num_nodes * latent_dim)
        self.gat_layers = nn.ModuleList([GATConv(latent_dim, hidden_dim, heads=num_heads)])
        for _ in range(num_layers - 1):

            self.gat_layers.append(GATConv(hidden_dim * num_heads, hidden_dim, heads=num_heads))

        self.gat_layers.append(GATConv(hidden_dim * num_heads, num_features, heads=1))

        self.hidden_dim = hidden_dim
        self.num_features = num_features
        self.latent_dim = latent_dim
        self.replicate_latent = replicate_latent
        self.num_nodes = num_nodes

    def forward(self, z, edge_index):
        device = next(self.parameters()).device
        z = z.to(device)
        edge_index = edge_index.to(device)

        if self.replicate_latent:
            x = z.unsqueeze(0).expand(self.num_nodes, -1)
        else:
            x = z.unsqueeze(0)
            x = self.fc(x)
            x = F.relu(x)
            x = x.view(self.num_nodes, self.latent_dim)

        for i, layer in enumerate(self.gat_layers):
            x = layer(x, edge_index)
            if i < len(self.gat_layers) - 1:
                x = F.relu(x)

        return x


class GraphEncoder(nn.Module):
    def __init__(self, num_features, hidden_dim, latent_dim, num_layers, dropout_percentage=0.1):
        super().__init__()
        self.num_layers = num_layers

        self.conv_layers = nn.ModuleList([GCNConv(num_features, hidden_dim)])
        for _ in range(self.num_layers - 1):
            self.conv_layers.append(GCNConv(hidden_dim, hidden_dim))

        self.fc = nn.Linear(hidden_dim, latent_dim)

        self.dropout_percentage = dropout_percentage

    def forward(self, data):
        x, edge_index = data.x, data.edge_index

        for conv_layer in self.conv_layers:
            x = conv_layer(x, edge_index)
            x = F.relu(x)

        x = F.dropout(x, p=self.dropout_percentage, training=self.training)
        batch = getattr(data, "batch", torch.zeros(x.size(0), dtype=torch.long, device=x.device))
        x = pyg.nn.global_mean_pool(x, batch)
        z = self.fc(x)
        return z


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

        for i, layer in enumerate(self.gcn_layers):
            x = layer(x, edge_index)
            if i < len(self.gcn_layers) - 1:
                x = F.relu(x)

        return x


class TemporalBlock(nn.Module):
    def __init__(self, channels: int, kernel_size: int, dilation: int, dropout: float):
        super().__init__()
        self.kernel_size = kernel_size
        self.dilation = dilation
        padding = 0

        self.conv1 = nn.Conv1d(channels, channels, kernel_size, stride=1, padding=padding, dilation=dilation)
        self.relu1 = nn.ReLU()
        self.dropout1 = nn.Dropout(dropout)

        self.conv2 = nn.Conv1d(channels, channels, kernel_size, stride=1, padding=padding, dilation=dilation)
        self.relu2 = nn.ReLU()
        self.dropout2 = nn.Dropout(dropout)

    def forward(self, x):

        pad = (self.kernel_size - 1) * self.dilation
        out = F.pad(x, (pad, 0))
        out = self.conv1(out)
        out = self.relu1(out)
        out = self.dropout1(out)

        out = F.pad(out, (pad, 0))
        out = self.conv2(out)
        out = self.relu2(out)
        out = self.dropout2(out)

        return out + x


class LatentTemporalAggregator(nn.Module):
    """
    Temporal aggregator using a simple TCN stack (causal dilated Conv1d blocks).
    Keeps the same constructor signature as the previous LSTM aggregator
    to avoid touching call sites.
    """
    def __init__(self, latent_size: int, hidden_size: int, num_layers: int, kernel_size: int = 3):
        super().__init__()

        levels = max(1, int(num_layers))
        dropout = 0.1
        blocks = []
        for i in range(levels):
            dilation = 2 ** i
            blocks.append(TemporalBlock(latent_size, kernel_size, dilation, dropout))
        self.tcn = nn.Sequential(*blocks)

    def forward(self, z):

        if z.dim() == 1:

            z = z.unsqueeze(0)

        x = z.transpose(0, 1).unsqueeze(0)
        y = self.tcn(x)

        y = y.squeeze(0).transpose(0, 1)
        return y


class WeightedMSELoss(nn.Module):
    def __init__(self, weights):
        super(WeightedMSELoss, self).__init__()
        self.weights = torch.tensor(weights, dtype=torch.float32)

    def forward(self, input, target):

        errors = (input - target) ** 2

        self.weights = self.weights.to(errors.device)

        weighted_errors = errors * self.weights.to(errors.device)

        loss = torch.mean(weighted_errors)
        return loss
