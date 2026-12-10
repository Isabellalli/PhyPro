from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from .components import GATDecoder, GATEncoder, GraphDecoder, GraphEncoder, LatentTemporalAggregator


@dataclass
class STAEParameters:
    num_features: int
    latent_dim: int
    gcn_hidden_dim: int
    lstm_hidden_dim: int
    lstm_num_layers: int
    dropout: float
    num_prototypes: int = 5
    proto_loss_weight: float = 1.0
    sep_loss_weight: float = 1.0
    proto_temperature: float = 1.0


class SpatioTemporalAutoencoder(nn.Module):
    def __init__(self, params: STAEParameters, num_nodes: int, kernel_size: int = 3):
        super(SpatioTemporalAutoencoder, self).__init__()
        if type(kernel_size) is not int or kernel_size < 1 or kernel_size % 2 == 0:
            raise ValueError('PhyPro TCN kernel size must be a positive odd integer')
        self.params = params
        self.enc = GraphEncoder(num_features=params.num_features, hidden_dim=params.gcn_hidden_dim, latent_dim=params.latent_dim, dropout_percentage=params.dropout, num_layers=2)
        self.temp_agg = LatentTemporalAggregator(latent_size=params.latent_dim, hidden_size=params.lstm_hidden_dim, num_layers=params.lstm_num_layers, kernel_size=kernel_size)
        self.dec = GraphDecoder(num_features=params.num_features, hidden_dim=params.gcn_hidden_dim, latent_dim=params.latent_dim, num_nodes=num_nodes, num_gcn_layers=2)
        self.enc1 = GATEncoder(num_features=params.num_features, hidden_dim=params.gcn_hidden_dim, latent_dim=params.latent_dim, dropout_percentage=params.dropout, num_layers=2)
        self.dec1 = GATDecoder(num_features=params.num_features, hidden_dim=params.gcn_hidden_dim, latent_dim=params.latent_dim, num_nodes=num_nodes, num_layers=2)

        self.use_prototypes = getattr(params, 'num_prototypes', 0) and params.num_prototypes > 0
        if self.use_prototypes:
            self.num_prototypes = params.num_prototypes
            self.prototype_temperature = getattr(params, 'proto_temperature', 1.0)
            proto = torch.randn(self.num_prototypes, params.latent_dim) * 0.1
            self.prototypes = nn.Parameter(proto)
            self.time_mlp = nn.Sequential(
                nn.Linear(2, params.latent_dim),
                nn.ReLU(),
                nn.Linear(params.latent_dim, params.latent_dim * 2),
            )

    def forward(self, temporal_graphs):
        xhat, _, _, _, _ = self.forward_with_prototypes(temporal_graphs)
        return xhat

    def forward_with_prototypes(self, temporal_graphs):
        edge_index = temporal_graphs[-1].edge_index

        last_z = self.enc(temporal_graphs[-1])
        latent_mat = last_z.view(-1, last_z.size(-1))
        out = self.temp_agg(latent_mat)
        if out.dim() == 1:
            aggregated = out
        else:
            aggregated = out[-1]

        time_enc = getattr(temporal_graphs[-1], 'time_enc', None)
        if self.use_prototypes:
            assign, p_emb, dists = self._assign_and_embed(aggregated, time_enc)
            dec_input = p_emb
        else:
            assign = torch.zeros(1, device=aggregated.device)
            p_emb = torch.zeros_like(aggregated)
            dists = torch.zeros(1, device=aggregated.device)
            dec_input = aggregated

        graph_hat = self.dec(dec_input, edge_index)
        return graph_hat, aggregated, p_emb, assign, dists

    def _assign_and_embed(self, z, time_enc=None):
        P = self.prototypes

        if time_enc is not None:
            cond = self.time_mlp(time_enc)
            scale, shift = torch.split(cond, self.params.latent_dim)
            scale = torch.tanh(scale)
            shift = 0.1 * shift
            P = P * (1 + scale) + shift

        dists = torch.cdist(z.unsqueeze(0), P, p=2).squeeze(0)
        logits = - (dists ** 2) / max(self.prototype_temperature, 1e-6)

        assign = F.softmax(logits, dim=-1)
        p_emb = torch.matmul(assign, P)
        return assign, p_emb, dists

    def prototype_compactness_loss(self, z, p_emb):
        return F.mse_loss(z, p_emb)

    def prototype_separation_loss(self):
        P = self.prototypes
        Pn = F.normalize(P, dim=1)
        sim = torch.matmul(Pn, Pn.t())
        I = torch.eye(P.shape[0], device=P.device)
        off = sim - I
        return (off ** 2).mean()
