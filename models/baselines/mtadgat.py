from __future__ import annotations
import torch
from torch import nn
from torch.nn import functional as F


class MtadGat(nn.Module):
    def __init__(self, input_dim, window_size, conv1d_act_fn=nn.ReLU, d0=7, d1=300, d2=300, d3=300, gamma=0.8, dropout_prob=0.1):
        super().__init__()
        self.input_dim = input_dim
        self.window_size = window_size
        self.gamma = gamma
        self.conv1d = nn.Conv1d(in_channels=input_dim, out_channels=d0, kernel_size=7, padding=3)
        self.conv_act = conv1d_act_fn()
        self.gru = nn.GRU(input_size=d0, hidden_size=d1, batch_first=True)

        self.enc_fc1 = nn.Linear(d1, d2)
        self.enc_fc2_mu = nn.Linear(d2, d3)
        self.enc_fc2_logvar = nn.Linear(d2, d3)

        self.dec_fc1 = nn.Linear(d3, d2)
        self.dec_gru = nn.GRU(input_size=d2, hidden_size=d1, batch_first=True)
        self.dec_fc2 = nn.Linear(d1, d0)

        self.recon_fc = nn.Linear(d0, input_dim)
        self.pred_fc = nn.Linear(d1, input_dim)
        self.dropout = nn.Dropout(dropout_prob)

    def forward(self, x):

        x_conv = self.conv1d(x.transpose(1,2)).transpose(1,2)
        x_conv = self.conv_act(x_conv)
        _, h = self.gru(x_conv)
        h = h.squeeze(0)

        h_enc = F.relu(self.enc_fc1(h))
        mu = self.enc_fc2_mu(h_enc)
        logvar = self.enc_fc2_logvar(h_enc)
        std = torch.exp(0.5 * logvar)

        z = mu + torch.randn_like(std) * std if self.training else mu

        h_dec = F.relu(self.dec_fc1(z))
        h_dec = h_dec.unsqueeze(1).repeat(1, self.window_size, 1)
        out_dec, _ = self.dec_gru(h_dec)
        out_dec = self.dec_fc2(out_dec)

        recon = self.recon_fc(out_dec.mean(dim=1))

        pred = self.pred_fc(h)
        return recon, pred, mu, logvar

    def loss_function(self, x, recon, pred, target_pred=None):
        recon_loss = F.mse_loss(recon, x.mean(dim=1), reduction='mean')
        pred_loss = F.mse_loss(pred, target_pred, reduction='mean') if target_pred is not None else 0
        total_loss = recon_loss + pred_loss
        return total_loss, recon_loss, pred_loss


class LSTMAutoencoder(nn.Module):
    """Compatibility wrapper that delegates to MtadGat (keeps previous API)."""
    def __init__(self, parameters, lstm_layers: int = 1, bidirectional: bool = False, seq_len: int = None, pred_len: int = 1, channel_independence: str = '1', dropout: float = 0.1):
        super().__init__()
        self.input_size = getattr(parameters, 'num_features', None)
        if self.input_size is None:
            raise ValueError('parameters.num_features is required')
        self.seq_len = int(seq_len) if seq_len is not None else 1
        hidden = int(getattr(parameters, 'hidden_dim', 32))
        self.model = MtadGat(input_dim=self.input_size, window_size=self.seq_len,
            d1=hidden, d2=hidden, d3=int(getattr(parameters, 'latent_dim', 2)), dropout_prob=dropout)

    def forward(self, x):
        x = x.float()
        recon, pred, mu, logvar = self.model(x)
        return recon
