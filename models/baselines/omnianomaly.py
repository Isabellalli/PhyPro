from __future__ import annotations
import torch
from torch import nn
from torch.nn import functional as F


class VAE(nn.Module):
    def __init__(self, input_dim, hidden_dim, latent_dim, window_length):
        super(VAE, self).__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.latent_dim = latent_dim
        self.window_length = window_length

        self.encoder_lstm = nn.LSTM(input_dim, hidden_dim, batch_first=True)
        self.encoder_mean = nn.Linear(hidden_dim, latent_dim)
        self.encoder_logvar = nn.Linear(hidden_dim, latent_dim)

        self.decoder_lstm = nn.LSTM(latent_dim, hidden_dim, batch_first=True)
        self.decoder_output = nn.Linear(hidden_dim, input_dim)

    def encode(self, x):
        _, (h, _) = self.encoder_lstm(x)
        h = h.squeeze(0)
        mean = self.encoder_mean(h)
        logvar = self.encoder_logvar(h)
        return mean, logvar

    def reparameterize(self, mean, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mean + eps * std

    def decode(self, z):
        z = z.unsqueeze(1).repeat(1, self.window_length, 1)
        output, _ = self.decoder_lstm(z)
        output = self.decoder_output(output)
        return output

    def forward(self, x, training=None):
        mean, logvar = self.encode(x)
        training = self.training if training is None else training
        if training:
            z = self.reparameterize(mean, logvar)
        else:
            z = mean
        recon = self.decode(z)
        return recon, mean, logvar

    def loss_function(self, recon_x, x, mu, logvar):
        BCE = F.mse_loss(recon_x, x, reduction='sum')
        KLD = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
        return BCE + KLD


class OmniAnomaly(nn.Module):
    def __init__(self, input_dim, hidden_dim=128, latent_dim=10, window_length=100):
        super(OmniAnomaly, self).__init__()
        self.vae = VAE(input_dim, hidden_dim, latent_dim, window_length)

    def forward(self, x):
        recon, mu, logvar = self.vae(x)
        return recon, mu, logvar

    def get_anomaly_score(self, x):
        with torch.no_grad():
            recon, _, _ = self.vae(x)
            score = torch.mean((recon - x) ** 2, dim=(1, 2))
        return score


class LSTMAutoencoder(nn.Module):
    """Wrapper that exposes the previous API but uses OmniAnomaly internally."""
    def __init__(self, parameters, lstm_layers: int = 1, bidirectional: bool = False, seq_len: int = None, hidden_dim: int = None, latent_dim: int = None):
        super().__init__()
        self.input_size = getattr(parameters, 'num_features', None)
        if self.input_size is None:
            raise ValueError('parameters.num_features is required')
        self.seq_len = int(seq_len) if seq_len is not None else 1
        hidden_dim = int(getattr(parameters, 'hidden_dim', 32)) if hidden_dim is None else int(hidden_dim)
        latent_dim = int(getattr(parameters, 'latent_dim', 2)) if latent_dim is None else int(latent_dim)
        self.model = OmniAnomaly(input_dim=self.input_size, hidden_dim=hidden_dim, latent_dim=latent_dim, window_length=self.seq_len)

    def forward(self, x):
        x = x.float()
        recon, mu, logvar = self.model(x)

        return recon[:, -1, :]
