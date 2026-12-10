from __future__ import annotations
import torch
from torch import nn


class LSTMAutoencoder(nn.Module):
    """LSTM-based autoencoder that encodes a sequence per-node and reconstructs the last timestep features."""
    def __init__(self, parameters, lstm_layers: int = 1, bidirectional: bool = False):
        super(LSTMAutoencoder, self).__init__()
        self.input_size = parameters.num_features
        self.hidden_dim = parameters.hidden_dim
        self.latent_dim = parameters.latent_dim
        self.lstm_layers = lstm_layers
        self.bidirectional = bidirectional

        self.encoder_lstm = nn.LSTM(
            input_size=self.input_size,
            hidden_size=self.hidden_dim,
            num_layers=self.lstm_layers,
            batch_first=True,
            bidirectional=self.bidirectional,
        )

        enc_output_dim = self.hidden_dim * (2 if self.bidirectional else 1)

        self.to_latent = nn.Linear(enc_output_dim, self.latent_dim)
        self.from_latent = nn.Linear(self.latent_dim, enc_output_dim)

        self.decoder_out = nn.Linear(enc_output_dim, self.input_size)

    def forward(self, x):

        x = x.float()

        outputs, (h_n, c_n) = self.encoder_lstm(x)

        if self.bidirectional:

            h = torch.cat((h_n[-2], h_n[-1]), dim=1)
        else:
            h = h_n[-1]

        latent = self.to_latent(h)

        dec_hidden = self.from_latent(latent)
        out = self.decoder_out(dec_hidden)
        return out
