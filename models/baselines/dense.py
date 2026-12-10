from torch import nn


class MLPAutoencoder(nn.Module):
    def __init__(self, parameters):
        super(MLPAutoencoder, self).__init__()

        self.encoder = nn.Sequential(
            nn.Linear(parameters.num_features, parameters.hidden_dim),
            nn.ReLU(),
            nn.Linear(parameters.hidden_dim, parameters.latent_dim)
        )

        self.decoder = nn.Sequential(
            nn.Linear(parameters.latent_dim, parameters.hidden_dim),
            nn.ReLU(),
            nn.Linear(parameters.hidden_dim, parameters.num_features)
        )

    def forward(self, x):

        encoded = self.encoder(x)

        decoded = self.decoder(encoded)

        return decoded


class TransformerAutoencoder(nn.Module):
    def __init__(self, parameters):
        super(TransformerAutoencoder, self).__init__()
        self.input_dim = parameters.num_features
        self.sequence_length = parameters.sequence_length

        self.encoder = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                d_model=parameters.num_features,
                nhead=parameters.num_heads,
                dim_feedforward=parameters.hidden_dim,
                batch_first=True
            ),
            num_layers=parameters.num_layers
        )

        self.projection = nn.Linear(self.input_dim, parameters.latent_dim)

        self.decoder = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                d_model=parameters.latent_dim,
                nhead=parameters.num_heads,
                dim_feedforward=parameters.hidden_dim,
                batch_first=True
            ),
            num_layers=parameters.num_layers
        )

        self.fc_out = nn.Linear(parameters.latent_dim, parameters.num_features)

    def forward(self, x):

        encoded = self.encoder(x)

        projected = self.projection(encoded)

        decoded = self.decoder(projected)

        output = self.fc_out(decoded)[:,-1,:]

        return output
