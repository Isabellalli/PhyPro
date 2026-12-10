from .gcn_lstm import LatentTemporalAggregator, _TemporalGraphAutoencoder
from .graph import GATDecoder, GATEncoder


class SpatioTemporalAutoencoder(_TemporalGraphAutoencoder):
    def __init__(self, params, spatial_depth=2):
        super(SpatioTemporalAutoencoder, self).__init__()

        self.enc = GATEncoder(
            num_features=params.num_features,
            hidden_dim=params.gcn_hidden_dim,
            latent_dim=params.latent_dim,
            num_layers=spatial_depth,
            num_heads=getattr(params, 'num_heads', 1),
            dropout_percentage=params.dropout,
        )
        self.temp_agg = LatentTemporalAggregator(latent_size=params.latent_dim, hidden_size=params.lstm_hidden_dim, num_layers=params.lstm_num_layers)
        self.dec = GATDecoder(
            num_features=params.num_features,
            hidden_dim=params.gcn_hidden_dim,
            latent_dim=params.latent_dim,
            num_nodes=params.num_nodes,
            num_layers=spatial_depth,
            num_heads=getattr(params, 'num_heads', 1),
        )
