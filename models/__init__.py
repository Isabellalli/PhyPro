"""Model constructors for the FT-AED and Chattanooga protocols."""

from types import SimpleNamespace

from .baselines import catch, fits, frets, gat, gat_lstm, gcn_lstm, gcn_tcn, lstm, mtadgat, omnianomaly, sarad, tcn
from .baselines.dense import MLPAutoencoder, TransformerAutoencoder
from .baselines.graph import GATAE, GraphAE, RelationalSTAE
from .phypro.network import STAEParameters, SpatioTemporalAutoencoder


def build_model(model_id, dataset, params, num_nodes, edges=None):
    """Construct a model with the effective parameters for the selected dataset."""
    if dataset not in {"ft_aed", "chattanooga"}:
        raise ValueError(f"Unknown dataset: {dataset}")

    ft_aed = dataset == "ft_aed"
    hidden = int(params.get("hidden_dim", 32))
    depth = int(params.get("depth", 1))
    kernel_size = int(params.get("kernel_size", 3))
    dropout = float(params.get("dropout", 0.1))
    timesteps = 10
    num_nodes = int(num_nodes)

    if model_id == "phypro":
        if int(params.get("history_k", 10)) != 10 or int(params.get("timesteps", 10)) != 10:
            raise ValueError("PhyPro requires a 10-frame window and a 10-frame history")
        network_params = STAEParameters(
            num_features=30,
            latent_dim=32 if ft_aed else int(params.get("latent_dim", 32)),
            gcn_hidden_dim=hidden if ft_aed else int(params.get("gcn_hidden_dim", hidden)),
            lstm_hidden_dim=hidden if ft_aed else int(params.get("lstm_hidden_dim", hidden)),
            lstm_num_layers=depth if ft_aed else int(params.get("depth", params.get("lstm_num_layers", 1))),
            dropout=dropout,
            num_prototypes=5 if ft_aed else int(params.get("num_prototypes", 5)),
            proto_temperature=1.0 if ft_aed else float(params.get("proto_temperature", 1.0)),
            proto_loss_weight=1.0 if ft_aed else float(params.get("proto_loss_weight", 1.0)),
            sep_loss_weight=1.0 if ft_aed else float(params.get("sep_loss_weight", 1.0)),
        )
        return SpatioTemporalAutoencoder(network_params, num_nodes, kernel_size=kernel_size)

    heads = int(params.get("gat_heads", params.get("num_heads", 1))) if ft_aed else params.get("num_heads", 1)
    baseline_params = SimpleNamespace(
        num_features=3,
        num_nodes=num_nodes,
        latent_dim=2,
        sequence_length=timesteps,
        hidden_dim=hidden,
        gcn_hidden_dim=hidden if ft_aed else params.get("gcn_hidden_dim", 32),
        lstm_hidden_dim=hidden if ft_aed else params.get("lstm_hidden_dim", 32),
        lstm_num_layers=depth if ft_aed else params.get("lstm_num_layers", 1),
        num_gcn=depth if ft_aed else params.get("num_gcn", 1),
        num_layers=depth if ft_aed else params.get("num_layers", 1),
        num_heads=heads,
        dropout=dropout,
    )

    if model_id == "mlp":
        return MLPAutoencoder(baseline_params)
    if model_id == "transformer":
        if not ft_aed:
            baseline_params.num_layers = int(params.get("depth", 2))
            baseline_params.num_heads = 1
        return TransformerAutoencoder(baseline_params)
    if model_id == "lstm":
        return lstm.LSTMAutoencoder(baseline_params, lstm_layers=depth)
    if model_id == "tcn":
        levels = int(params.get("depth", 1 if ft_aed else 3))
        tcn_dropout = dropout if ft_aed else 0.1
        return tcn.TCNAutoencoder(baseline_params, num_levels=levels, kernel_size=kernel_size, dropout=tcn_dropout)

    vector_models = {
        "fits": fits.LSTMAutoencoder,
        "frets": frets.LSTMAutoencoder,
        "omnianomaly": omnianomaly.LSTMAutoencoder,
        "mtadgat": mtadgat.LSTMAutoencoder,
        "sarad": sarad.LSTMAutoencoder,
        "catch": catch.LSTMAutoencoder,
    }
    if model_id in vector_models:
        options = {}
        if model_id == "fits" and (ft_aed or "fits_cutoff" in params):
            options["cut_freq"] = int(params["fits_cutoff"])
        if ft_aed and model_id == "sarad":
            options.update(model_size=hidden, num_layers=depth, num_heads=heads)
        if ft_aed and model_id in {"sarad", "catch", "mtadgat"}:
            options["dropout"] = dropout
        return vector_models[model_id](baseline_params, seq_len=timesteps, **options)

    baseline_params.latent_dim = 32
    spatial_depth = depth if ft_aed else 2
    if model_id == "gcn-lstm":
        return gcn_lstm.SpatioTemporalAutoencoder(baseline_params, spatial_depth=spatial_depth)
    if model_id == "gat-lstm":
        return gat_lstm.SpatioTemporalAutoencoder(baseline_params, spatial_depth=spatial_depth)
    if model_id == "gcn-tcn":
        return gcn_tcn.SpatioTemporalAutoencoder(
            baseline_params, spatial_depth=spatial_depth, kernel_size=kernel_size if ft_aed else 3
        )

    graph_models = {"gcn": GraphAE, "stggat": GATAE, "stg-rgcn": RelationalSTAE, "gat": gat.GraphAE}
    if model_id not in graph_models:
        raise ValueError(f"Unknown neural model: {model_id}")
    if edges is None:
        raise ValueError(f"Reconstruction edges are required for {model_id}")
    options = {"heads": heads} if ft_aed and model_id == "gat" else {}
    return graph_models[model_id](baseline_params, edges, **options)
