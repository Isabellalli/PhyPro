"""Baseline autoencoders and training objectives."""

import torch


def training_loss(model, model_id, x, target, dataset="chattanooga", weights=None):
    """Return the loss minimized by the selected baseline protocol."""
    if model_id == "omnianomaly":
        reconstruction, mu, logvar = model.model.vae(x)
        return model.model.vae.loss_function(reconstruction, x, mu, logvar) / x.size(0)
    if model_id == "mtadgat":
        reconstruction, prediction, _, _ = model.model(x)
        return model.model.loss_function(x, reconstruction, prediction)[0]
    if model_id == "sarad":
        reconstruction, _ = model.model(x)
        squared_error = (reconstruction - x) ** 2
        if dataset == "ft_aed":
            return torch.mean(squared_error, dim=(1, 2)).mean()
        return squared_error.mean()

    reconstruction = model(x)
    if dataset == "ft_aed":
        if model_id in {"mlp", "lstm", "tcn", "fits", "frets", "catch"} and reconstruction.ndim == 3:
            reconstruction = reconstruction[:, -1, :]
        feature_weights = torch.as_tensor(
            [1.0] * reconstruction.shape[-1] if weights is None else weights,
            dtype=torch.float32, device=reconstruction.device,
        )
        return ((reconstruction - target) ** 2 * feature_weights).mean()
    return (reconstruction - target).square().mean()
