"""Per-window optimization and clean-validation checkpoint selection."""

import random

import numpy as np
import torch


def restore(model, state, resize_buffers=False):
    if resize_buffers:
        device = next(model.parameters()).device
        for key, value in state.items():
            parent, _, name = key.rpartition(".")
            layer = model.get_submodule(parent)
            if name in layer._buffers:
                layer._buffers[name] = value.to(device).clone()
    model.load_state_dict(state)


def move(item, device):
    if isinstance(item, list):
        return [move(child, device) for child in item]
    if isinstance(item, tuple):
        return tuple(move(child, device) for child in item)
    if hasattr(item, "x") and hasattr(item, "clone"):
        return item.clone().to(device)
    return item.to(device) if hasattr(item, "to") else item


def unpack(item):
    if hasattr(item, "x"):
        return item, item.x
    inputs, target = item
    return inputs, getattr(target, "x", target)


def reconstruction_pair(model, item, device):
    inputs, target = unpack(item)
    prediction = model(move(inputs, device))
    target = move(target, device)
    if prediction.ndim == 3:
        prediction = prediction[:, -1, :]
    if target.ndim == 3:
        target = target[:, -1, :]
    if prediction.shape != target.shape:
        raise ValueError(f"Reconstruction shape mismatch: {prediction.shape} vs {target.shape}")
    return prediction, target


def reconstruction_errors(model, data, weights=None, device=None):
    """Return node errors on the three current-frame features."""
    device = device or next(model.parameters()).device
    states = [(module, module.training) for module in model.modules()]
    feature_weights = None if weights is None else weights[-3:]
    errors = []
    try:
        model.eval()
        with torch.no_grad():
            for item in data:
                prediction, target = reconstruction_pair(model, item, device)
                prediction, target = prediction[..., -3:], target[..., -3:]
                channel_weights = torch.as_tensor(
                    [1, 1, 1] if feature_weights is None else feature_weights,
                    device=device, dtype=prediction.dtype,
                )
                errors.append(((prediction - target).square() * channel_weights).mean(dim=-1).cpu().numpy())
    finally:
        for module, state in states:
            module.training = state
    result = np.asarray(errors)
    if not np.isfinite(result).all() or (result < 0).any():
        raise ValueError("Invalid reconstruction MSE")
    return result


def validation_mse(model, validation, weights, device, corridor_baseline):
    if corridor_baseline:
        model.eval()
        with torch.no_grad():
            values = [float((model(inputs) - target).square().mean()) for inputs, target in validation]
        return float(np.mean(values))

    states = [(module, module.training) for module in model.modules()]
    total = 0.
    try:
        model.eval()
        with torch.no_grad():
            for item in validation:
                prediction, target = reconstruction_pair(model, item, device)
                error = (prediction - target).square()
                if weights is not None:
                    error = error * torch.as_tensor(weights, device=device, dtype=error.dtype)
                total += float(error.mean().cpu())
    finally:
        for module, state in states:
            module.training = state
    return total / len(validation)


def training_loss(model, model_id, dataset, inputs, target, weights=None):
    from models.baselines import training_loss as baseline_loss

    if model_id == "phypro":
        reconstruction, latent, embedding, _, _ = model.forward_with_prototypes(inputs)
        channel_weights = torch.as_tensor(weights, dtype=torch.float32, device=target.device)
        loss = ((reconstruction - target) ** 2 * channel_weights).mean()
        return (loss + model.params.proto_loss_weight * model.prototype_compactness_loss(latent, embedding)
                + model.params.sep_loss_weight * model.prototype_separation_loss())
    return baseline_loss(model, model_id, inputs, target, dataset=dataset, weights=weights)


def fit(model, model_id, dataset, train, validation, *, device, epochs, patience,
        learning_rate, weights=None, accumulation_steps=1, output=None):
    if not len(train) or not len(validation):
        raise ValueError("Training and clean validation windows must be nonempty")
    corridor_baseline = dataset == "chattanooga" and model_id != "phypro"
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    best, state, best_epoch, stale, history = float("inf"), None, 0, 0, []
    for epoch in range(1, epochs + 1):
        model.train()
        shuffled = random.sample(range(len(train)), len(train))
        for start in range(0, len(shuffled), accumulation_steps):
            batch = shuffled[start:start + accumulation_steps]
            optimizer.zero_grad(set_to_none=True)
            for index in batch:
                inputs, target = unpack(train[index])
                loss = training_loss(model, model_id, dataset, inputs, target, weights)
                if corridor_baseline and not torch.isfinite(loss):
                    raise ValueError("Nonfinite training objective")
                if model_id == "phypro":
                    loss = loss / len(batch)
                loss.backward()
            optimizer.step()
        value = validation_mse(model, validation, weights, device, corridor_baseline)
        if not np.isfinite(value):
            raise ValueError("Nonfinite validation reconstruction MSE")
        history.append(value)
        if value < best:
            best, best_epoch, stale = value, epoch, 0
            state = {key: tensor.detach().cpu().clone() for key, tensor in model.state_dict().items()}
            if output is not None:
                torch.save(dict(state_dict=state, best_epoch=epoch, validation_mse=value),
                           output / "best_during_training.pt")
        else:
            stale += 1
        print(f"Epoch {epoch}  validation MSE {value:.8g}  best epoch {best_epoch}", flush=True)
        if patience and stale >= patience:
            break
    restore(model, state, resize_buffers=corridor_baseline)
    return dict(version="clean-validation-mse-v1", selection="clean_validation_reconstruction_mse",
                max_epochs=epochs, patience=patience, patience_validation_checks=patience,
                min_delta=0., validation_interval=1, epochs_completed=len(history),
                best_epoch=best_epoch, best_validation_mse=best,
                validation_checks=len(history), validation_mse=history, best_weights_restored=True,
                early_stopping_normal_windows=len(validation), normal_training_windows=len(train),
                accumulation_steps=accumulation_steps, learning_rate=learning_rate)
