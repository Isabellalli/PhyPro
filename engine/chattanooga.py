"""Frozen road-direction experiments on Chattanooga."""

import pickle

import numpy as np
import torch

from datasets import chattanooga
from models import build_model
from models.phypro.physics import (ConfidenceCalibrator, PhysicsHybridHelper,
                                   compute_physics_residual_sq, refit_prototype_regressions,
                                   train_physics_predictor)
from .evaluator import corridor_event_metrics, corridor_window_metrics
from .trainer import fit, restore, training_loss


def _check_gradients(model, model_id, sample, device, weights):
    inputs, target = sample
    devices = [device.index if device.index is not None else torch.cuda.current_device()] if device.type == "cuda" else []
    baseline = model_id != "phypro"
    initial = {key: value.detach().clone() for key, value in model.state_dict().items()} if baseline else None
    with torch.random.fork_rng(devices=devices):
        model.eval()
        with torch.no_grad():
            prediction = model(inputs)
        if prediction.shape != target.shape or not torch.isfinite(prediction).all():
            raise ValueError("Invalid reconstruction in the pre-training check")
        model.train()
        loss = training_loss(model, model_id, "chattanooga", inputs, target, weights)
        if not torch.isfinite(loss):
            raise ValueError("Nonfinite loss in the pre-training check")
        loss.backward()
        gradients = [parameter.grad for parameter in model.parameters() if parameter.grad is not None]
        if not gradients or not all(torch.isfinite(value).all() for value in gradients):
            raise ValueError("Missing or nonfinite gradients in the pre-training check")
        model.zero_grad(set_to_none=True)
        model.eval()
    if initial is not None:
        restore(model, initial, resize_buffers=True)


class _Windows:
    def __init__(self, indices, pair):
        self.indices = indices
        self.pair = pair

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, position):
        return self.pair(self.indices[position])


def _neural(model_id, params, data, device, epochs, patience, output):
    phypro = model_id == "phypro"
    raw = torch.as_tensor(data["X"], device=device)
    encodings = torch.as_tensor(data["time_enc"], device=device)
    edges = torch.as_tensor(data["edge_index"], device=device)
    if model_id in {"stggat", "stg-rgcn"}:
        st_edges, relations = chattanooga.space_time_edges(edges, raw.shape[2])
    else:
        st_edges, relations = None, None
    model = build_model(model_id, "chattanooga", params, raw.shape[2], edges).to(device)
    train = np.flatnonzero(data["splits"] == "train")
    validation = np.flatnonzero(data["early_stopping_mask"])
    weights = [1.] * 30 if phypro else None

    def pair(index):
        return chattanooga.input_for(model_id, raw[index], encodings[index], edges, st_edges, relations)

    _check_gradients(model, model_id, pair(train[0]), device, weights)
    training_pairs = list(map(pair, train)) if phypro else _Windows(train, pair)
    validation_pairs = list(map(pair, validation)) if phypro else _Windows(validation, pair)
    training = fit(model, model_id, "chattanooga", training_pairs, validation_pairs,
                   device=device, epochs=epochs, patience=patience,
                   learning_rate=float(params.get("learning_rate", .001)) if phypro else .001,
                   weights=weights, accumulation_steps=4 if phypro else 1, output=output)
    del validation_pairs

    model.eval()
    helper = None
    if phypro:
        predictor = train_physics_predictor(chattanooga.physics_training_frame(data))
        if predictor is None:
            raise ValueError("Insufficient normal Chattanooga observations for the physics model")
        predictor.calibrator = ConfidenceCalibrator()
        helper = PhysicsHybridHelper(predictor, 1., 10, timesteps=10)
        refit_prototype_regressions(model, [(graphs, graphs[-1]) for graphs, _ in training_pairs], helper)
        del training_pairs

    reconstruction, physics, assignments = [], [], []
    with torch.no_grad():
        for i in range(len(raw)):
            inputs, target = pair(i)
            if phypro:
                prediction, _, _, assignment, _ = model.forward_with_prototypes(inputs)
                assignment = assignment.cpu().numpy()
                assignments.append(assignment)
                physics.append(compute_physics_residual_sq(inputs[-1], helper, assignment))
            else:
                prediction = model(inputs)
            reconstruction.append((prediction - target).square().mean(dim=1).cpu().numpy())
    errors = {"reconstruction": np.asarray(reconstruction, dtype=np.float64)}
    if phypro:
        errors["physics"] = np.asarray(physics, dtype=np.float64)
        np.save(output / "prototype_assignments.npy", np.asarray(assignments))
    torch.save(dict(state_dict=model.state_dict(), training=training, physics_helper=helper,
                    normalization_scales=data["normalization_scales"]), output / "model.pt")
    return errors, training


def run(model_id, params, region, data_root, device, epochs, patience, output, event_metadata=None):
    from models.baselines.classical import fit_and_score

    data, _ = chattanooga.load_direction(data_root, region)
    train = data["splits"] == "train"
    metadata = event_metadata or data_root / "event_source_metadata.csv"
    eligible = chattanooga.eligible_events(data_root, region, data, metadata) if metadata.is_file() else None
    if event_metadata is not None and eligible is None:
        raise FileNotFoundError(event_metadata)
    if eligible is None:
        print("Event metrics unavailable: Chattanooga event metadata was not provided.", flush=True)
    constant = None
    if model_id in {"pca", "tucker", "knn", "kmeans"}:
        current = data["X"][:, -1]
        fitted = fit_and_score(model_id, current[train], current)
        with (output / "estimator.pkl").open("wb") as stream:
            pickle.dump(fitted, stream)
        errors = {"score": fitted["test_errors"]}
        training = dict(normal_training_windows=int(train.sum()))
    elif model_id in {"all-normal", "all-anomaly"}:
        from models.baselines.constant import constant_scores

        constant = int(model_id == "all-anomaly")
        errors = {"score": constant_scores(model_id, (len(data["X"]), data["X"].shape[2]))}
        training = {}
    else:
        errors, training = _neural(model_id, params, data, device, epochs, patience, output)

    statistics = {}
    scores = dict(errors)
    primary = next(iter(scores))
    if model_id == "phypro":
        for key, values in errors.items():
            mean = values[train].mean(axis=0)
            std = values[train].std(axis=0) + 1e-8
            scores[key] = (values - mean) / (std + 1e-8)
            statistics[key] = dict(mean=mean, std_with_first_epsilon=std)
        primary = "hybrid"
        scores[primary] = scores["reconstruction"] + scores["physics"]
    components = {key: corridor_window_metrics(data, values, constant) for key, values in scores.items()}
    metrics = dict(components[primary])
    metrics.update(corridor_event_metrics(data, scores[primary], eligible))
    test = data["splits"] == "test"
    if constant is None:
        np.savez_compressed(output / "raw_errors.npz", **errors)
        np.savez_compressed(output / "scores.npz", **scores, labels=data["labels"], splits=data["splits"],
                            sample_ids=data["sample_ids"], end_ticks=data["end_ticks"])
    else:
        np.savez_compressed(output / "scores.npz", score=scores["score"][test, 0],
                            labels=data["labels"][test], splits=data["splits"][test],
                            end_ticks=data["end_ticks"][test])
    return dict(primary=primary, test_metrics=metrics, component_metrics=components,
                training=training, score_normalization=statistics, n_test_windows=int(test.sum()))
