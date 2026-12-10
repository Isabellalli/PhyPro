"""Train and evaluate models on the FT-AED date splits."""

from dataclasses import fields
from pathlib import Path

import numpy as np
import torch

from datasets import ft_aed
from engine.evaluator import ft_aed_report
from engine.trainer import fit, reconstruction_errors, unpack


CLASSICAL_SCORES = {"kmeans": "KMeans", "knn": "KNN", "pca": "PCA", "tucker": "Tensor"}
CONSTANTS = {"all-normal": 0, "all-anomaly": 1}
SINGLE_INITIALIZATION = {"gat-lstm", "gcn-lstm", "gcn-tcn"}


def _weighted_error(prediction, target, weights):
    error = ((prediction - target) ** 2).detach().cpu().numpy()
    error *= np.asarray(weights)
    return error.mean(axis=1)


@torch.no_grad()
def _baseline_scores(model, sequence, weights):
    model.eval()
    errors = []
    for item in sequence:
        inputs, target = unpack(item)
        prediction = model(inputs)
        if prediction.ndim == 3:
            prediction = prediction[:, -1, :]
        errors.append(_weighted_error(prediction.squeeze(), target, weights))
    return np.asarray(errors)


@torch.no_grad()
def _physics_components(model, sequence, weights, helper):
    from models.phypro.physics import compute_physics_residual_sq

    reconstruction, physics = [], []
    for graphs, target in sequence:
        if model.use_prototypes:
            prediction, _, _, assignment, _ = model.forward_with_prototypes(graphs)
        else:
            prediction, assignment = model(graphs), None
        reconstruction.append(_weighted_error(prediction, target.x, weights))
        physics.append(compute_physics_residual_sq(target, helper, assign=assignment))
    return np.asarray(reconstruction), np.asarray(physics)


def _physics_scaling(train_components):
    return [(values.mean(axis=0), values.std(axis=0) + 1e-8) for values in train_components]


def _physics_scores(components, scaling, weight):
    reconstruction, physics = [
        (values - mean) / (std + 1e-8)
        for values, (mean, std) in zip(components, scaling)
    ]
    return reconstruction + weight * physics


def _merge_bundles(bundles):
    arrays = {
        field.name: np.concatenate([getattr(bundle, field.name) for bundle in bundles])
        for field in fields(ft_aed.LabelBundle)
        if field.name != "cadence"
    }
    return ft_aed.LabelBundle(cadence=float(np.median([bundle.cadence for bundle in bundles])), **arrays)


def _classical(model_id, frames):
    from models.baselines.classical import fit_and_score

    train = ft_aed.collect_time_blocks(frames[0], include_labels=True)
    clean = train["samples"][np.all(train["labels"] == 0, axis=1)]
    if not len(clean):
        raise ValueError("No clean training frames")
    validation, test = [ft_aed.collect_time_blocks(frame) for frame in frames[1:]]
    observed = np.concatenate([validation["samples"], test["samples"]])
    errors = fit_and_score(model_id, clean, observed, seed=42)["test_errors"]
    validation_scores, scores = np.split(errors, [len(validation["samples"])])
    validation_bundle = ft_aed.labels_for(frames[1], validation["kept_indices"], single_frame=True)
    bundle = ft_aed.labels_for(frames[2], test["kept_indices"], single_frame=True)
    clean_mse = None
    if model_id in {"pca", "tucker"}:
        if not bundle.clean.any():
            raise ValueError("No clean test frames")
        clean_mse = float(np.mean(scores[bundle.clean]))
    return validation_scores, validation_bundle, scores, bundle, clean_mse


def _neural(model_id, params, split, frames, device, epochs, patience, output):
    from models import build_model

    train, validation, test = frames
    timesteps = ft_aed.input_timesteps(model_id, params.get("timesteps", 10))
    history_k = params.get("history_k", 10)
    is_phypro = model_id == "phypro"
    single_frame = model_id in ft_aed.SINGLE_GRAPH_MODELS
    weights = [1] * (3 * history_k if is_phypro else 3)
    train_sequence, _ = ft_aed.model_windows(model_id, train, timesteps, history_k, device=device)

    if is_phypro:
        from models.phypro.physics import (
            ConfidenceCalibrator, PhysicsHybridHelper, refit_prototype_regressions, train_physics_predictor,
        )

        clean_validation, _ = ft_aed.phypro_windows(validation, timesteps, history_k, device=device)
        validation_parts = [validation.loc[validation["day"] == day] for day in split["validation_days"]]
        validation_windows = [
            ft_aed.phypro_windows(frame, timesteps, history_k, hide_anomalies=False, device=device)
            for frame in validation_parts
        ]
        predictor = train_physics_predictor(train)
        if predictor is None:
            raise ValueError("Insufficient clean data to fit the physics predictor")
        predictor.calibrator = ConfidenceCalibrator()
        helper = PhysicsHybridHelper(predictor=predictor, weight=params.get("physics_weight", 1.),
                                     history_k=history_k, timesteps=timesteps)
    else:
        validation_sequence, validation_kept = ft_aed.model_windows(
            model_id, validation, timesteps, history_k, hide_anomalies=False, device=device,
        )
        clean_validation, _ = ft_aed.clean_validation_view(
            validation_sequence, validation_kept, validation, timesteps, single_frame,
        )

    # Most entry points instantiate a model before the trainer creates its own.
    edges = None
    if model_id in ft_aed.SINGLE_GRAPH_MODELS | ft_aed.SPACE_TIME_MODELS:
        edges = ft_aed.generate_edges()
    model = build_model(model_id, "ft_aed", params, ft_aed.NODES, edges=edges).to(device)
    if model_id not in SINGLE_INITIALIZATION:
        model = build_model(model_id, "ft_aed", params, ft_aed.NODES, edges=edges).to(device)
    training = fit(model, model_id, "ft_aed", train_sequence, clean_validation,
                   device=device, epochs=epochs, patience=patience, weights=weights,
                   learning_rate=params.get("learning_rate", 0.001),
                   accumulation_steps=params.get("batch_size", 4) if is_phypro else 1,
                   output=output)

    if is_phypro:
        helper = refit_prototype_regressions(model, train_sequence, helper)
        model.eval()
        scaling = _physics_scaling(_physics_components(model, train_sequence, weights, helper))
        validation_bundles, validation_errors = [], []
        for frame, (sequence, kept) in zip(validation_parts, validation_windows):
            validation_bundles.append(ft_aed.labels_for(frame, kept, timesteps))
            validation_errors.append(_physics_scores(_physics_components(model, sequence, weights, helper),
                                                     scaling, helper.weight))
        validation_bundle = _merge_bundles(validation_bundles)
        validation_scores = np.concatenate(validation_errors)
    else:
        validation_bundle = ft_aed.labels_for(validation, validation_kept, timesteps, single_frame)
        validation_scores = _baseline_scores(model, validation_sequence, weights)

    test_sequence, test_kept = ft_aed.model_windows(
        model_id, test, timesteps, history_k, hide_anomalies=False, device=device,
    )
    bundle = ft_aed.labels_for(test, test_kept, timesteps, single_frame)
    if is_phypro:
        scores = _physics_scores(_physics_components(model, test_sequence, weights, helper), scaling, helper.weight)
    else:
        scores = _baseline_scores(model, test_sequence, weights)
    clean_test = [item for item, clean in zip(test_sequence, bundle.clean) if clean]
    if not clean_test:
        raise ValueError("No clean test windows for reconstruction MSE")
    clean_mse = float(reconstruction_errors(model, clean_test, weights, device).mean())
    return validation_scores, validation_bundle, scores, bundle, clean_mse, training


def run(model_id, params, split, csv_path, device, epochs, patience, output):
    """Run one FT-AED model and date split and save comparable score arrays."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    raw_frames = ft_aed.load_split(csv_path, split["validation_days"], split["test_days"],
                                   split.get("training_excluded_days", ()))
    references = [ft_aed.evaluation_reference(frame) for frame in raw_frames[1:]]
    train_days = sorted(int(day) for day in raw_frames[0]["day"].unique())
    training, clean_mse = {}, None
    constant = CONSTANTS.get(model_id)
    if constant is not None:
        validation_bundle, validation_grid = references[0]
        bundle, test_grid = references[1]
        validation_scores = np.full(validation_bundle.window.shape, float(constant))
        scores = np.full(bundle.window.shape, float(constant))
        score_name = "constant_one" if constant else "constant_zero"
    else:
        frames = [ft_aed.label_anomalies(ft_aed.normalize_data(frame)) for frame in raw_frames]
        if model_id in CLASSICAL_SCORES:
            values = _classical(model_id, frames)
            score_name = CLASSICAL_SCORES[model_id]
        else:
            *values, training = _neural(model_id, params, split, frames, device, epochs, patience, output)
            score_name = "physics_hybrid" if model_id == "phypro" else "reconstruction"
        validation_scores, validation_bundle, scores, bundle, clean_mse = values
        validation_scores, validation_bundle, validation_grid = ft_aed.align_to_reference(
            validation_scores, validation_bundle, references[0],
        )
        scores, bundle, test_grid = ft_aed.align_to_reference(scores, bundle, references[1])

    grids = dict(validation=validation_grid, test=test_grid,
                 reconstruction_mse_coverage="native_model_clean_windows")
    report = ft_aed_report(validation_scores, validation_bundle, scores, bundle, model_id=model_id,
                           score_name=score_name, split=split, output=output, grids=grids,
                           training=training, clean_mse=clean_mse, constant=constant)
    metrics = dict(report["metrics"])
    fpr = metrics["window_fpr"]
    metrics.update(threshold=report["threshold"], threshold_rule=report["calibration"]["rule"],
                   specificity=1 - fpr if fpr is not None else None, fpr=fpr,
                   fa_per_hour=metrics["false_alarms_per_hour"], delay=metrics["detection_delay_minutes"])
    return dict(params=params, train_days=train_days, n_test_windows=test_grid["windows"],
                best_epoch=training.get("best_epoch"), epochs_completed=training.get("epochs_completed"),
                validation_mse=training.get("best_validation_mse"), report=report, test_metrics=metrics)
