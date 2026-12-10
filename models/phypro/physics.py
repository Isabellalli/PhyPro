"""Physics regressions and prototype-conditioned residual scoring."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Optional

import numpy as np
import pandas as pd
import torch
from torch_geometric.data import Data

if TYPE_CHECKING:
    from .network import SpatioTemporalAutoencoder


@dataclass
class PhysicsLinearModel:
    coef_volume: float
    coef_occ: float
    coef_time_sin: float
    coef_time_cos: float
    bias: float

    def predict(self, volume: np.ndarray, occ: np.ndarray, time_features: np.ndarray) -> np.ndarray:
        if time_features.ndim == 1:
            time_features = np.expand_dims(time_features, axis=0)
        sin_term = time_features[:, 0]
        cos_term = time_features[:, 1]
        pred = (
            self.coef_volume * volume
            + self.coef_occ * occ
            + self.coef_time_sin * sin_term
            + self.coef_time_cos * cos_term
            + self.bias
        )
        return np.clip(pred, 0.0, 1.0)


@dataclass
class ConfidenceCalibrator:
    std_multiplier: float = 0
    bounds: tuple[float, float] = (0.2, 0.9)
    default: float = 0.5
    samples: dict[tuple[int, int], list[float]] = field(default_factory=lambda: defaultdict(list))
    stats: dict[tuple[int, int], tuple[float, float]] = field(default_factory=dict)

    def observe(self, max_conf: float, history_k: Optional[int], timesteps: Optional[int]) -> None:
        if history_k is None or timesteps is None:
            return
        key = (int(history_k), int(timesteps))
        self.samples[key].append(float(max_conf))

    def finalize(self) -> None:
        for key, values in self.samples.items():
            if not values:
                continue
            arr = np.asarray(values, dtype=np.float64)
            mean = float(arr.mean())
            std = float(arr.std() + 1e-6)
            self.stats[key] = (mean, std)

    def _nearest_stats(self, history_k: int, timesteps: int) -> Optional[tuple[float, float]]:
        if not self.stats:
            return None
        key = (int(history_k), int(timesteps))
        if key in self.stats:
            return self.stats[key]
        closest = min(
            self.stats.keys(),
            key=lambda k: abs(k[0] - history_k) + abs(k[1] - timesteps),
        )
        return self.stats.get(closest)

    def threshold(self, history_k: Optional[int], timesteps: Optional[int]) -> float:
        if history_k is None or timesteps is None:
            return self.default
        if self.stats == {} and self.samples:
            self.finalize()
        stats = self._nearest_stats(int(history_k), int(timesteps))
        if stats is None:
            return self.default
        mean, std = stats
        return mean - self.std_multiplier * std


@dataclass
class PhysicsPredictor:
    global_model: PhysicsLinearModel
    prototype_models: dict[int, PhysicsLinearModel]
    calibrator: Optional[ConfidenceCalibrator] = None
    fallback_threshold: float = 0.5

    def predict(
        self,
        volume: np.ndarray,
        occ: np.ndarray,
        time_features: np.ndarray,
        assign: Optional[np.ndarray] = None,
        history_k: Optional[int] = None,
        timesteps: Optional[int] = None,
    ) -> np.ndarray:
        if not self.prototype_models or assign is None:
            return self.global_model.predict(volume, occ, time_features)

        assign_arr = assign
        if isinstance(assign_arr, torch.Tensor):
            assign_arr = assign_arr.detach().cpu().numpy()
        assign_arr = np.asarray(assign_arr, dtype=np.float64)
        if assign_arr.ndim == 1:
            assign_arr = np.expand_dims(assign_arr, axis=0)
        max_confidence = float(assign_arr.max()) if assign_arr.size else 0.0
        if self.calibrator is not None:
            self.calibrator.threshold(history_k, timesteps)
        if max_confidence < 0.3:
            return self.global_model.predict(volume, occ, time_features)

        best_indices = assign_arr.argmax(axis=1)
        proto_idx = int(best_indices[0]) if best_indices.size else 0
        model = self.prototype_models.get(proto_idx, self.global_model)
        preds = model.predict(volume, occ, time_features)
        return np.clip(preds, 0.0, 1.0)

    def set_prototype_model(self, proto_idx: int, model: PhysicsLinearModel) -> None:
        self.prototype_models[proto_idx] = model


@dataclass
class PhysicsHybridHelper:
    predictor: PhysicsPredictor
    weight: float
    history_k: int
    timesteps: Optional[int] = None
    min_proto_samples: int = 1


@dataclass
class PrototypeOnlyThreshold:
    threshold: np.ndarray
    stats: dict


@dataclass
class PhysicsOnlyThreshold:
    threshold: np.ndarray
    stats: dict


def _fit_physics_linear_model(feature_blocks: np.ndarray, targets: np.ndarray) -> Optional[PhysicsLinearModel]:
    if feature_blocks.size == 0 or targets.size == 0:
        return None

    design = np.hstack([
        feature_blocks,
        np.ones((feature_blocks.shape[0], 1), dtype=np.float64),
    ])

    coef, *_ = np.linalg.lstsq(design, targets, rcond=None)
    return PhysicsLinearModel(
        coef_volume=float(coef[0]),
        coef_occ=float(coef[1]),
        coef_time_sin=float(coef[2]),
        coef_time_cos=float(coef[3]),
        bias=float(coef[4]),
    )


def encode_hour_sin_cos(unix_ts: float):
    """Encode hour-of-day as sin/cos for periodic time conditioning."""
    hour = pd.to_datetime(unix_ts, unit='s').hour
    angle = 2 * np.pi * (hour % 24) / 24.0
    return np.array([np.sin(angle), np.cos(angle)], dtype=np.float32)


def train_physics_predictor(df: pd.DataFrame) -> Optional[PhysicsPredictor]:
    anomaly_col = df.get("anomaly")
    clean = df if anomaly_col is None else df[anomaly_col == 0]
    if clean.empty:
        return None

    base_feats = clean[["volume", "occ"]].to_numpy(dtype=np.float64)
    encodings = {ts: encode_hour_sin_cos(ts) for ts in clean['unix_time'].unique()}
    time_feats = np.vstack(clean['unix_time'].map(encodings).values).astype(np.float64)
    feature_blocks = np.hstack([base_feats, time_feats])
    targets = clean["speed"].to_numpy(dtype=np.float64)

    global_model = _fit_physics_linear_model(feature_blocks, targets)
    if global_model is None:
        return None

    return PhysicsPredictor(global_model=global_model, prototype_models={})


def refit_prototype_regressions(
    model: "SpatioTemporalAutoencoder",
    train_sequence,
    helper: Optional[PhysicsHybridHelper],
) -> Optional[PhysicsHybridHelper]:
    if helper is None or not getattr(model, "use_prototypes", False):
        return helper

    proto_features: defaultdict[int, list[np.ndarray]] = defaultdict(list)
    proto_targets: defaultdict[int, list[np.ndarray]] = defaultdict(list)

    for temporal_graphs, curr_graph in train_sequence:
        with torch.no_grad():
            _, _, _, assign, _ = model.forward_with_prototypes(temporal_graphs)

        if assign is None or assign.numel() == 0:
            continue
        assign_np = assign.detach().cpu().numpy()
        proto_idx = int(assign_np.argmax())
        max_conf = float(assign_np.max())
        calibrator = getattr(helper.predictor, "calibrator", None) if helper is not None else None
        if calibrator is not None:
            calibrator.observe(max_conf, helper.history_k, len(temporal_graphs))
        if assign_np.max() < 0.5:
            continue

        feature_dim = curr_graph.x.shape[1]
        per_step = feature_dim // helper.history_k
        if per_step < 3:
            continue

        latest = curr_graph.x[:, -per_step:].detach().cpu().numpy()
        occ = latest[:, 0]
        speed = latest[:, 1]
        volume = latest[:, 2]

        time_enc = getattr(curr_graph, "time_enc", None)
        if time_enc is None:
            time_block = np.zeros((latest.shape[0], 2), dtype=np.float64)
        else:
            time_np = time_enc.detach().cpu().numpy()
            if time_np.ndim == 0:
                time_np = np.array([float(time_np), 0.0], dtype=np.float64)
            time_block = np.tile(time_np.reshape(1, -1), (latest.shape[0], 1)).astype(np.float64)

        feature_block = np.column_stack([volume, occ, time_block[:, 0], time_block[:, 1]])
        proto_features[proto_idx].append(feature_block)
        proto_targets[proto_idx].append(speed)

    fitted = 0
    for proto_idx, blocks in proto_features.items():
        X = np.vstack(blocks) if blocks else np.empty((0, 4), dtype=np.float64)
        y_blocks = proto_targets.get(proto_idx, [])
        y = np.concatenate(y_blocks) if y_blocks else np.empty(0, dtype=np.float64)
        if X.shape[0] < helper.min_proto_samples:
            continue
        model_fit = _fit_physics_linear_model(X, y)
        if model_fit is None:
            continue
        helper.predictor.set_prototype_model(proto_idx, model_fit)
        fitted += 1

    if fitted == 0:
        print("Prototype-specific physics regression skipped: insufficient confident assignments.")
    else:
        print(f"Fitted prototype-specific physics regressions for {fitted} cluster(s).")

    calibrator = getattr(helper.predictor, "calibrator", None) if helper is not None else None
    if calibrator is not None:
        calibrator.finalize()

    return helper


def compute_physics_residual_sq(
    graph: Data,
    helper: PhysicsHybridHelper,
    assign: Optional[np.ndarray] = None,
) -> np.ndarray:
    feature_dim = graph.x.shape[1]
    per_step = feature_dim // helper.history_k
    if per_step < 3:
        return np.zeros(graph.x.shape[0], dtype=np.float32)
    raw = graph.x.detach().cpu().numpy()
    num_nodes = raw.shape[0]
    try:
        history = raw.reshape(num_nodes, helper.history_k, per_step)
    except ValueError:
        history = raw[:, -per_step:].reshape(num_nodes, 1, per_step)

    occ_hist = history[:, :, 0].astype(np.float64, copy=False)
    speed_hist = history[:, :, 1].astype(np.float64, copy=False)
    volume_hist = history[:, :, 2].astype(np.float64, copy=False)

    time_enc = getattr(graph, "time_enc", None)
    steps = history.shape[1]
    if time_enc is None:
        time_block = np.zeros((num_nodes, steps, 2), dtype=np.float64)
    else:
        time_np = time_enc.detach().cpu().numpy()
        if time_np.ndim == 0:
            time_np = np.array([float(time_np), 0.0], dtype=np.float64)
        time_vec = np.asarray(time_np, dtype=np.float64).reshape(1, 1, -1)
        if time_vec.shape[-1] == 1:
            time_vec = np.concatenate([time_vec, np.zeros_like(time_vec)], axis=-1)
        time_block = np.tile(time_vec, (num_nodes, steps, 1))

    assign_np: Optional[np.ndarray]
    if assign is None:
        assign_np = None
    else:
        assign_np = assign.detach().cpu().numpy() if isinstance(assign, torch.Tensor) else np.asarray(assign)
        assign_np = assign_np.astype(np.float64, copy=False)

    volume_flat = volume_hist.reshape(-1)
    occ_flat = occ_hist.reshape(-1)
    time_flat = time_block.reshape(-1, time_block.shape[-1])
    pred_flat = helper.predictor.predict(
        volume_flat,
        occ_flat,
        time_flat,
        assign=assign_np,
        history_k=helper.history_k,
        timesteps=getattr(helper, "timesteps", None) or steps,
    )
    pred_hist = pred_flat.reshape(num_nodes, steps)

    residual_sq = (pred_hist - speed_hist) ** 2
    return residual_sq.mean(axis=1)


def apply_physics_penalty(
    weighted_error: np.ndarray,
    graph: Data,
    helper: Optional[PhysicsHybridHelper],
    assign: Optional[np.ndarray] = None,
) -> np.ndarray:
    if helper is None:
        return weighted_error
    penalty = compute_physics_residual_sq(graph, helper, assign=assign)
    return weighted_error + helper.weight * penalty

