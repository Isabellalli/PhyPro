"""FT-AED traffic frames, training windows, and evaluation labels."""

from dataclasses import dataclass
from pathlib import Path
import hashlib

import numpy as np
import pandas as pd
import torch
from torch_geometric.data import Data
from tqdm import tqdm


FEATURES = ("occ", "speed", "volume")
NODES = 196
SINGLE_GRAPH_MODELS = {"gcn", "gat"}
TEMPORAL_GRAPH_MODELS = {"gat-lstm", "gcn-lstm", "gcn-tcn"}
SPACE_TIME_MODELS = {"stggat", "stg-rgcn"}
VECTOR_MODELS = {
    "mlp", "lstm", "tcn", "transformer", "fits", "frets", "omnianomaly",
    "mtadgat", "sarad", "catch",
}
LABEL_POLICY = {
    "human_before": 0,
    "human_after": 1800,
    "crash_before": 900,
    "crash_after": 1800,
    "cooldown_start": 1800,
    "cooldown_end": 6300,
    "cooldown_overrides_positive": True,
}


def load_split(csv_path, validation_days, test_days, training_excluded_days=()):
    """Read FT-AED in lane-major melt order and split by the configured days."""
    csv_path = Path(csv_path)
    if csv_path.is_dir():
        candidates = (csv_path, csv_path / "data", csv_path / "freeway-anomaly-data")
        csv_path = next(
            (path / "nashville_freeway_anomaly.csv" for path in candidates
             if (path / "nashville_freeway_anomaly.csv").is_file()),
            csv_path / "nashville_freeway_anomaly.csv",
        )
    validation_days = set(validation_days)
    test_days = set(test_days)
    excluded = set(training_excluded_days)
    if validation_days & test_days or excluded & (validation_days | test_days):
        raise ValueError("FT-AED training exclusions, validation and test dates overlap")

    raw = pd.read_csv(csv_path)
    identifiers = ["day", "milemarker", "human_label", "crash_record", "unix_time"]
    frame = pd.melt(
        raw,
        id_vars=identifiers,
        value_vars=[f"lane{lane}_speed" for lane in range(1, 5)],
        value_name="speed",
    ).sort_values(["unix_time", "milemarker"]).drop("variable", axis=1)
    order = frame.index.to_numpy()
    for feature in ("occ", "volume"):
        values = np.concatenate([raw[f"lane{lane}_{feature}"].to_numpy() for lane in range(1, 5)])
        frame[feature] = values[order]
    validation = frame.loc[(frame["day"] != 17) & frame["day"].isin(validation_days)].copy()
    test = frame.loc[(frame["day"] != 17) & frame["day"].isin(test_days)].copy()
    if set(validation["day"].unique()) != validation_days or set(test["day"].unique()) != test_days:
        raise ValueError("Requested FT-AED held-out days are absent from the dataset")
    train = frame.loc[~frame["day"].isin(validation_days | test_days | excluded | {17})].copy()
    return train, validation, test


def normalize_data(frame):
    """Apply the FT-AED feature scales used for training and scoring."""
    result = frame.copy()
    for feature, scale in (("occ", 100), ("speed", 80), ("volume", 25)):
        result[feature] /= scale
    return result


def interval_mask(times, events, before=0, after=7200):
    """Return the inclusive union of the event intervals."""
    times = np.asarray(times)
    events = np.sort(np.asarray(events))
    if not len(events):
        return np.zeros(times.shape, dtype=bool)
    latest = np.searchsorted(events - before, times, side="right") - 1
    return (latest >= 0) & (times <= events[np.maximum(latest, 0)] + after)


def label_anomalies(frame, include_manual=True):
    """Mark the conservative exclusion intervals used to select clean inputs."""
    times = frame["unix_time"].to_numpy()
    mask = interval_mask(
        times, frame.loc[frame["crash_record"] == 1, "unix_time"].unique(),
        before=1800, after=7200,
    )
    if include_manual:
        mask |= interval_mask(
            times, frame.loc[frame["human_label"] == 1, "unix_time"].unique(),
            before=0, after=7200,
        )
    frame.loc[mask, "anomaly"] = 1
    frame.fillna(0, inplace=True)
    return frame


class TimeIndex:
    """Preserve the lane order within each time frame."""

    def __init__(self, frame, dtype=None):
        self.positions = frame.groupby("unix_time", sort=True).indices
        self.times = np.asarray(sorted(self.positions))
        self.frame = frame
        self.features = frame[list(FEATURES)].to_numpy(dtype=dtype)

    def values(self, timestamp):
        return self.features[self.positions[timestamp]]

    def unique(self, timestamp, column):
        return np.unique(self.frame[column].to_numpy()[self.positions[timestamp]])


def collect_time_blocks(frame, include_labels=False):
    """Convert FT-AED records to the complete time frames used by classical models."""
    index = TimeIndex(frame)
    samples, labels, kept = [], [], []
    for position, timestamp in enumerate(index.times):
        block = index.values(timestamp)
        if len(block) != NODES:
            continue
        samples.append(block.astype(np.float32))
        kept.append(position)
        if include_labels and "anomaly" in frame:
            labels.append(frame["anomaly"].to_numpy()[index.positions[timestamp]])
    if not samples:
        raise ValueError("No valid time blocks were constructed from the data.")
    return {
        "samples": np.stack(samples),
        "labels": np.stack(labels) if labels else None,
        "kept_indices": np.asarray(kept, dtype=int),
        "unix_times": index.times,
    }


def generate_edges(milemarkers=range(49)):
    """Return the ordered lane-grid edges used by the FT-AED graph baselines."""
    nodes = len(milemarkers) * 4
    edges = []
    for node in range(nodes - 4):
        lane = node % 4
        if lane < 3:
            edges.append((node, node + 1))
        edges.extend((node, node + offset) for offset in range(4 - lane, 8 - lane))
    edges.extend((node, node + 1) for node in range(nodes - 5, nodes - 1))
    forward = torch.tensor(edges, dtype=torch.long)
    return torch.cat((forward, forward.flip(dims=[1])), dim=0).T


def generate_directed_edges_along_milemarkers(num_milemarkers=49, lanes=4):
    """Connect successive milemarkers within each lane in the flow direction."""
    edges = [(marker * lanes + lane, (marker + 1) * lanes + lane)
             for lane in range(lanes) for marker in range(num_milemarkers - 1)]
    if not edges:
        return torch.empty((2, 0), dtype=torch.long)
    return torch.tensor(edges, dtype=torch.long).T.contiguous()


def generate_relational_edges(milemarkers=range(49), timesteps=10):
    """Return the trained baseline's space-time edge and relation ordering."""
    nodes = len(milemarkers) * 4
    edges, relations = [], []

    def add_pair(left, right, forward_type, reverse_type):
        edges.extend(((left, right), (right, left)))
        relations.extend((forward_type, reverse_type))

    for step in range(timesteps):
        time_offset = step * NODES
        for node in range(nodes - 4):
            lane = node % 4
            current = time_offset + node
            if lane < 3:
                add_pair(current, current + 1, 0, 0)
            for offset in range(4 - lane, 8 - lane):
                add_pair(current, current + offset, 2, 1)
        last_nodes = range(time_offset + nodes - 5, time_offset + nodes - 1)
        for current in last_nodes:
            add_pair(current, current + 1, 0, 0)

        if step == timesteps - 1:
            continue
        for node in range(nodes - 4):
            lane = node % 4
            current = time_offset + node
            next_frame = current + nodes
            add_pair(current, next_frame, 3, 3)
            if lane < 3:
                add_pair(current, next_frame + 1, 3, 3)
            for offset in range(4 - lane, 8 - lane):
                add_pair(current, next_frame + offset, 5, 4)
        for current in last_nodes:
            add_pair(current, current + nodes, 3, 3)
            add_pair(current, current + nodes + 1, 3, 3)
    return torch.tensor(edges, dtype=torch.long).T, relations


def encode_hour_sin_cos(unix_time):
    """Encode the UTC hour for FT-AED graph conditioning."""
    hour = pd.to_datetime(unix_time, unit="s").hour
    angle = 2 * np.pi * (hour % 24) / 24.0
    return np.array([np.sin(angle), np.cos(angle)], dtype=np.float32)


def clean_validation_view(sequence, kept_indices, frame, timesteps, single_frame=False):
    """Select normal validation inputs while preserving their indices."""
    if len(sequence) != len(kept_indices):
        raise ValueError("sequence and kept_indices must align")
    index = TimeIndex(frame)
    flags = np.asarray([bool(index.unique(timestamp, "anomaly")[0]) for timestamp in index.times])
    counts = np.concatenate(([0], np.cumsum(flags)))
    clean, kept = [], []
    for sample, end in zip(sequence, kept_indices):
        is_clean = not flags[end] if single_frame else counts[end] == counts[end - timesteps]
        if is_clean:
            clean.append(sample)
            kept.append(end)
    return clean, kept


def input_timesteps(model_id, timesteps=10):
    """Return the model-specific FT-AED input span."""
    if model_id in {"gat", "mlp", "lstm"}:
        return 1
    return timesteps


def _frame_days_and_anomalies(index, any_node=False):
    days = [index.unique(timestamp, "day")[0] for timestamp in index.times]
    flags = []
    for timestamp in index.times:
        values = index.unique(timestamp, "anomaly")
        flags.append(bool(np.any(values != 0)) if any_node else bool(values[0]))
    return days, flags


def _window_ends(days, flags, timesteps, first_end, hide_anomalies):
    for end in range(first_end, len(days)):
        start = end - timesteps
        if any(day != days[end - 1] for day in days[start:end]):
            continue
        if hide_anomalies and any(flags[start:end]):
            continue
        yield end


def _graph_features(values, device):
    # Preserve column-major graph features for the original numerical reductions.
    return torch.tensor(np.asfortranarray(values), dtype=torch.float32).to(device)


def phypro_windows(frame, timesteps=10, history_k=10, hide_anomalies=True, device="cpu"):
    """Build directed history-feature graphs with exclusive window ends."""
    timesteps = int(timesteps)
    history_k = max(1, int(history_k))
    if timesteps < 1:
        raise ValueError("timesteps must be positive")
    index = TimeIndex(frame, dtype=np.float32)
    for timestamp, positions in index.positions.items():
        if len(positions) != NODES:
            raise ValueError(f"Expected {NODES} nodes at {timestamp}")

    days, anomalies = _frame_days_and_anomalies(index, any_node=True)
    edges = generate_directed_edges_along_milemarkers().to(device)
    inputs = {}

    def graph(position):
        if position not in inputs:
            history = index.times[position - history_k + 1:position + 1]
            features = np.concatenate([index.values(timestamp) for timestamp in history], axis=1)
            time = encode_hour_sin_cos(index.times[position])
            inputs[position] = (
                _graph_features(features, device),
                torch.tensor(time, dtype=torch.float32, device=device),
            )
        features, time = inputs[position]
        return Data(x=features, edge_index=edges, time_enc=time)

    sequence, kept = [], []
    ends = _window_ends(days, anomalies, timesteps, timesteps + history_k - 1, hide_anomalies)
    for end in tqdm(ends, desc="Generating STAE sequences"):
        graphs = [graph(position) for position in range(end - timesteps, end)]
        sequence.append((graphs, graph(end - 1)))
        kept.append(end)
    return sequence, kept


def model_windows(model_id, frame, timesteps=10, history_k=10, hide_anomalies=True, device="cpu"):
    """Build the model's FT-AED inputs and retain their time indices."""
    if model_id == "phypro":
        return phypro_windows(frame, timesteps, history_k, hide_anomalies, device)
    if model_id not in SINGLE_GRAPH_MODELS | TEMPORAL_GRAPH_MODELS | SPACE_TIME_MODELS | VECTOR_MODELS:
        raise ValueError(f"No FT-AED window builder for {model_id!r}")

    index = TimeIndex(frame)
    timesteps = input_timesteps(model_id, timesteps)
    if timesteps < 1:
        raise ValueError("timesteps must be positive")
    days, anomalies = _frame_days_and_anomalies(index)
    vector = model_id in VECTOR_MODELS
    if not vector:
        edges = generate_edges().to(device)
        frames = {}

        def graph(position):
            if position not in frames:
                features = index.values(index.times[position])
                frames[position] = _graph_features(features, device)
            return Data(x=frames[position], edge_index=edges)

    if model_id in SINGLE_GRAPH_MODELS:
        kept = [position for position, anomalous in enumerate(anomalies)
                if not hide_anomalies or not anomalous]
        return [graph(position) for position in kept], kept

    kept = list(_window_ends(days, anomalies, timesteps, timesteps, hide_anomalies))
    sequence = []
    if model_id in SPACE_TIME_MODELS:
        relations_edges, relations = generate_relational_edges(timesteps=timesteps)
        relations_edges = relations_edges.to(device)
        relations = torch.tensor(relations, dtype=torch.long, device=device)
    for end in tqdm(kept, desc="Generating FT-AED sequences"):
        values = [index.values(timestamp) for timestamp in index.times[end - timesteps:end]]
        if vector:
            window = torch.tensor(np.swapaxes(np.asarray(values), 0, 1), dtype=torch.float32)
            target = window[:, -1, :]
            if model_id == "transformer":
                target = target.clone()
            window, target = window.to(device), target.to(device)
        elif model_id in SPACE_TIME_MODELS:
            features = _graph_features(np.concatenate(values), device)
            window = Data(x=features, edge_index=relations_edges, edge_attr=relations)
            target = graph(end - 1)
        else:
            window = [graph(position) for position in range(end - timesteps, end)]
            target = Data(x=window[-1].x.clone(), edge_index=edges)
        sequence.append((window, target))
    return sequence, kept


@dataclass
class LabelBundle:
    window: np.ndarray
    nodes: np.ndarray
    times: np.ndarray
    days: np.ndarray
    cadence: float
    event_times: np.ndarray
    event_days: np.ndarray
    clean: np.ndarray


def labels_for(frame, kept_indices, timesteps=1, single_frame=False, inclusive=False):
    """Map sample indices to FT-AED ground truth and the associated crash reports."""
    if frame.empty:
        raise ValueError("Cannot label empty data")
    groups = frame.groupby("unix_time", sort=True).indices
    times = np.asarray(sorted(groups), dtype=float)
    counts = np.asarray([len(groups[timestamp]) for timestamp in times])
    if np.unique(counts).size != 1:
        raise ValueError("Node counts vary across timestamps")
    human = np.unique(frame.loc[frame["human_label"] == 1, "unix_time"].to_numpy())
    crashes = np.unique(frame.loc[frame["crash_record"] == 1, "unix_time"].to_numpy())
    incidents = np.union1d(human, crashes)
    positive = interval_mask(times, human, before=LABEL_POLICY["human_before"],
                             after=LABEL_POLICY["human_after"])
    positive |= interval_mask(times, crashes, before=LABEL_POLICY["crash_before"],
                              after=LABEL_POLICY["crash_after"])
    cooldown = interval_mask(
        times, incidents + LABEL_POLICY["cooldown_start"], before=0,
        after=LABEL_POLICY["cooldown_end"] - LABEL_POLICY["cooldown_start"],
    )
    base = np.where(cooldown, -1, np.where(positive, 1, 0))
    excluded = interval_mask(times, human, before=0, after=7200)
    excluded |= interval_mask(times, crashes, before=1800, after=7200)
    day_values = frame["day"].to_numpy()
    days = np.asarray([day_values[groups[timestamp][0]] for timestamp in times])
    deltas = np.diff(times)
    adjacent = (days[1:] == days[:-1]) & (deltas > 0)
    cadence = float(np.median(deltas[adjacent])) if adjacent.any() else 30.0

    indices = np.asarray(kept_indices, dtype=int)
    length = max(1, int(timesteps or 1))
    ends = indices + 1 if single_frame or inclusive else indices
    starts = ends - (1 if single_frame else length)
    if ((starts < 0) | (ends > len(times)) | (ends <= starts)).any():
        raise ValueError("Window indices outside the input frame")
    if np.any(days[starts] != days[ends - 1]):
        raise ValueError("An evaluation window crosses days")

    def any_in_window(mask):
        cumulative = np.r_[0, np.cumsum(mask.astype(int))]
        return cumulative[ends] - cumulative[starts] > 0

    window = np.where(any_in_window(base == 1), 1,
                      np.where(any_in_window(base == -1), -1, 0)).astype(int)
    nodes = np.repeat(window[:, None], int(counts[0]), axis=1)

    event_times, event_days = [], []
    previous = None
    for timestamp in crashes:
        day = days[np.searchsorted(times, timestamp)]
        if event_times and day == event_days[-1] and timestamp - previous <= cadence * 1.5:
            previous = timestamp
            continue
        event_times.append(timestamp)
        event_days.append(day)
        previous = timestamp

    return LabelBundle(
        window, nodes, times[ends - 1], days[ends - 1], cadence,
        np.asarray(event_times), np.asarray(event_days), ~any_in_window(excluded),
    )


def evaluation_reference(frame, label_window=10, history_k=10):
    """Construct the shared timestamp and label grid for formal FT-AED evaluation."""
    window, history = int(label_window), int(history_k)
    if min(window, history) < 1:
        raise ValueError("Evaluation window and history must be positive")
    warmup = window + history - 2
    timeline = frame[["unix_time", "day"]].drop_duplicates().sort_values("unix_time")
    days = timeline["day"].to_numpy()
    ends = []
    for day in np.unique(days):
        positions = np.flatnonzero(days == day)
        if len(positions) <= warmup + 1:
            raise ValueError(f"Not enough frames on day {day}")
        ends.extend((positions[warmup:-1] + 1).tolist())
    ends = np.asarray(sorted(ends), dtype=int)
    bundle = labels_for(frame, ends, timesteps=window)
    digest = hashlib.sha256()
    for array in (bundle.times, bundle.days, bundle.window):
        digest.update(np.asarray(array, dtype="<f8").tobytes())
    metadata = {
        "label_window": window,
        "history_k": history,
        "warmup_frames_per_day": warmup,
        "dropped_final_frame_per_day": True,
        "timestamps_and_labels_sha256": digest.hexdigest(),
        "windows": len(ends),
    }
    return bundle, metadata


def align_to_reference(scores, bundle, reference):
    """Align model scores to the complete FT-AED evaluation grid by timestamp."""
    reference_bundle, metadata = reference
    scores = np.asarray(scores)
    if scores.shape[0] != len(bundle.times) or len(np.unique(bundle.times)) != len(bundle.times):
        raise ValueError("Ambiguous score/timestamp mapping")
    order = np.argsort(bundle.times)
    times = bundle.times[order]
    positions = np.searchsorted(times, reference_bundle.times)
    if np.any(positions >= len(times)) or not np.array_equal(times[positions], reference_bundle.times):
        raise ValueError("Model does not cover the full common FT-AED evaluation grid")
    indices = order[positions]
    if not np.array_equal(bundle.days[indices], reference_bundle.days):
        raise ValueError("Score days differ from the common evaluation grid")
    return scores[indices], reference_bundle, dict(metadata)
