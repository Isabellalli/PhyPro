"""Chattanooga direction loading and input graphs."""

import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch_geometric.data import Data


VECTOR_MODELS = {"lstm", "tcn", "fits", "frets", "omnianomaly", "mtadgat",
                 "sarad", "catch", "transformer"}


def load_direction(root, region):
    """Read one direction's saved windows at its original split assignments."""
    folder = Path(root) / region
    manifest = json.loads((folder / "manifest.json").read_text())
    path = folder / "windows.npz"
    if hashlib.sha256(path.read_bytes()).hexdigest() != manifest["windows_sha256"]:
        raise ValueError(f"Chattanooga window checksum differs for {region}")
    with np.load(path, allow_pickle=False) as archive:
        data = dict(archive)
    if data["labels"][data["splits"] == "train"].any():
        raise ValueError(f"Chattanooga training windows must be normal for {region}")
    return data, manifest


def physics_training_frame(data):
    """Assemble the saved normal observations used to fit the physics predictor."""
    values = data["physics_training_values"]
    return pd.DataFrame({
        "occ": values[..., 0].ravel(),
        "speed": values[..., 1].ravel(),
        "volume": values[..., 2].ravel(),
        "anomaly": 0,
        "unix_time": np.repeat(data["physics_training_seconds"], values.shape[1]),
    })


def _graph(features, edges):
    return Data(
        x=features,
        edge_index=edges,
        batch=torch.zeros(features.shape[0], dtype=torch.long, device=features.device),
    )


def input_for(model_id, raw, time_enc, edges, st_edges=None, relations=None):
    """Construct a model's inputs from a 19-frame Chattanooga window."""
    if model_id == "phypro":
        frames = []
        for step in range(10):
            features = raw[step:step + 10].permute(1, 0, 2).reshape(raw.shape[1], 30)
            graph = _graph(features, edges)
            graph.time_enc = time_enc[step + 9]
            frames.append(graph)
        return frames, frames[-1].x
    current = raw[-1]
    if model_id == "mlp":
        return current, current
    if model_id in VECTOR_MODELS:
        length = 1 if model_id == "lstm" else 10
        return raw[-length:].permute(1, 0, 2), current
    if model_id in {"gcn", "gat"}:
        return _graph(current, edges), current
    if model_id in {"stggat", "stg-rgcn"}:
        graph = _graph(raw[-10:].reshape(-1, 3), st_edges)
        if model_id == "stg-rgcn":
            graph.edge_attr = relations
        return graph, current
    return [_graph(frame, edges) for frame in raw[-10:]], current


def space_time_edges(edges, n, steps=10):
    """Extend directed corridor edges across consecutive frames."""
    pieces, types = [], []
    for step in range(steps):
        pieces.append(edges + step * n)
        types.extend([2] * edges.shape[1])
        if step < steps - 1:
            node = torch.arange(n, device=edges.device)
            pieces.append(torch.stack((node + step * n, node + (step + 1) * n)))
            types.extend([3] * n)
            pieces.append(torch.stack((edges[0] + step * n, edges[1] + (step + 1) * n)))
            types.extend([5] * edges.shape[1])
    return torch.cat(pieces, dim=1), torch.tensor(types, dtype=torch.long, device=edges.device)


def eligible_events(root, region, data, event_metadata=None):
    """Return endpoint indices for eligible 15-minute test incident windows."""
    root = Path(root)
    metadata = Path(event_metadata) if event_metadata is not None else root / "event_source_metadata.csv"
    with metadata.open(newline="") as stream:
        events = list(csv.DictReader(stream))
    with (root / region / "sources.csv").open(newline="") as stream:
        sources = {int(row["source_id"]): row["split"] for row in csv.DictReader(stream)}
    splits = data["splits"].astype(str)
    index = {int(tick): position for position, tick in enumerate(data["end_ticks"])}
    eligible = []
    for event in events:
        if event.get("road_direction") != region or event.get("clip_label") != "1":
            continue
        if sources.get(int(event["source_id"])) != "test":
            continue
        report_tick = int(event["report_tick"])
        positions = [index.get(report_tick + offset) for offset in range(31)]
        if all(position is not None and splits[position] == "test" for position in positions):
            eligible.append(positions)
    return eligible
