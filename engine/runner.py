"""Run a model on one benchmark partition."""

import json
import random

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from .evaluator import _json_value

UNTRAINED = {"pca", "tucker", "knn", "kmeans", "all-normal", "all-anomaly"}


def write_json(path, payload):
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(_json_value(payload), indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def seed_run(dataset, device, seed=42):
    torch.set_num_threads(1)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.set_device(device)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = dataset == "ft_aed"
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = dataset == "ft_aed"


def run_task(dataset, model, partition, params, data_root, device, epochs, patience,
             output, event_metadata=None):
    device = torch.device("cpu" if model in UNTRAINED else device)
    seed_run(dataset, device)
    output.mkdir(parents=True, exist_ok=False)
    partition_id = partition["group"] if dataset == "ft_aed" else partition["id"]
    config = dict(dataset=dataset, model=model, partition=partition, params=params, device=str(device),
                  seed=42, max_epochs=epochs, patience=patience)
    write_json(output / "config.json", config)
    print(f"{dataset} / {partition_id} / {model} ({device})", flush=True)
    if dataset == "ft_aed":
        from .ft_aed import run

        with threadpool_limits(limits=1):
            result = run(model, params, partition, data_root, device, epochs, patience, output)
    else:
        from .chattanooga import run

        with threadpool_limits(limits=1, user_api="openmp"):
            result = run(model, params, partition_id, data_root, device, epochs, patience, output, event_metadata)
    result.update(status="complete", dataset=dataset, model=model, partition=partition_id, params=params)
    write_json(output / "result.json", result)
    return result
