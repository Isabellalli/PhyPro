"""Run or summarize PhyPro benchmark experiments."""

import argparse
from datetime import datetime
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CONFIG = ROOT / "configs"
MODEL_PARAMS = CONFIG / "models" / "parameters.json"
DATASET_DIRS = {"ft_aed": "FT-AED", "chattanooga": "Chattanooga"}


def _read(path):
    return json.loads(path.read_text())


def main():
    defaults = _read(MODEL_PARAMS)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=DATASET_DIRS)
    parser.add_argument("--model", choices=[*defaults, "all"], default="phypro")
    parser.add_argument("--device", default="cpu", help="PyTorch device, for example cuda:0")
    parser.add_argument("--split", help="FT-AED group, fixed, all, or a Chattanooga road direction")
    parser.add_argument("--data-dir", type=Path, help="Dataset directory or FT-AED CSV")
    parser.add_argument("--event-metadata", type=Path, help="Chattanooga event_source_metadata.csv")
    parser.add_argument("--params", type=Path, help="JSON mapping model IDs to parameter dictionaries")
    parser.add_argument("--output", type=Path, help="Directory for this experiment")
    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--summarize", type=Path, metavar="RUN_DIR")
    args = parser.parse_args()

    from engine.aggregate import summarize

    if args.summarize is not None:
        summarize(args.summarize, _read(args.summarize / "tasks.json"), allow_partial=True)
        return
    if args.dataset is None:
        parser.error("--dataset is required for an experiment")
    if args.epochs < 1 or args.patience < 1:
        parser.error("--epochs and --patience must be positive")
    if args.event_metadata is not None and args.dataset != "chattanooga":
        parser.error("--event-metadata is only used with Chattanooga")

    from engine.runner import run_task, write_json

    dataset = args.dataset
    metadata = _read(CONFIG / "datasets" / (dataset + ".json"))
    if dataset == "ft_aed":
        partitions = {entry["group"]: entry for entry in metadata["groups"]}
        split = args.split or "group1"
        if split == "fixed":
            split = "group2"
    else:
        partitions = {entry["id"]: entry for entry in metadata["directions"]}
        split = args.split or "00I24E"
        split = next((key for key, entry in partitions.items() if entry["road_direction"] == split), split)
    if split != "all" and split not in partitions:
        parser.error("valid splits are " + ", ".join([*partitions, "all"]))
    selected = list(partitions) if split == "all" else [split]
    models = list(defaults) if args.model == "all" else [args.model]
    params = _read(args.params) if args.params else defaults
    if any(model not in params or not isinstance(params[model], dict) for model in models):
        parser.error("parameter file must contain a dictionary for each selected model")
    for model in models:
        if params[model].get("timesteps", 10) != 10 or params[model].get("history_k", 10) != 10:
            parser.error("The benchmark cohorts use 10 temporal frames and 10 history frames")

    data_root = args.data_dir or ROOT / "dataset" / DATASET_DIRS[dataset]
    output = args.output or ROOT / "results" / "runs" / (
        dataset + "_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    tasks = [dict(dataset=dataset, model=model, partition=key) for key in selected for model in models]
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "tasks.json", tasks)
    for task in tasks:
        key, model = task["partition"], task["model"]
        run_task(dataset, model, partitions[key], params[model], data_root, args.device, args.epochs,
                 args.patience, output / key / model, args.event_metadata)
    summarize(output, tasks)
    print(f"Results written to {output.resolve()}", flush=True)


if __name__ == "__main__":
    main()
