"""Summarize completed experiment tasks."""

import csv
import json
import math

import numpy as np

METRICS = ("precision", "recall", "pr_auc", "specificity", "fpr", "fa_per_hour", "f1", "roc_auc", "threshold")
EVENTS = ("event_recall", "delay", "eligible_events", "detected_events")


def _mean(group, key):
    values = [row[key] for row in group if row[key] is not None]
    return float(np.mean(values)) if values else None


def _number(value):
    return float(value) if value is not None and math.isfinite(float(value)) else None


def _write(path, rows, fields):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def summarize(root, tasks, *, allow_partial=False):
    groups = {}
    rows = []
    for task in tasks:
        directory = root / task["partition"] / task["model"]
        path = directory / "result.json"
        if allow_partial and not path.is_file():
            continue
        result = json.loads(path.read_text())
        if result.get("status") != "complete" or any(result[key] != value for key, value in task.items()):
            raise ValueError(f"Unexpected result in {path}")
        metrics = result["test_metrics"]
        row = dict(task, n_test_windows=result["n_test_windows"], threshold_rule=metrics.get("threshold_rule"))
        row.update({key: _number(metrics.get(key)) for key in (*METRICS, *EVENTS)})
        rows.append(row)
        groups.setdefault((row["dataset"], row["model"]), []).append(row)
    if not rows:
        raise ValueError("No completed tasks to summarize")

    summaries = []
    for (dataset, model), group in sorted(groups.items()):
        summary = {"dataset": dataset, "model": model, "tasks": len(group)}
        summary.update({key: _mean(group, key) for key in METRICS})
        for key in ("eligible_events", "detected_events"):
            counts = [row[key] for row in group if row[key] is not None]
            summary[key] = int(sum(counts)) if counts else None
        if dataset == "chattanooga":
            eligible, detected = summary["eligible_events"], summary["detected_events"]
            summary["event_recall"] = detected / eligible if eligible else None
            delays = [(row["delay"], row["detected_events"]) for row in group
                      if row["delay"] is not None and row["detected_events"]]
            summary["delay"] = (sum(delay * n for delay, n in delays) / sum(n for _, n in delays)
                                if delays else None)
        else:
            summary.update({key: _mean(group, key) for key in ("event_recall", "delay")})
        summaries.append(summary)

    _write(root / "metrics.csv", rows,
           ("dataset", "partition", "model", "n_test_windows", *METRICS, *EVENTS, "threshold_rule"))
    _write(root / "metrics_summary.csv", summaries, ("dataset", "model", "tasks", *METRICS, *EVENTS))
    coverage = [{"dataset": dataset, "model": model, "completed": len(groups.get((dataset, model), [])),
                 "planned": sum(task["dataset"] == dataset and task["model"] == model for task in tasks)}
                for dataset, model in sorted({(task["dataset"], task["model"]) for task in tasks})]
    _write(root / "coverage.csv", coverage, ("dataset", "model", "completed", "planned"))
