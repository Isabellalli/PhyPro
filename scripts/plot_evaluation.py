"""Plot ROC and precision-recall curves, score distributions, and event delays."""

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np
from sklearn.metrics import precision_recall_curve, roc_curve

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot(task, output):
    result = json.loads((task / "result.json").read_text())
    with np.load(task / "scores.npz", allow_pickle=False) as archive:
        if result["dataset"] == "ft_aed":
            labels = archive["window_labels"]
            scores = np.asarray(archive["scores"], dtype=float)
            events = result["test_metrics"]["events"]
        else:
            test = archive["splits"] == "test"
            labels = archive["labels"][test]
            scores = archive[result["primary"]][test]
            events = []
    if scores.ndim == 2:
        scores = scores.mean(axis=1)
    known = labels != -1
    output.mkdir(parents=True, exist_ok=True)
    if np.unique(labels[known]).size == 2:
        fpr, tpr, _ = roc_curve(labels[known], scores[known])
        precision, recall, _ = precision_recall_curve(labels[known], scores[known])
        figure, axes = plt.subplots(1, 2, figsize=(8, 3))
        axes[0].plot(fpr, tpr)
        axes[0].set(xlabel="False positive rate", ylabel="True positive rate")
        axes[1].plot(recall, precision)
        axes[1].set(xlabel="Recall", ylabel="Precision")
        figure.tight_layout()
        figure.savefig(output / "roc_pr.png", dpi=160)
        plt.close(figure)

    figure, ax = plt.subplots(figsize=(4, 3))
    for label, name in ((0, "Normal"), (1, "Anomaly")):
        group = scores[labels == label]
        if group.size:
            ax.hist(group, bins=40, alpha=.5, density=True, label=name)
    if result["dataset"] == "ft_aed":
        metrics = result["test_metrics"]
    else:
        metrics = result["component_metrics"][result["primary"]]
    if metrics.get("threshold") is not None:
        ax.axvline(metrics["threshold"], color="black", linestyle="--", label="Window threshold")
    ax.set(xlabel="Anomaly score", ylabel="Density")
    ax.legend(fontsize=7)
    figure.tight_layout()
    figure.savefig(output / "scores.png", dpi=160)
    plt.close(figure)

    if events:
        delays = [event["delay_minutes"] for event in events if event["detected"]]
        figure, ax = plt.subplots(figsize=(4, 3))
        if delays:
            ax.hist(delays, bins=np.linspace(0, 15, 31))
        ax.set(xlabel="Detected-event delay (minutes)", ylabel="Events")
        figure.tight_layout()
        figure.savefig(output / "delay.png", dpi=160)
        plt.close(figure)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", type=Path, help="Experiment task directory containing result.json and scores.npz")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    plot(args.task, args.output or args.task / "plots")
