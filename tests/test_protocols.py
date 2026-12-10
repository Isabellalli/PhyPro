"""Regression checks for the benchmark threshold and summary rules."""

import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from engine.aggregate import summarize
from engine.evaluator import best_f1_threshold, corridor_event_metrics, corridor_window_metrics


class ProtocolTests(unittest.TestCase):
    def test_chattanooga_ties(self):
        scores = np.array([1., 0., 0., 0.])[:, None]
        labels = np.array([1, 1, 0, 0])
        data = {"labels": labels, "splits": np.full(4, "test")}
        self.assertEqual(corridor_window_metrics(data, scores)["threshold"], 0.)
        metrics = corridor_event_metrics(data, scores, [[1, 0]])
        self.assertEqual(metrics["threshold"], 1.)
        self.assertEqual(metrics["delay"], .5)

    def test_ft_aed_threshold_ignores_unknowns(self):
        threshold, _ = best_f1_threshold(np.array([1., 0., 0., 0., 5.]),
                                         np.array([1, 1, 0, 0, -1]))
        self.assertEqual(threshold, 1.)

    def test_chattanooga_summary_pools_events(self):
        tasks = [dict(dataset="chattanooga", model="pca", partition=region)
                 for region in ("00I24E", "00I24W")]
        metrics = [dict(f1=.25, eligible_events=5, detected_events=3, delay=1.),
                   dict(f1=.75, eligible_events=1, detected_events=1, delay=3.)]
        with TemporaryDirectory() as folder:
            root = Path(folder)
            for task, values in zip(tasks, metrics):
                path = root / task["partition"] / task["model"]
                path.mkdir(parents=True)
                (path / "result.json").write_text(json.dumps(dict(
                    task, status="complete", test_metrics=values, n_test_windows=10)))
            summarize(root, tasks)
            with (root / "metrics_summary.csv").open(newline="") as stream:
                row = next(csv.DictReader(stream))
            self.assertEqual(float(row["f1"]), .5)
            self.assertEqual(float(row["event_recall"]), 4 / 6)
            self.assertEqual(float(row["delay"]), 1.5)


if __name__ == "__main__":
    unittest.main()
