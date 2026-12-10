"""Regression check for FT-AED graph feature layouts."""

import unittest

import numpy as np
import pandas as pd

from datasets.ft_aed import NODES, model_windows


class GraphLayoutTests(unittest.TestCase):
    def test_graph_features_preserve_column_major_layout(self):
        frames = 20
        size = frames * NODES
        frame = pd.DataFrame({
            "unix_time": np.repeat(np.arange(frames) * 30, NODES),
            "day": np.ones(size, dtype=int),
            "anomaly": np.zeros(size, dtype=int),
            "occ": np.linspace(0., 1., size, dtype=np.float32),
            "speed": np.linspace(1., 0., size, dtype=np.float32),
            "volume": np.full(size, .5, dtype=np.float32),
        })
        for model in ("phypro", "gcn", "gat", "gcn-lstm", "gat-lstm", "gcn-tcn", "stggat", "stg-rgcn"):
            with self.subTest(model=model):
                sequence, _ = model_windows(model, frame)
                sample = sequence[0]
                if hasattr(sample, "x"):
                    graphs = [sample]
                else:
                    inputs, target = sample
                    graphs = [*inputs, target] if isinstance(inputs, list) else [inputs, target]
                for graph in graphs:
                    self.assertEqual(graph.x.stride(), (1, graph.x.shape[0]))
