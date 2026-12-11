<p align="center">
  <img src="assets/phypro-banner.jpg" width="900" alt="A pastel road with cars, traffic sensors, and a pink ribbon">
</p>

# PhyPro

**Physics-informed, prototype-based traffic anomaly detection**

This repository evaluates PhyPro and 23 baselines on road sensor data from
FT-AED and Chattanooga.

[Quick start](#quick-start) ✧ [Full benchmarks](#full-benchmarks) ✧ [Code structure](#code-structure)

## Quick start

Install the dependencies in a Python 3.8 environment.

```bash
python -m pip install -r requirements.txt
```

| Dataset | Local data | Default split |
| --- | --- | --- |
| FT-AED | `dataset/FT-AED/nashville_freeway_anomaly.csv` | `group1` |
| Chattanooga | Six direction folders under `dataset/Chattanooga/` | I-24E |

Each Chattanooga direction folder contains `manifest.json`, `sources.csv`, and
`windows.npz`. For event metrics, put `event_source_metadata.csv` in
`dataset/Chattanooga/` or pass it with `--event-metadata`. Use `--data-dir` for
data stored elsewhere.

```bash
python main.py --dataset ft_aed --model phypro --device cuda:0
python main.py --dataset chattanooga --model phypro --device cuda:0
python main.py --dataset ft_aed --model pca
```

## Dataset Preparation

For convenient reproduction of the experimental results, the datasets used in our experiments are available at:

**Dataset Download: [Google Drive archive](https://drive.google.com/file/d/17dV99aXXpK0j0WsKdNs4Kc7znmkeve27/view?usp=sharing)**

Download and extract the archive into the project root directory, preserving the original directory structure.

The original datasets are available at:

- FT-AED: [freeway-anomaly-data](https://github.com/acoursey3/freeway-anomaly-data)
- Chattanooga: [Zenodo record 7964288](https://zenodo.org/records/7964288)

All datasets remain subject to their original licenses. Please cite the corresponding original publications when using these datasets.

## Full benchmarks

Run all 24 models on the five FT-AED date splits or the six Chattanooga road
directions.

```bash
python main.py --dataset ft_aed --split all --model all --device cuda:0
python main.py --dataset chattanooga --split all --model all --device cuda:0
```

Use `--model phypro` or another model ID to run one model across all partitions.
Results and summary tables go under `results/runs/` by default. Run
`python main.py --help` for the available options.

## Code structure

| Path | Purpose |
| --- | --- |
| [main.py](main.py) | Experiment entry point |
| [configs/](configs/) | Dataset splits and model parameters |
| [datasets/](datasets/) | Data loading and model input preparation |
| [models/](models/) | PhyPro, physics-based scoring, and baselines |
| [engine/](engine/) | Training, evaluation, and result aggregation |
