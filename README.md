<p align="center">
  <img src="assets/phypro-icon.svg" width="112" alt="PhyPro icon showing a traffic network, a physics curve, and prototype centers">
</p>

# PhyPro

**Physics-aware Prototypical Learning for Network-level Traffic Anomaly Detection**

Ruoheng Li, Xinyu Chen, Mei Miao, Xi Zhu, and Xianbin Cao

**Paper status:** Currently under review.

This repository contains the official implementation of PhyPro, a physics-aware prototypical learning framework for network-level traffic anomaly detection.

PhyPro integrates prototype-based representation learning and physics-aware estimation, combining reconstruction and physical residuals for anomaly detection.

The repository includes implementations of PhyPro and 23 baseline models, experimental configurations, dataset preparation instructions, and evaluation protocols for reproducing the results on the FT-AED and Chattanooga datasets.

## Installation

Install the dependencies in a Python 3.8 environment.

```bash
python -m pip install -r requirements.txt
```

## Dataset Preparation

For convenient reproduction of the experimental results, the datasets used in our experiments are available at:

**Dataset Download: [Google Drive archive](https://drive.google.com/file/d/17dV99aXXpK0j0WsKdNs4Kc7znmkeve27/view?usp=sharing)**

<sub>During peer review, the dataset is not publicly available. Please contact <a href="mailto:ruohengli@buaa.edu.cn">ruohengli@buaa.edu.cn</a> to request the archive password.</sub>

Download and extract the archive into the project root directory, preserving the original directory structure.

| Dataset | Local data | Default split |
| --- | --- | --- |
| FT-AED | `dataset/FT-AED/nashville_freeway_anomaly.csv` | `group1` |
| Chattanooga | Six direction folders under `dataset/Chattanooga/` | I-24E |

Each Chattanooga direction folder contains `manifest.json`, `sources.csv`, and `windows.npz`. For event metrics, put `event_source_metadata.csv` in `dataset/Chattanooga/` or pass it with `--event-metadata`. Use `--data-dir` for data stored elsewhere.

The original datasets are available at:

- FT-AED: [freeway-anomaly-data](https://github.com/acoursey3/freeway-anomaly-data)
- Chattanooga: [Zenodo record 7964288](https://zenodo.org/records/7964288)

All datasets remain subject to their original licenses. Please cite the corresponding original publications when using these datasets.

## Running Experiments

Run one model on a selected dataset with:

```bash
python main.py --dataset ft_aed --model phypro --device cuda:0
python main.py --dataset chattanooga --model phypro --device cuda:0
python main.py --dataset ft_aed --model pca
```

Run all 24 models on the five FT-AED date splits or the six Chattanooga road directions with:

```bash
python main.py --dataset ft_aed --split all --model all --device cuda:0
python main.py --dataset chattanooga --split all --model all --device cuda:0
```

Use `--model phypro` or another model ID to run one model across all partitions. Results and summary tables go under `results/runs/` by default. Run `python main.py --help` for the available options.

## Code structure

| Path | Purpose |
| --- | --- |
| [main.py](main.py) | Experiment entry point |
| [configs/](configs/) | Dataset splits and model parameters |
| [datasets/](datasets/) | Data loading and model input preparation |
| [models/](models/) | PhyPro, physics-based scoring, and baselines |
| [engine/](engine/) | Training, evaluation, and result aggregation |

## Citation

If you find this work useful in your research, please cite:

```bibtex
@unpublished{li2026phypro,
  title  = {Physics-aware Prototypical Learning for Network-level Traffic Anomaly Detection},
  author = {Li, Ruoheng and Chen, Xinyu and Miao, Mei and Zhu, Xi and Cao, Xianbin},
  note   = {Manuscript under review},
  year   = {2026}
}
```

The citation information will be updated upon publication.

## Copyright

Copyright (c) 2026 The PhyPro Authors.
All rights reserved.

Third-party implementations and datasets remain subject to their respective licenses.
