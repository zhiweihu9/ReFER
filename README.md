# Beyond Incident Context: Learning to Retrieve Historical Responses for Traffic Forecasting

This repository provides the official implementation of **ReFER**, presented in **Beyond Incident Context: Learning to Retrieve Historical Responses for Traffic Forecasting** (**KDD 2027**).

## Overview

Contextually similar incidents can induce different traffic responses. ReFER augments parametric forecasting with an explicit memory of historical event responses. Response-Supervised Retrieval (RSR) learns response compatibility from realized training responses and retrieves relevant cases using only incident context, observed traffic states, and preliminary forecasts at inference. A bounded adaptive gate combines retrieved and parametric responses to produce the final forecast.

## Framework

![ReFER framework](img/framework.png)

## Results

![Forecasting results on Alameda, Contra Costa, and Orange](img/results.png)

Mean ± standard deviation over three seeds. Bold and underlined values indicate the best and second-best results; Average covers all 12 forecast steps.

## Data

We use the model-ready XTraffic datasets provided by [IGSTGNN](https://github.com/fanlixiang/IGSTGNN). Download them from [Kaggle](https://www.kaggle.com/datasets/lixiangfan/data4igstgnn) and place the city folders under `data/xtraffic/`:

```text
data/xtraffic/Alameda/
data/xtraffic/Contra_Costa/
data/xtraffic/Orange/
```

Each city folder should contain:

```text
adj_matrix.npy
desc_mapping.json
incident_all.npy
incident_stats.npz
sensors.csv
type_mapping.json
```

See [data details](data/xtraffic/README.md) for the preparation instructions.

## Quick Start

Clone the repository:

```bash
git clone https://github.com/zhiweihu9/ReFER.git
cd ReFER
```

Run the following commands from the repository root.

### Environment

Create a Conda environment and install the dependencies:

```bash
conda create -n refer python=3.10 pip -y
conda activate refer
python -m pip install -r requirements.txt
```

### Prepare Data

Generate chronological training, validation, and test splits with a ratio of 70%/15%/15%:

```bash
python data/xtraffic/prepare_splits.py --dataset Alameda
python data/xtraffic/prepare_splits.py --dataset Contra_Costa
python data/xtraffic/prepare_splits.py --dataset Orange
```

The script preserves sample order and reuses the existing normalization.

### Training

Run ReFER on one dataset with one seed:

```bash
python run_experiments.py --dataset Alameda --seed 2024 --device cuda:0
```

### Full Reproduction

Run all three datasets with seeds 2024, 2025, and 2026:

```bash
python run_experiments.py --all --device cuda:0
```

Each run automatically evaluates the best validation checkpoint after training. Experiment settings are defined in [run_experiments.py](run_experiments.py).

## Acknowledgements

We thank the authors of [IGSTGNN](https://github.com/fanlixiang/IGSTGNN) for their processed XTraffic data and implementation resources, and [LargeST](https://github.com/liuxu77/LargeST) for its open traffic forecasting benchmark and experimental framework. The original dataset project is [XTraffic](https://xaitraffic.github.io/).

ReFER code is released under the [MIT license](LICENSE).

## Citation

If you use ReFER in your research, please cite:

```bibtex
@inproceedings{hu2027refer,
  author    = {Zhiwei Hu and Jun Xie and Zijian Zhang and Liang Zhang and Guangxu Zhu},
  title     = {Beyond Incident Context: Learning to Retrieve Historical Responses for Traffic Forecasting},
  booktitle = {Proceedings of the ACM SIGKDD Conference on Knowledge Discovery and Data Mining},
  year      = {2027}
}
```
