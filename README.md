# ReForm

This repository contains the implementation and experiment configurations for the manuscript:

**ReForm: Exploiting Structured Weather and Calendar Contexts for Regional Electricity Load Forecasting**

ReForm is a two-stage framework for day-ahead regional electricity load forecasting. It first uses a load-weather fusion backbone, **WeatherForm**, to model interactions between historical load and gridded meteorological fields. It then applies **calendar-routed residual refinement** to correct regime-dependent forecasting bias, especially around weekends, holidays, and calendar-transition regimes.

The manuscript is currently under review. Citation information will be added after publication.

---

## Overview

Regional electricity load is affected by structured external contexts:

- **Weather context**: meteorological drivers vary spatially across a regional load footprint.
- **Calendar-regime context**: demand patterns change across workdays, weekends, holidays, and transition days.

ReForm preserves these structures instead of flattening them into generic covariates.

The model contains two stages:

1. **Stage 1: WeatherForm**
   - Fuses historical load with gridded weather fields.
   - Uses cross-attention to capture load-weather interactions.
   - Produces a base day-ahead forecast.

2. **Stage 2: Calendar-routed residual refinement**
   - Freezes the trained WeatherForm backbone.
   - Uses observable calendar-regime context to route residual experts.
   - Refines the base forecast by correcting regime-dependent residual bias.

---

## Repository Structure

```text
ReForm_released/
├── BasicTS/
│   ├── ReForm/
│   │   ├── SMART-DS-AUS-WeekToDay-Stage1.py
│   │   ├── SMART-DS-AUS-WeekToDay-Stage2.py
│   │   ├── SMART-DS-GSO-WeekToDay-Stage1.py
│   │   ├── SMART-DS-GSO-WeekToDay-Stage2.py
│   │   ├── SMART-DS-SFO1-WeekToDay-Stage1.py
│   │   ├── SMART-DS-SFO1-WeekToDay-Stage2.py
│   │   ├── SMART-DS-SFO2-WeekToDay-Stage1.py
│   │   ├── SMART-DS-SFO2-WeekToDay-Stage2.py
│   │   ├── SMART-DS-SFO3-WeekToDay-Stage1.py
│   │   ├── SMART-DS-SFO3-WeekToDay-Stage2.py
│   │   ├── SMART-DS-SFO4-WeekToDay-Stage1.py
│   │   ├── SMART-DS-SFO4-WeekToDay-Stage2.py
│   │   ├── arch/
│   │   └── run.sh
│   ├── baselines/
│   ├── basicts/
│   ├── experiments/
│   └── power/
├── baseline_CrossViVit/
├── baseline_FusionSF/
├── basicts.yml
├── multimodal.yml
└── README.md
```

### Main components

| Path | Description |
|---|---|
| `BasicTS/ReForm/` | ReForm model configurations and main experiment entry files. |
| `BasicTS/ReForm/arch/` | ReForm architecture implementation. |
| `BasicTS/ReForm/run.sh` | Convenience script for running ReForm experiments. |
| `BasicTS/baselines/` | BasicTS-based load-only and classical baseline configurations. |
| `BasicTS/basicts/` | BasicTS framework code used by this repository. |
| `BasicTS/power/` | Power-system forecasting data loaders, runners, and scalers. |
| `baseline_CrossViVit/` | Adapted CrossViViT baseline for regional load forecasting. |
| `baseline_FusionSF/` | Adapted FusionSF baseline for regional load forecasting. |
| `basicts.yml` | Conda environment for ReForm and BasicTS-based baselines. |
| `multimodal.yml` | Conda environment for CrossViViT and FusionSF baselines. |

---

## Dependency on BasicTS

This repository builds on the **BasicTS** time-series forecasting framework.

For BasicTS framework usage, launcher behavior, configuration conventions, and general workflow, please refer to the upstream BasicTS repository:

<https://github.com/GestaltCogTeam/BasicTS>

This repository focuses on ReForm, SMART-Regime experiment settings, and adapted baseline implementations.

---

## Environment Setup

This repository uses two separate Conda environments.

| Environment file | Used for |
|---|---|
| `basicts.yml` | `BasicTS/ReForm/` and `BasicTS/baselines/` |
| `multimodal.yml` | `baseline_CrossViVit/` and `baseline_FusionSF/` |

### ReForm / BasicTS environment

Create the environment:

```bash
conda env create -f basicts.yml
conda activate reform-basicts
```

This environment is used for:

- ReForm Stage-1 WeatherForm experiments;
- ReForm Stage-2 residual refinement experiments;
- BasicTS-based load-only and classical baselines.

Depending on your CUDA version and local machine configuration, you may need to install PyTorch manually following the official PyTorch instructions:

<https://pytorch.org/get-started/locally/>

### Multimodal baseline environment

Create the environment:

```bash
conda env create -f multimodal.yml
conda activate reform-multimodal
```

This environment is used for:

- `baseline_CrossViVit/`;
- `baseline_FusionSF/`.

These two baselines are adapted from multimodal solar forecasting settings to the regional electricity load forecasting task.

---

## SMART-Regime Dataset

The experiments are based on **SMART-Regime**, a multimodal benchmark for day-ahead regional electricity load forecasting.

SMART-Regime aligns:

- regional load profiles from SMART-DS;
- ERA5-Land gridded weather fields;
- spatial footprint metadata;
- seven-class calendar-regime annotations.

Dataset link:

> **SMART-Regime dataset:** [Zenado Link](https://zenodo.org/records/24992612)

The dataset has not yet been uploaded to this repository. The download link and data placement instructions will be updated after the dataset is released.

Expected data paths are defined in the corresponding configuration files under:

```text
BasicTS/ReForm/
BasicTS/baselines/
baseline_CrossViVit/configs/
baseline_FusionSF/configs/
```

Before running experiments, please make sure the dataset files are placed according to the paths specified in the configuration files.

---

## Running ReForm Experiments

The main ReForm experiment configurations are located in:

```text
BasicTS/ReForm/
```

Each region has two configuration files:

| Region | Stage 1 Config | Stage 2 Config |
|---|---|---|
| AUS | `SMART-DS-AUS-WeekToDay-Stage1.py` | `SMART-DS-AUS-WeekToDay-Stage2.py` |
| GSO | `SMART-DS-GSO-WeekToDay-Stage1.py` | `SMART-DS-GSO-WeekToDay-Stage2.py` |
| SFO1 | `SMART-DS-SFO1-WeekToDay-Stage1.py` | `SMART-DS-SFO1-WeekToDay-Stage2.py` |
| SFO2 | `SMART-DS-SFO2-WeekToDay-Stage1.py` | `SMART-DS-SFO2-WeekToDay-Stage2.py` |
| SFO3 | `SMART-DS-SFO3-WeekToDay-Stage1.py` | `SMART-DS-SFO3-WeekToDay-Stage2.py` |
| SFO4 | `SMART-DS-SFO4-WeekToDay-Stage1.py` | `SMART-DS-SFO4-WeekToDay-Stage2.py` |

A convenience script is provided at:

```text
BasicTS/ReForm/run.sh
```

Example:

```bash
cd BasicTS/ReForm
bash run.sh
```

The typical workflow is:

1. Train the Stage-1 WeatherForm backbone.
2. Train the Stage-2 calendar-routed residual refinement module.
3. Evaluate the final ReForm model.

Please check and modify `run.sh` according to your local paths, GPU IDs, and experiment settings.

---

## Running BasicTS-based Baselines

BasicTS-based baselines are located under:

```text
BasicTS/baselines/
```

Included baselines include:

- Average
- Persistence
- LightGBM
- DLinear
- NLinear
- N-BEATS
- Informer
- PatchTST
- iTransformer
- TimeMixer

These baselines use the `basicts.yml` environment.

---

## Running Multimodal Baselines

The adapted weather-informed multimodal baselines are located under:

```text
baseline_CrossViVit/
baseline_FusionSF/
```

Use the multimodal environment:

```bash
conda activate reform-multimodal
```

Each baseline has its own configuration files under its `configs/` directory. Please check the corresponding local README files and configuration files before running.

---

## Experimental Setting

The main SMART-Regime experiments follow a day-ahead forecasting setup.

| Item | Setting |
|---|---|
| Task | Day-ahead regional electricity load forecasting |
| Input length | 7 days |
| Forecast horizon | 1 day |
| Resolution | 15 minutes |
| History steps | 672 |
| Prediction steps | 96 |
| Regions | AUS, GSO, SFO1, SFO2, SFO3, SFO4 |
| Split | Chronological train / validation / test split |
| Metrics | MAE, MAPE, non-regular MAPE, worst-regime MAPE |

---

## Notes

- The manuscript is currently under review.
- Citation information will be added after publication.
- The SMART-Regime dataset link will be updated after the dataset is uploaded.
- The code relies on BasicTS for the main training and evaluation workflow.
- PyTorch installation may need to be adjusted according to the CUDA version of your machine.

---

## License

Please refer to the license files included in this repository and in the upstream components.

This repository includes code adapted from or built upon external projects. Please also follow the licenses of the corresponding upstream repositories.
EOF
