# **Fine-Grained Acoustic-Only Speech-Based Cognitive Assessment in Dementia Through Cluster-Based Pseudo-Label Fine-Tuning of Whisper**

This repository contains the implementation of **Cluster Pseudo-Label Fine-Tuning (CPFT)**, a Whisper fine-tuning method for acoustic-only cognitive assessment. The method supports MMSE regression, binary dementia classification, and three-class HC/MCI/dementia classification.

## **Dataset**

Our experiments were conducted on four speech datasets: ADReSS, ADReSSo, DementiaBank (DB), and PROCESS-2. The dataset statistics are shown below.

| Dataset | Samples | Segments | MMSE | MMSE Score |
|:---|---:|---:|---:|---:|
| ADReSS | 78 / 0 / 78 | 257 / 0 / 325 | 155 | 23.37 ± 6.90 |
| ADReSSo | 115 / 0 / 122 | 383 / 0 / 505 | 237 | 23.23 ± 6.86 |
| DB | 222 / 0 / 255 | 691 / 0 / 960 | 398 | 22.92 ± 6.55 |
| PROCESS-2 | 200 / 150 / 50 | 732 / 512 / 151 | 174 | 26.22 ± 3.81 |

Sample and segment counts are reported in the order HC/MCI/DEM. MMSE denotes the number of samples with valid scores. MMSE Score is reported as mean ± standard deviation.

CPFT Stage 1 uses one 30-second input per 16 kHz recording, center-cropping longer recordings and repeating shorter recordings to fill the window. For final feature extraction, recordings are loaded at 16 kHz and divided into 30-second segments with 30% overlap. In the code, `ADReSS-IS2020`, `ADReSSo21`, and `Pitt` correspond to the paper names ADReSS, ADReSSo, and DB, respectively.

## **Models**

The `data` folder contains frozen Whisper feature extraction, the Vanilla FT, self-supervised adaptation (SSA), and Task-Adaptive Pretraining (TAP) baselines, together with the three-stage CPFT pipelines for MMSE regression, binary classification, and three-class classification.

The `models` folder contains the downstream LRU model and the MLP, LSTM, Transformer, Mamba-3, and Slice comparison models. The main hyperparameters are documented in `hyperparameter.txt`. MMSE regression is evaluated using RMSE, MAE, R2, and Pearson correlation. Classification is evaluated using accuracy, precision, recall, and Macro-F1.

Segment-level features and predictions are mapped back to their original recordings through the saved `indices` arrays. The reported metrics are calculated at the recording level.

## Operations Guide

CPFT consists of four sequential upstream scripts followed by downstream model training. For MMSE regression, run the following scripts in order:

```text
CPFT_stage1.py -> CPFT_stage2.py -> CPFT_stage3.py -> CPFT_exteact.py -> lru.py
```

Stage 1 performs task-aware Whisper adaptation. Stage 2 applies K-means to the adapted representations and generates cluster pseudo-labels. Stage 3 performs masked cluster prediction together with the MMSE objective. The extraction script exports the adapted Whisper features, which are then used to train and evaluate the downstream LRU model.

For binary classification, use:

```text
CPFT_2class_stage1.py -> CPFT_2class_stage2.py -> CPFT_2class_stage3.py -> CPFT_2class_extract.py -> lru_2class.py
```

For PROCESS-2 three-class classification, use:

```text
CPFT_3class_stage1.py -> CPFT_3class_stage2.py -> CPFT_3class_stage3.py -> CPFT_3class_extract.py -> lru_3class.py
```

Before execution, configure the username, project root, dataset paths, local Whisper checkpoint, GPU ID, dataset option, Whisper layer, and number of unfrozen layers at the top of the corresponding scripts. The server code paths are:

```text
/home/<username>/alzheimer_environment/data
/home/<username>/alzheimer_environment/models
```

The CPFT scripts use the `whisper_ptapt_faiss` environment, while the LRU scripts use `audiojax_gpu`. All upstream stages use the official training split only. The official test split is used for feature extraction and downstream evaluation.

### Five-Fold MMSE Cross-Validation

From the repository root, run [`generate_five_folds.py`](data/generate_five_folds.py) as `python -m data.generate_five_folds` with `--work`, `--dataset`, and `--config`. The JSON config supplies audio and MMSE metadata paths. The folds use the official training split. For DB (Pitt), all visits from official test subjects are held out, and the remaining recordings are split by subject. Use the same `--work` and `--dataset` for all stages.

```text
Frozen: feature_cv_extract.py -> lru_cv.py --method frozen
CPFT:   CPFT_cv_stage1.py -> CPFT_cv_stage2.py -> CPFT_cv_stage3.py -> CPFT_cv_exteact.py -> lru_cv.py --method cpft
```

Run the feature extraction and CPFT scripts as `python -m data.<module>` with `--whisper-model`, and run LRU as `python -m models.lru_cv`. The scripts use all five folds by default. Frozen evaluates feature layers 1–12 individually. CPFT uses feature layer 12 and varies the number of unfrozen layers from 1 to 12. After training, rerun the LRU command with `--summarize` and select the configuration with the lowest mean recording-level validation RMSE across the five folds.

## Environment Specifications

### Software Environment

| Environment | Python | Main use |
|:---|:---:|:---|
| `audiojax_gpu` | 3.9.25 | LRU, LSTM, Transformer, MLP, upstream models, Vanilla FT, TAP |
| `audiojax_gpu_mamba3` | 3.10.20 | Mamba-3 |
| `slice_mmse` | 3.11.15 | Slices |
| `whisper_ptapt_faiss` | 3.10.19 | CPFT, SSA |

The complete package versions for the four independent environments are recorded in `requirements.txt`.

## **Result**

The `result` folder contains the detailed multi-seed results for ADReSS, ADReSSo, DB, and PROCESS-2. The CPFT stages use a fixed run seed of 42. The upstream representations are held fixed across the five downstream regression runs, which use seeds 401–405. Each workbook reports the mean and standard deviation of the evaluation metrics over these five seeds.
