# -*- coding: utf-8 -*-
# -*- coding: utf-8 -*-


"""LRU MMSE regression on five-fold Whisper features."""


try:
    from .paper_names import paper_dataset_name
except ImportError:
    from paper_names import paper_dataset_name


# ===== 0. Global Configuration Module (first here) =====


import os


import sys


import re


import subprocess


from pathlib import Path


from typing import Dict, List, Optional, Sequence


import argparse
import csv
import math
import statistics

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data.generate_five_folds import (
    FEATURE_TAGS, FOLDS, LAYERS, SEEDS, add_fold_argument, add_work_arguments, check_all_folds,
    completed_job, dataset_lock, feature_dir, file_tag, fingerprint, job_signature,
    read_fold, read_json, require_artifacts, result_dir, selection, write_json,
)

METRICS = ("rmse", "mae", "r2", "pearson")


def metrics_for_fold(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = {}
        for row in csv.DictReader(stream):
            label = row["seed"].strip()
            if not label.isdecimal():
                continue
            seed = int(label)
            if seed not in SEEDS or seed in rows or row.get("model") != "lru":
                raise ValueError(f"Unexpected seed/model or duplicate seed in {path}")
            scores = {metric: float(row[f"val_audio_{metric}"]) for metric in METRICS}
            if not all(map(math.isfinite, scores.values())):
                raise ValueError(f"Non-finite validation metrics for seed {seed} in {path}")
            rows[seed] = scores
    if set(rows) != set(SEEDS):
        raise ValueError(f"Missing seeds in {path}: {sorted(set(SEEDS) - rows.keys())}")
    return rows


def run_fold(work, dataset, method, layer, unfreeze, fold_id, lock):
    cohort, fold = read_fold(work, dataset, fold_id)
    features = feature_dir(work, dataset, method, layer, unfreeze, fold_id)
    tag = file_tag(layer)
    require_artifacts(features, (f"feature_{tag}_train.pt", f"labels1_{tag}_train.pt",
                                 f"indices_{tag}_train.pt", "feature_meta.json", "cv_completed.json"))
    feature_signature = read_json(features / "cv_completed.json")
    source_step = "frozen" if method == "frozen" else "cpft-features"
    source_fold = fold if method == "cpft" else None
    expected = job_signature(dataset, source_step, layer, unfreeze, cohort, source_fold,
                             whisper_model=feature_signature["whisper_model"])
    if feature_signature != expected:
        raise ValueError(f"Feature provenance does not match this run: {features}")

    destination = result_dir(work, dataset, method, layer, unfreeze) / f"fold{fold_id}"
    output_name = f"{dataset}_multiseed_best_metrics.csv"
    signature = job_signature(dataset, f"lru-{method}", layer, unfreeze, cohort, fold,
                              whisper_model=feature_signature["whisper_model"])
    if completed_job(destination, signature, (output_name,)):
        return
    if destination.exists():
        raise FileExistsError(f"Incomplete LRU output. Move it aside before retrying: {destination}")

    env = {key: value for key, value in os.environ.items() if not key.startswith(("CV_", "LRU_"))}
    env.update(
        CV_LRU_WORKER="1", CV_WORK_ROOT=str(work), CV_FOLD_ID=str(fold_id),
        LRU_BATCH_CHILD="1", LRU_ACTIVE_DATASET_OPTION=dataset, LRU_MODEL_NAMES="lru",
        LRU_ACTIVE_MODEL_NAME="lru", LRU_ACTIVE_SOURCE_MODE="freeze" if method == "frozen" else "finetune",
        LRU_ACTIVE_FEATURE_MODEL_TAG=FEATURE_TAGS[method],
        LRU_ACTIVE_FEATURE_SELECTION_TAG=selection(method, layer, unfreeze),
        LRU_ACTIVE_FEATURE_DATA_DIR_OVERRIDE=str(features), LRU_ACTIVE_FEATURE_FILE_TAG=tag,
        LRU_ACTIVE_OUTPUT_EXPORT_PREFIX=str(destination), LRU_ACTIVE_FOLD_ID=str(fold_id),
        LRU_FOLD_IDS=str(fold_id), LRU_ALL_FOLD_IDS="1,2,3,4,5", LRU_RUN_SINGLE_SEED_400="0",
        LRU_RUN_MULTI_SEEDS="1", LRU_MULTI_SEEDS=",".join(map(str, SEEDS)),
        PYTHONDONTWRITEBYTECODE="1",
    )
    subprocess.run([sys.executable, "-m", "models.lru_cv"], cwd=Path(__file__).resolve().parents[1],
                   env=env, check=True, pass_fds=(lock.fileno(),))
    metrics_for_fold(destination / output_name)
    write_json(destination / "cv_completed.json", signature)


def summarize_folds(work, dataset, method, layer, unfreeze):
    directory = result_dir(work, dataset, method, layer, unfreeze)
    seed_rows, fold_rows = [], []
    for fold_id in FOLDS:
        fold_directory = directory / f"fold{fold_id}"
        marker = fold_directory / "cv_completed.json"
        if not marker.is_file():
            raise FileNotFoundError(f"Missing completed fold result: {fold_directory}")
        _, fold = read_fold(work, dataset, fold_id)
        if read_json(marker)["split_id"] != fingerprint(fold):
            raise ValueError(f"Results belong to an outdated fold manifest: {fold_directory}")
        scores = metrics_for_fold(fold_directory / f"{dataset}_multiseed_best_metrics.csv")
        seed_rows.extend({"fold": fold_id, "seed": seed, **metrics} for seed, metrics in sorted(scores.items()))
        row = {"fold": fold_id, "n_seed": len(scores), "n_val_audio": len(fold["val"])}
        for metric in METRICS:
            values = [record[metric] for record in scores.values()]
            row[f"audio_{metric}"] = statistics.mean(values)
            row[f"audio_{metric}_std"] = statistics.stdev(values)
        fold_rows.append(row)
    summary = {"dataset": dataset, "method": method, "selection": selection(method, layer, unfreeze),
               "n_folds": len(fold_rows)}
    for metric in METRICS:
        name = f"audio_{metric}"
        values = [row[name] for row in fold_rows]
        summary[name] = statistics.mean(values)
        summary[f"{name}_std"] = statistics.stdev(values)
    for name, rows in (("val_fold_seed_metrics.csv", seed_rows),
                       ("val_fold_seed_mean_summary.csv", fold_rows),
                       ("val_5fold_mean_summary.csv", [summary])):
        path = directory / name
        temporary = path.with_suffix(".csv.tmp")
        with temporary.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
        temporary.replace(path)
    print(f"{summary['selection']}: {summary['audio_rmse']:.4f} validation RMSE")


def main():
    parser = argparse.ArgumentParser(description="Train or summarize the MMSE LRU cross-validation models.")
    add_work_arguments(parser)
    add_fold_argument(parser)
    parser.add_argument("--method", choices=("frozen", "cpft", "both"), default="both")
    parser.add_argument("--layer", type=int, choices=LAYERS,
                        help="One feature layer. Defaults to 1–12 for frozen and 12 for CPFT.")
    parser.add_argument("--unfreeze", type=int, choices=LAYERS, help="One CPFT unfrozen-layer count.")
    parser.add_argument("--summarize", action="store_true", help="Summarize the saved results from all five folds.")
    args = parser.parse_args()
    work = args.work.expanduser().resolve()
    candidates = []
    if args.method in ("both", "frozen"):
        candidates.extend(("frozen", layer, None) for layer in (LAYERS if args.layer is None else (args.layer,)))
    if args.method in ("both", "cpft"):
        layer = LAYERS[-1] if args.layer is None else args.layer
        if args.unfreeze is not None and args.unfreeze > layer:
            parser.error("--unfreeze cannot exceed --layer")
        counts = range(1, layer + 1) if args.unfreeze is None else (args.unfreeze,)
        candidates.extend(("cpft", layer, count) for count in counts)
    with dataset_lock(work, args.dataset) as lock:
        check_all_folds(work, args.dataset)
        for method, layer, unfreeze in candidates:
            if args.summarize:
                summarize_folds(work, args.dataset, method, layer, unfreeze)
            else:
                for fold_id in sorted(set(args.fold)):
                    run_fold(work, args.dataset, method, layer, unfreeze, fold_id, lock)


if __name__ == "__main__" and os.environ.get("CV_LRU_WORKER") != "1":
    main()
    raise SystemExit(0)

CONFIG_ROOT_DIR = os.environ["CV_WORK_ROOT"]
ACTIVE_FOLD_ID = int(os.environ["CV_FOLD_ID"])


CONFIG_FEATURE_ROOT = os.path.join(CONFIG_ROOT_DIR, "feature_tensor")


CONFIG_OUTPUT_ROOT = os.path.join(CONFIG_ROOT_DIR, "outputs")


# UEA Cache.


CONFIG_PRESPLIT_CACHE_NAME = "UEA"


# ====== Basic data set / model configuration ======
# Optional: "ADReSS-IS2020", "ADReSSo21", "Pitt", "PROCESS-2"
#
# Modify here when the batch runs.


DATASET_OPTIONS = ["ADReSS-IS2020"]


def _canonical_dataset_option(value: str) -> str:
    """Map the public ADReSS name to the existing internal dataset key."""
    value = str(value).strip()
    return "ADReSS-IS2020" if value == "ADReSS" else value


# Keeps a single value variable for internal use in old functions;
# The parent process will overwrite it individually in _launch_batch_runs_if_ned() using DATASET_OPTIONS;
# child The process will cover it through LRU_ACTIVE_DATASET_OPTION.


DATASET_OPTION = _canonical_dataset_option(DATASET_OPTIONS[0])


# Replace "List control" with "List control"


MODEL_NAMES = ["lru"]  # Optional: ["lru"], ["lstm"], ["transformer"]


# ====== Characteristic source configuration (compatible with freezing feature + fine-tuning) ======
# 1) FEAT_MODEL_NAME corresponds to FEAT_MODEL_NAME in frozen.py;
#    Freezing features such as:
#    feature_tensor/DATASET/FEAT_MODEL_NAME/singleX/
# 2) FT_MODEL_NAME corresponds to MODEL_NAME in VanillaFT.py;
#    Fine-tuned feature catalogues such as:


FEAT_MODEL_NAME = (
    "whisper_small"  # Freezing hubert_base / wav2vec2_base / wavlm_base_plus / whisper_small
)


FT_MODEL_NAME = ""  # The modifier doesn't need ft_, the code will be filled.


FEATURE_SOURCE_MODES = ["freeze"]  # Option: ["freeze", ["finenetune"), or both.


# official_train Full training; financial_test only monitors and reports.


ENABLE_RECURSIVE_BATCH = True  # Set False if you want to use a custom path,; keep True when a parent process batch is found


# ====== Run Switch ======
#    - RUN_SINGLE_SEED_400=True  -> I'll run it alone, seed=400.
#    - RUN_MULTI_SEEDS=True      -> Run MULTI_SEEDS
# Default recommendation:
#    - Close single seed
#    - multi-seed Start


RUN_SINGLE_SEED_400 = False


RUN_MULTI_SEEDS = True


MULTI_SEEDS = [401, 402, 403, 404, 405]  # [401,402,403,404,405]


# val_* is the historical field name official_test; EVAL_OFFICIAL_TEST controls the evaluation and export of additional test_* aliases only.


EVAL_OFFICIAL_TEST = False


# The location where MODEL_NAME is still read in the old code compatibility;
# active model, which is actually in force, will be decided in the later environmental variable coverage area in accordance with MODEL_NAMES / ACTIVE_MODEL_NAME.


MODEL_NAME = MODEL_NAMES[0]


# ====== Add: Layered filter the feature directory to read ======
# Use similar to frozen.py:
# 1) Leave empty [] -> without layer filtering, maintaining the original full-scale return
# 2) Set to [5,6] -> read-only directory such as single5 / single5_unfree* / single6 / single6_unfree*


SINGLE_LAYERS = [12]


# ====== Add: Filter ====== on unfree layers only for "minding features"
# 1) Leave empty [ ]-> without filtering unfree, single5_unfree1 / single5_unfree2
# 2) Set [1] -> to retain *_unfree1
# 3) When used jointly with SINGLE_LAYERS:
#    SINGLE_LAYERS=[5], UNFREE_LAYER_NUM=[1]
#    => Match single5_unfree1 only


UNFREE_LAYER_NUM = [1]


# ====== One-run bottom configuration (used when ENABLE_RECURSIVE_BATCH=False or as child process) ======


FEATURE_MODEL_TAG = ""


FEATURE_SELECTION_TAG = ""


FEATURE_DATA_DIR_OVERRIDE = None


FEATURE_FILE_TAG = "whisper_single12_0.3_30s"


# ====== Save path label ======
# As requested, the final output root directory is unified as follows:


OUTPUT_MODEL_TAG = MODEL_NAME


OUTPUT_DATASET_TAG = DATASET_OPTION


OUTPUT_FEATURE_TAG = FEATURE_MODEL_TAG


OUTPUT_SELECTION_TAG = FEATURE_SELECTION_TAG


OUTPUT_EXPORT_PREFIX_OVERRIDE = None


# ====== Training and evaluation configuration ======


RANDOM_SEED = 400


BATCH_SIZE = 16


# ====== Current training protocol: maximum of 10 epochs for all neurodownstream models with uniform early-stopping rules = = = = = =


TARGET_EPOCHS = 10


# Formal current training protocol:
# "Maximum of TARGET_EPOCHS=10 + train_loss early stopping".
#
# So here must be True:
#   num_steps_run = TARGET_EPOCHS * steps_per_epoch
#
# NUM_STEPS Compatibility as old code only; not effective under formal current training protocols.


USE_FIXED_EPOCHS = True


NUM_STEPS = 6000


PRINT_STEPS = None


# 1. The maximum number of epochs is 10;
# 2. early stoppingThe only thing that is monitored on the official_train is the tradein_loss.
# 3. Three consecutive epochs were discontinued earlier when no more than 1e-4 improvements were made;
# 4. Q: What do you want to do?
# 5. Final use of the last epoch model at the time of cessation.


USE_EARLY_STOPPING = True


EARLY_STOPPING_STEPS = 3


EARLY_STOPPING_MONITOR = "train_loss"


EARLY_STOPPING_MIN_DELTA = 1e-4


EARLY_STOPPING_RESTORE_BEST = False


# Final reporting strategy:
# - In the absence of early stop: final epoch report TARGET_EPOCHS;
# - If train_loss early stop: Final epoch when reporting is discontinued;
# - Do not use official_test to select epoch.


EPOCH_SELECTION_POLICY = "last_epoch_or_train_loss_early_stop"


TEST_MONITOR_ONLY = True


LR_LRU = 1e-4


LR_TRANSFORMER = 1e-4


# LSTM Align with LRU: Same basic learning rate.


LR_LSTM = 1e-4


LR_MAMBA = 1e-4


WARMUP_EPOCHS = 2


COSINE_ALPHA = 0.05


# ====== Time-sequencing model selection optimiser configuration: Default Adam, enhanced switch currently off ======


USE_ADAMW_WITH_GRAD_CLIP = False


OPTIMIZER_ADAMW_CLIP_MODELS = []


GRAD_CLIP_NORM = 1.0


OPT_WEIGHT_DECAY = 1e-4


# ====== Monitoring indicator: Calculate and record only, not participate in checkpoint selection ======


EPOCH_SELECTION_OBJECTIVE = "audio_rmse"


# ====== audio-level Aggregation Configuration ======


AUDIO_AGG_PRIMARY_METHOD = "mean"


AUDIO_AGG_TRIM_RATIO = 0.10


# ====== PROCESS-2 Earmarked: MMSE barrel weight / mix loss ======
# To construct [target, weight] in build_raw_dataset(), the True must be maintained.


USE_PROCESS2_MMSE_BIN_WEIGHT = True


# PROCESS-2 train The distribution is extremely high MMSE and therefore the combined 3 slot is used for training:
# [0,21), [21,26), [26,31)


PROCESS2_MMSE_BIN_EDGES = [0.0, 21.0, 26.0, 31.0]


PROCESS2_MMSE_BIN_LABELS = ["[0,21)", "[21,26)", "[26,31)"]


# effective-number weighting Parameters


PROCESS2_MMSE_BIN_WEIGHT_BETA = 0.99


PROCESS2_MMSE_BIN_WEIGHT_MAX = 2.0


PROCESS2_WEIGHT_EPS = 1e-8


# Mixed loss:
# alpha = 0.0 -> Normal MSE
# alpha = 1.0 -> Pure nighted MSE
# alpha = 0.3 -> Recommended Priority Tests


PROCESS2_MIXED_LOSS_ALPHA = 0.3  # 0.2\0.3\0.4


"""                         
conda activate audiojax_gpu
python lru+transformer+lstm.py
"""


FEATURE_STANDARDIZE = (
    False  # By default, False can be defrozen to see if performance can be enhanced. (The previous attempt was enhanced.)
)


INCLUDE_TIME = False


T_MAX = 1.0


# ====== Compatible with old version of the background map ======


FILE_TAG_MAP = {
    "ADReSS-IS2020": "whisper_single12_0.3_30s",
    "ADReSSo21": "whisper_single12_0.3_30s",
    "PROCESS-2": "whisper_single12_0.3_30s",
}


def _is_blank(value) -> bool:
    return value is None or str(value).strip() in ["", "None", "none", "null", "Null"]


def _parse_int_env(env_name: str, default: Optional[int]) -> Optional[int]:
    raw = os.getenv(env_name, None)
    if raw is None or _is_blank(raw):
        return default
    return int(str(raw).strip())


def _parse_int_list_env(env_name: str, default: Sequence[int]) -> List[int]:
    raw = os.getenv(env_name, None)
    if raw is None:
        return [int(x) for x in default]
    raw = str(raw).strip()
    if _is_blank(raw):
        return []
    out = []
    for part in raw.split(","):
        part = part.strip()
        if part == "":
            continue
        out.append(int(part))
    return out


def _parse_str_list_env(env_name: str, default: Sequence[str]) -> List[str]:
    raw = os.getenv(env_name, None)
    if raw is None:
        return [str(x) for x in default]
    raw = str(raw).strip()
    if _is_blank(raw):
        return []
    out = []
    for part in raw.split(","):
        part = part.strip()
        if part == "":
            continue
        out.append(str(part))
    return out


def _parse_bool_env(env_name: str, default: bool) -> bool:
    raw = os.getenv(env_name, None)
    if raw is None or _is_blank(raw):
        return bool(default)

    raw = str(raw).strip().lower()
    if raw in {"1", "true", "yes", "y", "on"}:
        return True
    if raw in {"0", "false", "no", "n", "off"}:
        return False

    raise ValueError(f"Environmental variables {env_name} Could not close temporary folder: %s {raw}")


def normalize_model_name(name: str) -> str:
    low = str(name).strip().lower()
    if low in ["lru"]:
        return "lru"
    if low in ["lstm"]:
        return "lstm"
    if low in ["transformer"]:
        return "transformer"
    raise ValueError("This script only supports lru / lstm / transformer, copy: " + str(name))


def normalize_model_name_list(names: Sequence[str]) -> List[str]:
    out = []
    seen = set()
    for x in names:
        name = normalize_model_name(x)
        if name not in seen:
            out.append(name)
            seen.add(name)
    return out


def should_run_multi_seed_for_model(model_name: str) -> bool:
    "should_run_multi_seed_for_model:Models for lru / lstm / transformer retained in this document."
    model_name = normalize_model_name(model_name)
    return bool(RUN_MULTI_SEEDS)


# ===============================================================


# =============================================


def _clean_output_selection_tag(selection_tag: str) -> str:
    """
    Cleans up output path selection tag.

    Objectives:
    - Frozen model: single12 -> single12
    - Fine-tuning model: single12_unfree1 -> single12_unfree1
    - If mistransmitted to single12_unfree1/legacy_partition, take single12_unfree1 only

    Note:
    There's no single12_unfree1 compressed to single12.
    """
    if _is_blank(selection_tag):
        return "unknown_selection"

    return str(selection_tag).strip().replace("\\", "/").split("/")[0]


def _build_lru_output_prefix(
    dataset_name: str,
    output_feature_model_tag: str,
    downstream_model_name: str,
    selection_tag: str,
) -> str:
    """
    LRU The output path is unified to:

        outputs/<dataset>/<feature_model>/<downstream_model>/<selection>

    Example:
        Frozen characteristics:
            outputs/ADReSS-IS2020/whisper_small/lru/single12

        Fine-tuning features:
            outputs/ADReSS-IS2020/whisper_small/lru/single12_unfree1

    Do not add:
        Additional protocol directory or cross-check directory
    """
    return os.path.join(
        CONFIG_OUTPUT_ROOT,
        str(dataset_name).strip(),
        str(output_feature_model_tag).strip(),
        normalize_model_name(downstream_model_name),
        _clean_output_selection_tag(selection_tag),
    )


# The parent process is a pilot grouping of each sub-process by data set, characteristics and model child processes.


DATASET_OPTION = _canonical_dataset_option(os.getenv("LRU_ACTIVE_DATASET_OPTION", DATASET_OPTION))


# child (a) The process is responsible for only one active dataset;
# The parent process retains DATASET_OPTIONS for bulk discovery of multiple data sets.


if os.getenv("LRU_BATCH_CHILD", "0") == "1":
    DATASET_OPTIONS = [str(DATASET_OPTION)]


FEAT_MODEL_NAME = os.getenv("LRU_ACTIVE_FEAT_MODEL_NAME", FEAT_MODEL_NAME)


FT_MODEL_NAME = os.getenv("LRU_ACTIVE_FT_MODEL_NAME", FT_MODEL_NAME)


FEATURE_SOURCE_MODES = _parse_str_list_env("LRU_FEATURE_SOURCE_MODES", FEATURE_SOURCE_MODES)


# ++++++++++++++++++++++++++++++++++++++++++++++++++


SINGLE_LAYERS = _parse_int_list_env("LRU_SINGLE_LAYERS", SINGLE_LAYERS)


UNFREE_LAYER_NUM = _parse_int_list_env("LRU_UNFREE_LAYER_NUM", UNFREE_LAYER_NUM)


# ++++++++++++++++++++++++++++++++++++++++++++++++++


MODEL_NAMES = normalize_model_name_list(_parse_str_list_env("LRU_MODEL_NAMES", MODEL_NAMES))


RUN_SINGLE_SEED_400 = _parse_bool_env("LRU_RUN_SINGLE_SEED_400", RUN_SINGLE_SEED_400)


RUN_MULTI_SEEDS = _parse_bool_env("LRU_RUN_MULTI_SEEDS", RUN_MULTI_SEEDS)


MULTI_SEEDS = _parse_int_list_env("LRU_MULTI_SEEDS", MULTI_SEEDS)


EVAL_OFFICIAL_TEST = False  # This entry point only runs internal-fold validation.


USE_EARLY_STOPPING = _parse_bool_env("LRU_USE_EARLY_STOPPING", USE_EARLY_STOPPING)


EARLY_STOPPING_STEPS = _parse_int_env("LRU_EARLY_STOPPING_STEPS", EARLY_STOPPING_STEPS)


ACTIVE_MODEL_NAME = os.getenv("LRU_ACTIVE_MODEL_NAME", None)


if not _is_blank(ACTIVE_MODEL_NAME):
    MODEL_NAME = normalize_model_name(ACTIVE_MODEL_NAME)
else:
    if len(MODEL_NAMES) == 0:
        raise ValueError("MODEL_NAMES At least one model name is needed for the purpose of being empty.")
    MODEL_NAME = normalize_model_name(MODEL_NAMES[0])


# child Only the current active model is retained; the parent process MODEL_NAMES can still contain more than one


if not _is_blank(ACTIVE_MODEL_NAME):
    MODEL_NAMES = [MODEL_NAME]


FEATURE_MODEL_TAG = os.getenv("LRU_ACTIVE_FEATURE_MODEL_TAG", FEATURE_MODEL_TAG)


FEATURE_SELECTION_TAG = os.getenv("LRU_ACTIVE_FEATURE_SELECTION_TAG", FEATURE_SELECTION_TAG)


FEATURE_DATA_DIR_OVERRIDE = os.getenv(
    "LRU_ACTIVE_FEATURE_DATA_DIR_OVERRIDE", FEATURE_DATA_DIR_OVERRIDE
)


FEATURE_FILE_TAG = os.getenv("LRU_ACTIVE_FEATURE_FILE_TAG", FEATURE_FILE_TAG)


OUTPUT_EXPORT_PREFIX_OVERRIDE = os.getenv(
    "LRU_ACTIVE_OUTPUT_EXPORT_PREFIX", OUTPUT_EXPORT_PREFIX_OVERRIDE
)


ACTIVE_SOURCE_MODE = os.getenv("LRU_ACTIVE_SOURCE_MODE", None)


# Synchronize these display/dividend labels


OUTPUT_MODEL_TAG = MODEL_NAME


OUTPUT_DATASET_TAG = DATASET_OPTION


OUTPUT_FEATURE_TAG = FEATURE_MODEL_TAG


OUTPUT_SELECTION_TAG = FEATURE_SELECTION_TAG


DATASET_NAME = DATASET_OPTION


FEATURE_SUBDIR = (
    os.path.join(FEATURE_MODEL_TAG, FEATURE_SELECTION_TAG)
    if not _is_blank(FEATURE_SELECTION_TAG)
    else str(FEATURE_MODEL_TAG).strip()
)


FILE_TAG = (
    str(FEATURE_FILE_TAG).strip()
    if not _is_blank(FEATURE_FILE_TAG)
    else FILE_TAG_MAP.get(DATASET_NAME, None)
)


if _is_blank(FILE_TAG):
    raise ValueError("FEATURE_FILE_TAG It's empty, and there's no bottom map found in FILE_TAG_MAP.")


print("[ACTIVE CONFIG]")


print("  DATASET_OPTION =", DATASET_OPTION)


print("  FEAT_MODEL_NAME =", FEAT_MODEL_NAME)


print("  FT_MODEL_NAME =", FT_MODEL_NAME)


print("  MODEL_NAMES =", MODEL_NAMES)


print("  ACTIVE_MODEL_NAME =", MODEL_NAME)


print("  RUN_SINGLE_SEED_400 =", RUN_SINGLE_SEED_400)


print("  RUN_MULTI_SEEDS =", RUN_MULTI_SEEDS)


print("  MULTI_SEEDS =", MULTI_SEEDS)


print("  EVAL_OFFICIAL_TEST =", EVAL_OFFICIAL_TEST)


print("  USE_EARLY_STOPPING =", USE_EARLY_STOPPING)


print("  EARLY_STOPPING_STEPS =", EARLY_STOPPING_STEPS)


print("  EARLY_STOPPING_MONITOR =", EARLY_STOPPING_MONITOR)


print("  EARLY_STOPPING_MIN_DELTA =", EARLY_STOPPING_MIN_DELTA)


print("  EARLY_STOPPING_RESTORE_BEST =", EARLY_STOPPING_RESTORE_BEST)


print("  EPOCH_SELECTION_POLICY =", EPOCH_SELECTION_POLICY)


print("  TEST_MONITOR_ONLY =", TEST_MONITOR_ONLY)


print("  FEATURE_MODEL_TAG =", FEATURE_MODEL_TAG)


print("  FEATURE_SELECTION_TAG =", FEATURE_SELECTION_TAG)


print("  ACTIVE_SOURCE_MODE =", ACTIVE_SOURCE_MODE)


print("  FEATURE_DATA_DIR_OVERRIDE =", FEATURE_DATA_DIR_OVERRIDE)


# ==============================================================================


# ++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++


GPU_ID = os.environ.get("CUDA_VISIBLE_DEVICES", "5")  # By default, five. All experiments run on GPU = 5.


if "jax" in sys.modules:
    print("[Warning that ] detected jax has been imported; if you change GPU_ID, please restart kernel.")


os.environ["CUDA_VISIBLE_DEVICES"] = str(GPU_ID)


os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")


os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.80")


os.environ.setdefault("XLA_PYTHON_CLIENT_ALLOCATOR", "platform")


print("DATASET_NAME =", DATASET_NAME)


print("ACTIVE_SOURCE_MODE =", ACTIVE_SOURCE_MODE)


print("FEATURE_MODEL_TAG =", FEATURE_MODEL_TAG)


print("FEATURE_SELECTION_TAG =", FEATURE_SELECTION_TAG)


print("FEATURE_SUBDIR =", FEATURE_SUBDIR)


print("FEATURE_DATA_DIR_OVERRIDE =", FEATURE_DATA_DIR_OVERRIDE)


print("FILE_TAG =", FILE_TAG)


print("MODEL_NAME =", MODEL_NAME)


print("MODEL_NAMES =", MODEL_NAMES)


print("RUN_SINGLE_SEED_400 =", RUN_SINGLE_SEED_400)


print("RUN_MULTI_SEEDS =", RUN_MULTI_SEEDS)


print("MULTI_SEEDS =", MULTI_SEEDS)


print("EVAL_OFFICIAL_TEST =", EVAL_OFFICIAL_TEST)


print("OUTPUT_FEATURE_TAG =", OUTPUT_FEATURE_TAG)


print("OUTPUT_SELECTION_TAG =", OUTPUT_SELECTION_TAG)


print("OUTPUT_DATASET_TAG =", OUTPUT_DATASET_TAG)


print("OUTPUT_EXPORT_PREFIX_OVERRIDE =", OUTPUT_EXPORT_PREFIX_OVERRIDE)


print("BATCH_SINGLE_LAYERS =", SINGLE_LAYERS)


print("BATCH_UNFREE_LAYER_NUM =", UNFREE_LAYER_NUM)


print("BATCH_FEATURE_SOURCE_MODES =", FEATURE_SOURCE_MODES)


print(
    "BATCH_SIZE =",
    BATCH_SIZE,
    "TARGET_EPOCHS =",
    TARGET_EPOCHS,
    "USE_FIXED_EPOCHS =",
    USE_FIXED_EPOCHS,
)


print("PRINT_STEPS =", PRINT_STEPS, "(None=auto=steps_per_epoch)")


print("USE_EARLY_STOPPING =", USE_EARLY_STOPPING)


print("EARLY_STOPPING_STEPS =", EARLY_STOPPING_STEPS)


print("EARLY_STOPPING_MONITOR =", EARLY_STOPPING_MONITOR)


print("EARLY_STOPPING_MIN_DELTA =", EARLY_STOPPING_MIN_DELTA)


print("EARLY_STOPPING_RESTORE_BEST =", EARLY_STOPPING_RESTORE_BEST)


print("EPOCH_SELECTION_POLICY =", EPOCH_SELECTION_POLICY)


print("TEST_MONITOR_ONLY =", TEST_MONITOR_ONLY)


print(
    "EPOCH_SELECTION_OBJECTIVE =",
    EPOCH_SELECTION_OBJECTIVE,
    "(monitor only; not used for checkpoint selection)",
)


print(
    "FEATURE_STANDARDIZE =", FEATURE_STANDARDIZE, "INCLUDE_TIME =", INCLUDE_TIME, "T_MAX =", T_MAX
)


# ===== 1. Path Read cell (Ref NCMMSC2021_LogNCDE.ipynb) =====


ROOT_DIR = CONFIG_ROOT_DIR


FEATURE_ROOT = CONFIG_FEATURE_ROOT


DATA_DIR = os.path.join(ROOT_DIR, "data_dir")


OUTPUT_DIR = os.path.join(ROOT_DIR, "outputs")


FEATURE_DATA_DIR = (
    str(FEATURE_DATA_DIR_OVERRIDE).strip()
    if not _is_blank(FEATURE_DATA_DIR_OVERRIDE)
    else os.path.join(FEATURE_ROOT, DATASET_NAME, FEATURE_MODEL_TAG, FEATURE_SELECTION_TAG)
)


def resolve_output_export_prefix():
    """
    Parsing the currently running output directory.

    _Other Organiser
        logncde_official_train_test
        Cross-check Directory
    """
    if not _is_blank(OUTPUT_EXPORT_PREFIX_OVERRIDE):
        return str(OUTPUT_EXPORT_PREFIX_OVERRIDE).strip()

    return _build_lru_output_prefix(
        dataset_name=OUTPUT_DATASET_TAG,
        output_feature_model_tag=OUTPUT_FEATURE_TAG,
        downstream_model_name=MODEL_NAME,
        selection_tag=OUTPUT_SELECTION_TAG,
    )


def get_output_root(dataset_tag, model_name, feature_tag, selection_tag):
    """
    Gets an output root directory for the current training run.

    Use child/context as a priority for OUTPUT_EXPORT_PREFIX.
    fallback Use the output directory of the current feature configuration as well.
    """
    output_prefix = globals().get("OUTPUT_EXPORT_PREFIX", None)

    if output_prefix is not None and str(output_prefix).strip() not in [
        "",
        "None",
        "none",
        "null",
        "Null",
    ]:
        return str(output_prefix).strip()

    return _build_lru_output_prefix(
        dataset_name=dataset_tag,
        output_feature_model_tag=feature_tag,
        downstream_model_name=model_name,
        selection_tag=selection_tag,
    )


OUTPUT_EXPORT_PREFIX = resolve_output_export_prefix()


OUTPUT_PATH = OUTPUT_EXPORT_PREFIX


print("OUTPUT_EXPORT_PREFIX =", OUTPUT_EXPORT_PREFIX)


def get_presplit_cache_dir(
    data_dir,
    dataset_name,
    feature_model_tag=None,
    feature_selection_tag=None,
    file_tag=None,
    cache_model_name=None,
):
    """Cache Directory is <data_dir>/processed/<CONFIG_PRESPLIT_CACHE_NAME>/<dataset>/
    <feature_model>/<downstream_model>/<selection>/<file_tag>.Each downstream model uses an independent cache.
    """
    cache_root_name = str(globals().get("CONFIG_PRESPLIT_CACHE_NAME", "UEA")).strip()

    parts = [
        str(data_dir).strip(),
        "processed",
        cache_root_name,
        str(dataset_name).strip(),
    ]

    if not _is_blank(feature_model_tag):
        parts.append(str(feature_model_tag).strip())

    # Downstream model names are added to the cache path, avoiding multiple models and sending and writing the same batch of pkl.
    if _is_blank(cache_model_name):
        cache_model_name = globals().get("MODEL_NAME", None)

    if not _is_blank(cache_model_name):
        parts.append(str(cache_model_name).strip())

    if not _is_blank(feature_selection_tag):
        selection_parts = (
            str(feature_selection_tag).strip().replace("\\", "/").strip("/").split("/")
        )
        parts.extend([p for p in selection_parts if str(p).strip() != ""])

    if not _is_blank(file_tag):
        parts.append(str(file_tag).strip())

    return os.path.join(*parts, f"fold{ACTIVE_FOLD_ID}")


# ===== 1. Path Read cell (Ref NCMMSC2021_LogNCDE.ipynb) =====


import os


if FEATURE_DATA_DIR_OVERRIDE is not None and str(FEATURE_DATA_DIR_OVERRIDE).strip() not in [
    "",
    "None",
    "none",
    "null",
    "Null",
]:
    FEATURE_DATA_DIR = str(FEATURE_DATA_DIR_OVERRIDE).strip()
else:
    FEATURE_DATA_DIR = os.path.join(
        FEATURE_ROOT, DATASET_NAME, FEATURE_MODEL_TAG, FEATURE_SELECTION_TAG
    )
    if not os.path.exists(FEATURE_DATA_DIR):
        FEATURE_DATA_DIR_LEGACY = os.path.join(
            FEATURE_ROOT, FEATURE_MODEL_TAG, FEATURE_SELECTION_TAG, DATASET_NAME
        )
        if os.path.exists(FEATURE_DATA_DIR_LEGACY):
            FEATURE_DATA_DIR = FEATURE_DATA_DIR_LEGACY


FEATURE_TRAIN_PATH = os.path.join(FEATURE_DATA_DIR, f"feature_{FILE_TAG}_train.pt")


FEATURE_TEST_PATH = os.path.join(FEATURE_DATA_DIR, f"feature_{FILE_TAG}_test.pt")


LABEL_TRAIN_PATH = os.path.join(FEATURE_DATA_DIR, f"labels1_{FILE_TAG}_train.pt")


LABEL_TEST_PATH = os.path.join(FEATURE_DATA_DIR, f"labels2_{FILE_TAG}_test.pt")


INDEX_TRAIN_PATH = os.path.join(FEATURE_DATA_DIR, f"indices_{FILE_TAG}_train.pt")


INDEX_TEST_PATH = os.path.join(FEATURE_DATA_DIR, f"indices_{FILE_TAG}_test.pt")


PATH_DICT = {
    "feature_train": FEATURE_TRAIN_PATH,
    "feature_test": FEATURE_TEST_PATH,
    "label_train": LABEL_TRAIN_PATH,
    "label_test": LABEL_TEST_PATH,
    "index_train": INDEX_TRAIN_PATH,
    "index_test": INDEX_TEST_PATH,
}


print("FEATURE_DATA_DIR =", FEATURE_DATA_DIR)


for k, v in PATH_DICT.items():
    print(f"[{k}] {v} | exists={os.path.exists(v)}")


print("[protocol] official_train Full-scale training; official_test monitoring and reporting only, not participating in model selection or early stopping.")


print("[protocol] val_* reports this fold\'s validation set.")


# ===== 2. Basic Import Module =====


import sys


import time


import pickle


from datetime import datetime


import copy


import json


import numpy as np


import pandas as pd


import matplotlib.pyplot as plt


import jax


import jax.numpy as jnp


import jax.random as jr


import equinox as eqx


import optax


from sklearn.metrics import r2_score


import torch


os.chdir(ROOT_DIR)


if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)


print("cwd =", os.getcwd())


print("JAX devices =", jax.devices())


# ===== 4. Execute data conversion (building directly from.pt presplit pkl, MMSE regression) =====


import os


import json


import pickle


import numpy as np


import torch


def _save_pkl(obj, path):
    """Save the object to pkl."""
    with open(path, "wb") as f:
        pickle.dump(obj, f)


# ===================================================


# Only a few data sets that will be used in the current LRU script will be kept here.


DATASET_AUDIO_DIRS = {
    "PROCESS-2": {
        "train_cc": "/home/user/Downloads/PROCESS-2/train/cc",
        "train_cd": "/home/user/Downloads/PROCESS-2/train/cd",
        "test_cc": "/home/user/Downloads/PROCESS-2/test/cc",
        "test_cd": "/home/user/Downloads/PROCESS-2/test/cd",
    },
    "ADReSS-IS2020": {
        "train_cc": "/home/user/Downloads/dementiabank/ADReSS-IS2020-data/train/Full_wave_enhanced_audio/cc",
        "train_cd": "/home/user/Downloads/dementiabank/ADReSS-IS2020-data/train/Full_wave_enhanced_audio/cd",
        "test_cc": "/home/user/Downloads/dementiabank/ADReSS-IS2020-data/test/Full_wave_enhanced_cc_audio",
        "test_cd": "/home/user/Downloads/dementiabank/ADReSS-IS2020-data/test/Full_wave_enhanced_cd_audio",
    },
    "ADReSSo21": {
        "train_cc": "/home/user/Downloads/dementiabank/ADReSSo21/diagnosis/train/audio/cn",
        "train_cd": "/home/user/Downloads/dementiabank/ADReSSo21/diagnosis/train/audio/ad",
        "test_cc": "/home/user/Downloads/dementiabank/ADReSSo21/diagnosis/test-dist/Control",
        "test_cd": "/home/user/Downloads/dementiabank/ADReSSo21/diagnosis/test-dist/ProbableAD",
    },
    "Pitt": {
        "train_cc": "/home/user/Downloads/dementiabank/Pitt_new/norm/train_test_split/train/cc_enhence",
        "train_cd": "/home/user/Downloads/dementiabank/Pitt_new/norm/train_test_split/train/cd_enhence",
        "test_cc": "/home/user/Downloads/dementiabank/Pitt_new/norm/train_test_split/test/cc_enhence",
        "test_cd": "/home/user/Downloads/dementiabank/Pitt_new/norm/train_test_split/test/cd_enhence",
    },
    "ADReSS_m": {
        "train_cc": "/home/user/Downloads/dementiabank/ADReSS-M/train1/train_wav/HC",
        "train_cd": "/home/user/Downloads/dementiabank/ADReSS-M/train1/train_wav/AD",
        "test_cc": "/home/user/Downloads/dementiabank/ADReSS-M/train1/test-gr/HC",
        "test_cd": "/home/user/Downloads/dementiabank/ADReSS-M/train1/test-gr/AD",
    },
}


# +++++++++++++++++==============================================
# ==============================================


def load_inputs(work, dataset, fold_id, feature_path, label_path, index_path):
    cohort, fold = read_fold(Path(work), dataset, fold_id)
    metadata_path = Path(feature_path).parent / "feature_meta.json"
    metadata = read_json(metadata_path)
    if (metadata["cohort_id"] != cohort["cohort_id"] or metadata["dataset"] != dataset
            or metadata["scope"] != "official_training_cv_cohort"):
        raise ValueError(f"Feature data does not match the requested CV cohort: {metadata_path}")
    if metadata["method"] == "cpft":
        if metadata["fold"] != fold_id or metadata["fold_id"] != fingerprint(fold):
            raise ValueError(f"The CPFT feature checkpoint belongs to a different fold: {metadata_path}")
    elif metadata["method"] != "frozen" or metadata["fold"] is not None:
        raise ValueError(f"Invalid frozen feature provenance: {metadata_path}")

    features = torch.load(feature_path, map_location="cpu", weights_only=True).numpy().astype(np.float32, copy=False)
    labels = torch.load(label_path, map_location="cpu", weights_only=True).numpy().astype(np.float32, copy=False)
    indices = torch.load(index_path, map_location="cpu", weights_only=True).numpy()
    if features.ndim != 3 or labels.ndim != 1 or indices.ndim != 2 or indices.shape[1] != 2:
        raise ValueError("Expected a feature tensor [segment,time,feature], one MMSE per segment and [audio_id,segment_id].")
    if not (len(features) == len(labels) == len(indices)) or not np.issubdtype(indices.dtype, np.integer):
        raise ValueError("Segment feature, label and index arrays are inconsistent.")
    if metadata["n_segments"] != len(indices):
        raise ValueError("Feature file differs from its segment count metadata.")
    if len({tuple(pair) for pair in indices.tolist()}) != len(indices):
        raise ValueError("Duplicate recording/segment index in feature data.")

    ids = indices[:, 0]
    by_id = {row["audio_id"]: row["target_mmse"] for row in cohort["entries"]}
    if set(ids.tolist()) != by_id.keys():
        raise ValueError("The feature file is missing CV recordings or contains extra ones.")
    expected = np.asarray([by_id[audio_id] for audio_id in ids], dtype=np.float32)
    if not np.allclose(labels, expected, rtol=0, atol=1e-6):
        raise ValueError("Feature labels do not match the CV manifest.")
    train_mask = np.isin(ids, fold["train_audio_ids"])
    val_mask = np.isin(ids, fold["val_audio_ids"])
    if np.any(train_mask & val_mask) or not np.all(train_mask | val_mask):
        raise ValueError("Segment-to-fold assignment is inconsistent.")
    return (
        (features[train_mask], labels[train_mask], indices[train_mask]),
        (features[val_mask], labels[val_mask], indices[val_mask]),
        (features[:0], labels[:0], indices[:0]),
    )


def convert_stage1_pt_to_mmse_presplit_pkl(
    dataset_name, data_dir, feature_train_path, label_train_path, index_train_path, seed=400,
):
    """Split the CV cohort by recording before target normalization or training."""
    train, val, test = load_inputs(
        CONFIG_ROOT_DIR, dataset_name, ACTIVE_FOLD_ID,
        feature_train_path, label_train_path, index_train_path,
    )
    X_train, y_train, idx_train = train
    X_val, y_val, idx_val = val
    X_test, y_test, idx_test = test
    ds_dir = get_presplit_cache_dir(
        data_dir=data_dir,
        dataset_name=dataset_name,
        feature_model_tag=globals().get("FEATURE_MODEL_TAG", None),
        feature_selection_tag=globals().get("FEATURE_SELECTION_TAG", None),
        file_tag=globals().get("FILE_TAG", None),
    )
    os.makedirs(ds_dir, exist_ok=True)

    print("[presplit_cache_dir]", ds_dir)

    # ========= 7) Save as presplit pkl =========
    _save_pkl(X_train.astype(np.float32), os.path.join(ds_dir, "X_train.pkl"))
    _save_pkl(X_val.astype(np.float32), os.path.join(ds_dir, "X_val.pkl"))
    _save_pkl(X_test.astype(np.float32), os.path.join(ds_dir, "X_test.pkl"))

    _save_pkl(y_train.astype(np.float32).reshape(-1), os.path.join(ds_dir, "y_train.pkl"))
    _save_pkl(y_val.astype(np.float32).reshape(-1), os.path.join(ds_dir, "y_val.pkl"))
    _save_pkl(y_test.astype(np.float32).reshape(-1), os.path.join(ds_dir, "y_test.pkl"))

    _save_pkl(idx_train[:, 0].astype(np.int64), os.path.join(ds_dir, "idx_train.pkl"))
    _save_pkl(idx_val[:, 0].astype(np.int64), os.path.join(ds_dir, "idx_val.pkl"))
    _save_pkl(idx_test[:, 0].astype(np.int64), os.path.join(ds_dir, "idx_test.pkl"))

    _save_pkl(idx_train.astype(np.int64), os.path.join(ds_dir, "pairidx_train.pkl"))
    _save_pkl(idx_val.astype(np.int64), os.path.join(ds_dir, "pairidx_val.pkl"))
    _save_pkl(idx_test.astype(np.int64), os.path.join(ds_dir, "pairidx_test.pkl"))

    # ========= 8) Save Summary =========

    summary = {
        "dataset_name": dataset_name,
        "task": "mmse_regression",
        "source": "five_fold_cv",
        "fold": ACTIVE_FOLD_ID,
        "split_protocol": "cv_fold_train_val_train_loss_stop_last_epoch",
        "train_semantics": "fold_train",
        "val_semantics": "fold_validation",
        "test_semantics": "not_loaded",
        "feature_train_path": feature_train_path,
        "label_train_path": label_train_path,
        "index_train_path": index_train_path,
        "seed": int(seed),
        "epoch_selection_policy": str(globals().get("EPOCH_SELECTION_POLICY", "")),
        "test_monitor_only": bool(globals().get("TEST_MONITOR_ONLY", True)),
        "test_monitor_used_for_selection": 0,
        "early_stopping_monitor": str(globals().get("EARLY_STOPPING_MONITOR", "train_loss")),
        "early_stopping_steps": int(globals().get("EARLY_STOPPING_STEPS", 3)),
        "early_stopping_restore_best": bool(globals().get("EARLY_STOPPING_RESTORE_BEST", False)),
        "note": (
            "Five-fold cross-validation. "
            "Fold validation is used for monitoring and reporting. "
            "Validation does not control the reported epoch. "
            "Early stopping uses fold-training loss; "
            "the reported model is the last model at training stop."
        ),
        "output_dir": ds_dir,
        "shapes": {
            "X_train": list(X_train.shape),
            "X_val": list(X_val.shape),
            "X_test": list(X_test.shape),
            "y_train": list(y_train.reshape(-1).shape),
            "y_val": list(y_val.reshape(-1).shape),
            "y_test": list(y_test.reshape(-1).shape),
            "idx_train_audio": list(idx_train[:, 0].reshape(-1).shape),
            "idx_val_audio": list(idx_val[:, 0].reshape(-1).shape),
            "idx_test_audio": list(idx_test[:, 0].reshape(-1).shape),
        },
        "audio_counts": {
            "train_audio": int(len(np.unique(idx_train[:, 0]))),
            "val_audio": int(len(np.unique(idx_val[:, 0]))),
            "test_audio": int(len(np.unique(idx_test[:, 0]))),
        },
        "segment_counts": {
            "train_segments": int(len(idx_train)),
            "val_segments": int(len(idx_val)),
            "test_segments": int(len(idx_test)),
        },
        "target_stats": {
            "train_min": float(np.min(y_train)),
            "train_max": float(np.max(y_train)),
            "train_mean": float(np.mean(y_train)),
            "train_std": float(np.std(y_train)),
            "val_min": float(np.min(y_val)),
            "val_max": float(np.max(y_val)),
            "val_mean": float(np.mean(y_val)),
            "val_std": float(np.std(y_val)),
        },
    }

    summary_path = os.path.join(ds_dir, "stage1_pt_to_mmse_presplit_summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    return summary


# ========================================
# ===== Execute conversion =====


convert_info = convert_stage1_pt_to_mmse_presplit_pkl(
    dataset_name=DATASET_NAME,
    data_dir=DATA_DIR,
    feature_train_path=FEATURE_TRAIN_PATH,
    label_train_path=LABEL_TRAIN_PATH,
    index_train_path=INDEX_TRAIN_PATH,
    seed=RANDOM_SEED,
)


print(json.dumps(convert_info, ensure_ascii=False, indent=2))


print("\n[OK] MMSE regression presplit pkl has been generated directly from.pt at audio_cut_jax.")


print("[NEXT] Caches will continue to be carried out and training and evaluation carried out.")


# ===== 5A. Characteristic standardization (reference preprocess_data to NCMMSC2021_LogNCDE.ipynb) =====
# Defines the characteristic standardization function (the formula and dimension of the strict re-entry reference achieved).


def preprocess_data(features):
    """Each sample is standardized along time dimensions, resulting in a zero-average and unit variation of sequence characteristics."""
    # Calculates the mean value of each sample on the time dimension (axis=1), maintaining the dimension for easy broadcasting.
    mean = features.mean(axis=1, keepdims=True)
    # Calculate the standard deviation of each sample at the time dimension (axis=1) and keep the dimension easy to broadcast.
    std = features.std(axis=1, keepdims=True)
    # Standardize by formula and add 1e-8 to prevent the elimination of zero.
    standardized_features = (features - mean) / (std + 1e-8)
    print(mean)
    print(std)
    # Returns the standardized feature.
    return standardized_features


# Prints a standardized strategy note.


print("preprocess_data Ready: press axis=1 to do (x-mean)/(std+1e-8)")


# ===== 5. Build Dataset (MMSE regression version, add train-only y standardization) =====


from types import SimpleNamespace


from .dataloaders import Dataloader


os.makedirs(os.path.join(DATA_DIR, "processed", "toy"), exist_ok=True)


os.makedirs(os.path.join(DATA_DIR, "processed", "PPG"), exist_ok=True)


os.makedirs(
    os.path.join(
        DATA_DIR,
        "processed",
        str(globals().get("CONFIG_PRESPLIT_CACHE_NAME", "UEA")).strip(),
    ),
    exist_ok=True,
)


# ===== Target standardized configuration =====


if "TARGET_STANDARDIZE" not in globals():
    TARGET_STANDARDIZE = True


if "TARGET_STANDARDIZE_EPS" not in globals():
    TARGET_STANDARDIZE_EPS = 1e-6


ACTIVE_TARGET_NORMALIZER = None


def ensure_regression_targets(y):
    """Form a regression label of any shape into a float32 array."""
    y_np = np.asarray(y, dtype=np.float32)
    if y_np.ndim == 0:
        y_np = y_np.reshape(1)
    if y_np.ndim > 1:
        if y_np.shape[-1] == 1:
            y_np = y_np.reshape(-1)
        else:
            raise ValueError(f"The regression label should be 1 dimension or last dimension 1 and currently shape={y_np.shape}")
    return y_np.astype(np.float32)


def fit_target_normalizer_train_only(y_train, eps=1e-6):
    """Only labeling standardizer based on train."""
    y_train = ensure_regression_targets(y_train)
    mean = float(np.mean(y_train))
    std = float(np.std(y_train))
    std = max(std, float(eps))
    return {
        "enabled": True,
        "mean": mean,
        "std": std,
        "eps": float(eps),
    }


def normalize_targets(y, normalizer):
    """Press train-only normalizer to standardize."""
    y = ensure_regression_targets(y)
    if normalizer is None or not bool(normalizer.get("enabled", False)):
        return y.astype(np.float32)
    mean = float(normalizer["mean"])
    std = float(normalizer["std"])
    return ((y - mean) / std).astype(np.float32)


def denormalize_targets(y, normalizer=None):
    """Reverse the prediction/labelling of standardized space back to the original MMSE."""
    y = np.asarray(y, dtype=np.float32).reshape(-1)
    if normalizer is None:
        normalizer = globals().get("ACTIVE_TARGET_NORMALIZER", None)
    if normalizer is None or not bool(normalizer.get("enabled", False)):
        return y.astype(np.float32)
    mean = float(normalizer["mean"])
    std = float(normalizer["std"])
    return (y * std + mean).astype(np.float32)


def summarize_target_distribution(labels, split_name, normalizer=None, already_normalized=False):
    """
    Prints the tab distribution.
    already_normalized=False: Print directly on the original MMSE
    already_normalized=True : Prints both standardized space and counter-standardized summaries of original MMSE
    """
    y = ensure_regression_targets(labels)
    if y.size == 0:
        return

    if already_normalized:
        y_norm = y
        y_raw = denormalize_targets(y_norm, normalizer)
        print(
            f"{split_name} normalized_target_count={len(y_norm)} "
            f"min={float(np.min(y_norm)):.4f} max={float(np.max(y_norm)):.4f} "
            f"mean={float(np.mean(y_norm)):.4f} std={float(np.std(y_norm)):.4f}"
        )
        print(
            f"{split_name} raw_target_count={len(y_raw)} "
            f"min={float(np.min(y_raw)):.4f} max={float(np.max(y_raw)):.4f} "
            f"mean={float(np.mean(y_raw)):.4f} std={float(np.std(y_raw)):.4f}"
        )
    else:
        print(
            f"{split_name} raw_target_count={len(y)} "
            f"min={float(np.min(y)):.4f} max={float(np.max(y)):.4f} "
            f"mean={float(np.mean(y)):.4f} std={float(np.std(y)):.4f}"
        )


def _is_process2_dataset(dataset_name=None) -> bool:
    """
    Current PROCESS-2 dedicated judgement.
    Enable MMSE-bin weighted loss only on PROCESS-2.
    """
    if dataset_name is None:
        dataset_name = globals().get("DATASET_NAME", globals().get("DATASET_OPTION", ""))
    return str(dataset_name).strip().lower() == "process-2"


def assign_process2_merged_mmse_bin(mmse_value) -> str:
    """
    PROCESS-2 Specialized merge MMSE bin:
        [0,21), [21,26), [26,31)

    Note:
    - train [0,11) no samples, [11,16) very few samples;
      Training weights are therefore not used in the original 5 brackets and are replaced by the merged 3 brackets.
    """
    val = float(mmse_value)

    if 0.0 <= val < 21.0:
        return "[0,21)"
    if 21.0 <= val < 26.0:
        return "[21,26)"
    if 26.0 <= val < 31.0:
        return "[26,31)"

    return "out_of_range"


def compute_effective_number_bin_weights(bin_counts, beta=0.99, max_weight=4.0):
    """
    Calculated on the basis of the quantity of audio per MMSE bin effective-number weight.

    bin_counts:
        {"[0,21)": 9, "[21,26)": 28, "[26,31)": 100}

    Return:
        Every bin audio-level weight.
    """
    beta = float(beta)
    max_weight = float(max_weight)

    raw_weights = {}
    for bin_name, n in bin_counts.items():
        n = int(n)
        if n <= 0:
            continue

        effective_num = 1.0 - (beta**n)
        w = (1.0 - beta) / max(effective_num, float(PROCESS2_WEIGHT_EPS))
        raw_weights[bin_name] = float(w)

    total_audio = sum(int(v) for v in bin_counts.values() if int(v) > 0)
    if total_audio <= 0 or len(raw_weights) == 0:
        return {k: 1.0 for k in bin_counts.keys()}

    weighted_sum = 0.0
    for bin_name, w in raw_weights.items():
        weighted_sum += float(bin_counts[bin_name]) * float(w)

    mean_weight = weighted_sum / max(float(total_audio), float(PROCESS2_WEIGHT_EPS))

    bin_weights = {}
    for bin_name in bin_counts.keys():
        if bin_name not in raw_weights:
            bin_weights[bin_name] = 0.0
            continue

        w = float(raw_weights[bin_name]) / max(float(mean_weight), float(PROCESS2_WEIGHT_EPS))
        w = min(w, max_weight)
        bin_weights[bin_name] = float(w)

    return bin_weights


def build_process2_segment_weights(y_train_raw, idx_train_audio, beta=0.99, max_weight=4.0):
    """
    PROCESS-2 Specialized for segment weight.

    Logical:
    1) First, on the basis of audio, MMSE bin;
    2) At bin audio-level effective-number weight;
    3) The number of segment weights per segment = audio_bin_weight / current audio;
    4) The average weight of the final re-allocation to segment would be approximately 1, stabilizing the loss numerical scale.

    Parameters:
        y_train_raw:
            train segment Original MMSE Label, shape [N]
        idx_train_audio:
            train segment Corresponding to audio id, shape [N]
            From presplit cache idx_train.pkl

    Return:
        segment_weights:
            shape [N],Every loss weight on train segment
        info:
            Statistical information for printing and preservation
    """
    y_raw = ensure_regression_targets(y_train_raw).astype(np.float32)
    audio_ids = np.asarray(idx_train_audio).astype(np.int64).reshape(-1)

    if len(y_raw) != len(audio_ids):
        raise ValueError(
            "[PROCESS-2 weight] y_train_raw Inconsistent with idx_train_audio length:"
            f"len(y_train_raw)={len(y_raw)}, len(idx_train_audio)={len(audio_ids)}"
        )

    unique_audio_ids = sorted(set(audio_ids.tolist()))

    audio_mmse = {}
    audio_num_segments = {}

    for aid in unique_audio_ids:
        mask = audio_ids == int(aid)
        audio_mmse[int(aid)] = float(y_raw[mask][0])
        audio_num_segments[int(aid)] = int(mask.sum())

    bin_counts = {label: 0 for label in PROCESS2_MMSE_BIN_LABELS}
    out_of_range_count = 0

    audio_bin = {}
    for aid in unique_audio_ids:
        b = assign_process2_merged_mmse_bin(audio_mmse[int(aid)])
        audio_bin[int(aid)] = b

        if b in bin_counts:
            bin_counts[b] += 1
        else:
            out_of_range_count += 1

    bin_weights = compute_effective_number_bin_weights(
        bin_counts=bin_counts,
        beta=beta,
        max_weight=max_weight,
    )

    segment_weights = np.zeros(len(y_raw), dtype=np.float32)

    for i, aid in enumerate(audio_ids):
        aid = int(aid)
        b = audio_bin[aid]

        if b in bin_weights and float(bin_weights[b]) > 0:
            audio_weight = float(bin_weights[b])
        else:
            audio_weight = 1.0

        n_seg = max(int(audio_num_segments[aid]), 1)
        segment_weights[i] = float(audio_weight) / float(n_seg)

    # Normalize to segment average weight approximately 1
    segment_weights = segment_weights / max(
        float(segment_weights.mean()), float(PROCESS2_WEIGHT_EPS)
    )
    segment_weights = segment_weights.astype(np.float32)

    info = {
        "enabled": True,
        "method": "process2_merged_mmse_bin_effective_number_audio_level",
        "bin_edges": [float(x) for x in PROCESS2_MMSE_BIN_EDGES],
        "bin_labels": list(PROCESS2_MMSE_BIN_LABELS),
        "beta": float(beta),
        "max_weight": float(max_weight),
        "bin_counts_audio": {str(k): int(v) for k, v in bin_counts.items()},
        "bin_weights_audio": {str(k): float(v) for k, v in bin_weights.items()},
        "out_of_range_audio_count": int(out_of_range_count),
        "num_train_segments": int(len(y_raw)),
        "num_train_audio": int(len(unique_audio_ids)),
        "segment_weight_min": float(np.min(segment_weights)),
        "segment_weight_max": float(np.max(segment_weights)),
        "segment_weight_mean": float(np.mean(segment_weights)),
        "segment_weight_std": float(np.std(segment_weights)),
    }

    return segment_weights, info


def pack_regression_target_with_weight(y_target, segment_weights):
    """
    Pack training targets to [target, weight].
    - Column 0: The original regression label, possibly standardized y
    - Column 1: loss weight

    val/test No need to pack. Keep a dimensional tag.
    """
    y_target = ensure_regression_targets(y_target).astype(np.float32)
    segment_weights = np.asarray(segment_weights, dtype=np.float32).reshape(-1)

    if len(y_target) != len(segment_weights):
        raise ValueError(
            "y_target Inconsistent with segment_weights length:" f"{len(y_target)} != {len(segment_weights)}"
        )

    return np.stack([y_target, segment_weights], axis=1).astype(np.float32)


def compute_process2_audio_bin_metrics(y_true_audio, y_pred_audio):
    """
    PROCESS-2 Indicators specific to audio-level per-bin / macro-bin.
    Enter the original MMSE space.
    """
    y_true_audio = np.asarray(y_true_audio, dtype=np.float32).reshape(-1)
    y_pred_audio = np.asarray(y_pred_audio, dtype=np.float32).reshape(-1)

    rows = []
    rmse_values = []
    mae_values = []

    for bin_label in PROCESS2_MMSE_BIN_LABELS:
        left = float(bin_label.split(",")[0].replace("[", ""))
        right = float(bin_label.split(",")[1].replace(")", ""))
        mask = (y_true_audio >= left) & (y_true_audio < right)

        if int(mask.sum()) == 0:
            row = {
                "mmse_bin": bin_label,
                "count": 0,
                "rmse": float("nan"),
                "mae": float("nan"),
            }
        else:
            yt = y_true_audio[mask]
            yp = y_pred_audio[mask]
            rmse = float(np.sqrt(np.mean((yp - yt) ** 2)))
            mae = float(np.mean(np.abs(yp - yt)))
            row = {
                "mmse_bin": bin_label,
                "count": int(mask.sum()),
                "rmse": rmse,
                "mae": mae,
            }
            rmse_values.append(rmse)
            mae_values.append(mae)

        rows.append(row)

    macro = {
        "macro_bin_rmse": float(np.mean(rmse_values)) if len(rmse_values) > 0 else float("nan"),
        "macro_bin_mae": float(np.mean(mae_values)) if len(mae_values) > 0 else float("nan"),
        "macro_bin_nonempty_count": int(len(rmse_values)),
    }

    return {
        "per_bin": rows,
        "macro": macro,
    }


def build_raw_dataset(dataset_name, include_time=False, T=1.0, seed=400):
    """
    Read train/val/test features and labels from presplit pkl and build dataset.
    Key changes:
    1) train-only y Standardization
    2) dataset Save target_normalizer
    3) Global ACTIVE_TARGET_NORMALIZER synchronized update for follow-up evaluation counter-standardisation
    """
    global ACTIVE_TARGET_NORMALIZER

    ds_dir = get_presplit_cache_dir(
        data_dir=DATA_DIR,
        dataset_name=dataset_name,
        feature_model_tag=FEATURE_MODEL_TAG,
        feature_selection_tag=FEATURE_SELECTION_TAG,
        file_tag=FILE_TAG,
    )
    if not os.path.exists(ds_dir):
        raise FileNotFoundError(
            f"No presplit cache directory found: {ds_dir}\n"
            f"Please confirm that convert_stage1_pt_to_mmse_presplit_pkl has been successfully implemented."
        )

    print("[build_raw_dataset] ds_dir =", ds_dir)
    # ========================================
    with open(os.path.join(ds_dir, "X_train.pkl"), "rb") as f:
        X_train = pickle.load(f)
    with open(os.path.join(ds_dir, "X_val.pkl"), "rb") as f:
        X_val = pickle.load(f)
    with open(os.path.join(ds_dir, "X_test.pkl"), "rb") as f:
        X_test = pickle.load(f)

    with open(os.path.join(ds_dir, "y_train.pkl"), "rb") as f:
        y_train_raw = pickle.load(f)
    with open(os.path.join(ds_dir, "y_val.pkl"), "rb") as f:
        y_val_raw = pickle.load(f)
    with open(os.path.join(ds_dir, "y_test.pkl"), "rb") as f:
        y_test_raw = pickle.load(f)

    X_train = np.asarray(X_train, dtype=np.float32)
    X_val = np.asarray(X_val, dtype=np.float32)
    X_test = np.asarray(X_test, dtype=np.float32)

    y_train_raw = ensure_regression_targets(y_train_raw)
    y_val_raw = ensure_regression_targets(y_val_raw)
    y_test_raw = np.asarray(y_test_raw, dtype=np.float32).reshape(-1)

    if FEATURE_STANDARDIZE:
        X_train = preprocess_data(X_train)
        X_val = preprocess_data(X_val)
        X_test = preprocess_data(X_test)

    if TARGET_STANDARDIZE:
        target_normalizer = fit_target_normalizer_train_only(
            y_train_raw,
            eps=TARGET_STANDARDIZE_EPS,
        )
        y_train = normalize_targets(y_train_raw, target_normalizer)
        y_val = normalize_targets(y_val_raw, target_normalizer)
        y_test = y_test_raw
    else:
        target_normalizer = {
            "enabled": False,
            "mean": 0.0,
            "std": 1.0,
            "eps": float(TARGET_STANDARDIZE_EPS),
        }
        y_train = y_train_raw.astype(np.float32)
        y_val = y_val_raw.astype(np.float32)
        y_test = y_test_raw.astype(np.float32)

    if include_time:
        seq_len = int(X_train.shape[1])
        t = (float(T) / float(seq_len)) * np.arange(seq_len, dtype=np.float32)

        ts_train = np.repeat(t[None, :], X_train.shape[0], axis=0)
        ts_val = np.repeat(t[None, :], X_val.shape[0], axis=0)
        ts_test = np.repeat(t[None, :], X_test.shape[0], axis=0)

        X_train = np.concatenate([ts_train[:, :, None], X_train], axis=2)
        X_val = np.concatenate([ts_val[:, :, None], X_val], axis=2)
        X_test = np.concatenate([ts_test[:, :, None], X_test], axis=2)

    # ===================== PROCESS-2 Earmarked: Constructed train segment weights =====================
    train_segment_weights = np.ones(len(y_train), dtype=np.float32)
    process2_weight_info = {
        "enabled": False,
        "reason": "not_PROCESS-2_or_disabled",
    }

    y_train_for_loader = y_train.astype(np.float32)

    if bool(USE_PROCESS2_MMSE_BIN_WEIGHT) and _is_process2_dataset(dataset_name):
        idx_train_pkl_path = os.path.join(ds_dir, "idx_train.pkl")
        if not os.path.exists(idx_train_pkl_path):
            raise FileNotFoundError(
                "[PROCESS-2 weight] idx_train.pkl is required to amend segment weights by audio_id,"
                f"However, not found: {idx_train_pkl_path}"
            )

        with open(idx_train_pkl_path, "rb") as f:
            idx_train_audio = pickle.load(f)

        train_segment_weights, process2_weight_info = build_process2_segment_weights(
            y_train_raw=y_train_raw,
            idx_train_audio=idx_train_audio,
            beta=float(PROCESS2_MMSE_BIN_WEIGHT_BETA),
            max_weight=float(PROCESS2_MMSE_BIN_WEIGHT_MAX),
        )

        # Training loader with [target, weight]; target remains standardized with y_train.
        y_train_for_loader = pack_regression_target_with_weight(
            y_target=y_train,
            segment_weights=train_segment_weights,
        )

        print("[PROCESS-2 weight] enabled")
        print("[PROCESS-2 weight] bin_counts_audio =", process2_weight_info["bin_counts_audio"])
        print("[PROCESS-2 weight] bin_weights_audio =", process2_weight_info["bin_weights_audio"])
        print(
            "[PROCESS-2 weight] segment_weight "
            f"min={process2_weight_info['segment_weight_min']:.6f} "
            f"max={process2_weight_info['segment_weight_max']:.6f} "
            f"mean={process2_weight_info['segment_weight_mean']:.6f} "
            f"std={process2_weight_info['segment_weight_std']:.6f}"
        )

        process2_weight_json = os.path.join(ds_dir, "process2_mmse_bin_weight_info.json")
        with open(process2_weight_json, "w", encoding="utf-8") as f:
            json.dump(process2_weight_info, f, ensure_ascii=False, indent=2)
        print("[PROCESS-2 weight] saved:", process2_weight_json)

    raw_dataloaders = {
        "train": Dataloader(X_train, y_train_for_loader, inmemory=False),
        "val": Dataloader(X_val, y_val, inmemory=False),
        "test": Dataloader(X_test, y_test, inmemory=False),
    }

    data_dim = int(X_train.shape[-1])
    label_dim = 1

    dataset = SimpleNamespace(
        name=dataset_name,
        raw_dataloaders=raw_dataloaders,
        data_dim=data_dim,
        label_dim=label_dim,
        target_normalizer=target_normalizer,
        raw_targets={
            "train": y_train_raw,
            "val": y_val_raw,
            "test": y_test_raw,
        },
        normalized_targets={
            "train": y_train,
            "val": y_val,
            "test": y_test,
        },
        train_segment_weights=train_segment_weights,
        process2_weight_info=process2_weight_info,
    )

    ACTIVE_TARGET_NORMALIZER = target_normalizer
    return dataset


dataset = build_raw_dataset(DATASET_NAME, include_time=INCLUDE_TIME, T=T_MAX, seed=RANDOM_SEED)


print("data_dim =", dataset.data_dim)


print("label_dim =", dataset.label_dim)


print("train size =", dataset.raw_dataloaders["train"].size)


print("val size =", dataset.raw_dataloaders["val"].size)


print("test size =", dataset.raw_dataloaders["test"].size)


print("FEATURE_STANDARDIZE =", FEATURE_STANDARDIZE)


print("TARGET_STANDARDIZE  =", TARGET_STANDARDIZE)


print("target_normalizer   =", dataset.target_normalizer)


print("\n[Raw MMSE distribution]")


summarize_target_distribution(dataset.raw_targets["train"], "train", already_normalized=False)


summarize_target_distribution(dataset.raw_targets["val"], "val", already_normalized=False)


print("\n[Normalized target distribution]")


summarize_target_distribution(
    dataset.normalized_targets["train"],
    "train",
    normalizer=dataset.target_normalizer,
    already_normalized=True,
)


summarize_target_distribution(
    dataset.normalized_targets["val"],
    "val",
    normalizer=dataset.target_normalizer,
    already_normalized=True,
)


summarize_target_distribution(
    dataset.normalized_targets["test"],
    "test",
    normalizer=dataset.target_normalizer,
    already_normalized=True,
)


import copy


from models.LRU import LRU


# =========================
# Read Header Configuration
# =========================


READOUT_POOL = "mean"


"""

"""


DEFAULT_MODEL_CONFIG = {
    "lru": {
        "num_blocks": 2,
        "hidden_dim": 128,
        "ssm_dim": 64,
        "repr_dim": 128,
        "mlp_hidden_dim": 128,
        "pool": READOUT_POOL,
    },
    "transformer": {
        "d_model": 128,
        "num_layers": 2,
        "num_heads": 4,
        "ff_dim": 128,
        "dropout": 0.0,
        "repr_dim": 128,
        "mlp_hidden_dim": 128,
        "pool": READOUT_POOL,
    },
    "lstm": {
        "num_layers": 2,
        "hidden_dim": 128,
        "repr_dim": 128,
        "mlp_hidden_dim": 128,
        "pool": READOUT_POOL,
        "bidirectional": False,
    },
}


# +++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++
# =========================
# =========================


def _json_safe_value(obj):
    """
    Converts objects like Python/ NumPy/ Path to a json securely saved format.
    """
    if obj is None:
        return None

    if isinstance(obj, (str, bool, int)):
        return obj

    if isinstance(obj, float):
        try:
            return float(obj) if np.isfinite(obj) else None
        except Exception:
            return None

    if isinstance(obj, (np.integer,)):
        return int(obj)

    if isinstance(obj, (np.floating,)):
        val = float(obj)
        return val if np.isfinite(val) else None

    if isinstance(obj, (np.ndarray,)):
        return _json_safe_value(obj.tolist())

    if isinstance(obj, Path):
        return str(obj)

    if isinstance(obj, dict):
        return {str(k): _json_safe_value(v) for k, v in obj.items()}

    if isinstance(obj, (list, tuple, set)):
        return [_json_safe_value(x) for x in list(obj)]

    return str(obj)


def _build_training_config_dir():
    """Returns the training configuration save directory for the current model and feature selection."""
    output_prefix = globals().get("OUTPUT_EXPORT_PREFIX", None)

    if output_prefix is not None and str(output_prefix).strip() not in [
        "",
        "None",
        "none",
        "null",
        "Null",
    ]:
        return str(output_prefix).strip()

    return _build_lru_output_prefix(
        dataset_name=OUTPUT_DATASET_TAG,
        output_feature_model_tag=OUTPUT_FEATURE_TAG,
        downstream_model_name=MODEL_NAME,
        selection_tag=OUTPUT_SELECTION_TAG,
    )


def build_training_config_snapshot(extra_info=None):
    """Summarize current data sets, models, feature selection and practical training protocols to generate training configurations."""
    model_name = normalize_model_name(MODEL_NAME)
    active_model_config = copy.deepcopy(DEFAULT_MODEL_CONFIG[model_name])
    sklearn_baseline_config = {}
    dataset_info = {}
    dataset_obj = globals().get("dataset", None)
    if dataset_obj is not None:
        try:
            dataset_info = {
                "data_dim": int(dataset_obj.data_dim),
                "label_dim": int(dataset_obj.label_dim),
                "train_size_segments": int(dataset_obj.raw_dataloaders["train"].size),
                "val_size_segments": int(dataset_obj.raw_dataloaders["val"].size),
                "test_size_segments": int(dataset_obj.raw_dataloaders["test"].size),
                "target_normalizer": dataset_obj.target_normalizer,
            }
        except Exception as e:
            dataset_info = {"warning": f"dataset Can not open message {repr(e)}"}
    feature_paths = {}
    for key, value in globals().get("PATH_DICT", {}).items():
        feature_paths[key] = {"path": str(value), "exists": bool(os.path.exists(str(value)))}
    try:
        presplit_cache_dir = get_presplit_cache_dir(
            data_dir=DATA_DIR,
            dataset_name=DATASET_NAME,
            feature_model_tag=FEATURE_MODEL_TAG,
            feature_selection_tag=FEATURE_SELECTION_TAG,
            file_tag=FILE_TAG,
            cache_model_name=MODEL_NAME,
        )
    except Exception as e:
        presplit_cache_dir = f"failed_to_resolve: {repr(e)}"
    save_dir = _build_training_config_dir()
    save_path = os.path.join(save_dir, "training_config.json")
    snapshot = {
        "schema_version": 4,
        "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "script_name": "lru+transformer+lstm.py",
        "config_save_policy": {
            "level": "selection_result_dir",
            "save_path": save_path,
            "note": "This document maintains the current training parameters for official_train/test protocol; the directory is consistent with the output of the current experiment.",
        },
        "dataset": {
            "DATASET_OPTION": DATASET_OPTION,
            "DATASET_NAME": DATASET_NAME,
            "FOLD_ID": ACTIVE_FOLD_ID,
            "split_protocol": "official_train_test",
            "train_semantics": "fold_train",
            "val_semantics": "fold_validation",
            "test_semantics": "not_loaded",
        },
        "feature": {
            "ACTIVE_SOURCE_MODE": ACTIVE_SOURCE_MODE,
            "FEATURE_SOURCE_MODES": FEATURE_SOURCE_MODES,
            "FEAT_MODEL_NAME": FEAT_MODEL_NAME,
            "FT_MODEL_NAME": FT_MODEL_NAME,
            "FEATURE_MODEL_TAG": FEATURE_MODEL_TAG,
            "FEATURE_SELECTION_TAG": FEATURE_SELECTION_TAG,
            "FEATURE_FILE_TAG": FEATURE_FILE_TAG,
            "FILE_TAG": FILE_TAG,
            "SINGLE_LAYERS": SINGLE_LAYERS,
            "UNFREE_LAYER_NUM": UNFREE_LAYER_NUM,
            "FEATURE_DATA_DIR": globals().get("FEATURE_DATA_DIR", None),
            "FEATURE_DATA_DIR_OVERRIDE": FEATURE_DATA_DIR_OVERRIDE,
            "feature_paths": feature_paths,
        },
        "selection_and_aggregation": {
            "EPOCH_SELECTION_POLICY": str(EPOCH_SELECTION_POLICY),
            "TEST_MONITOR_ONLY": bool(TEST_MONITOR_ONLY),
            "TEST_MONITOR_USED_FOR_SELECTION": 0,
            "EPOCH_SELECTION_OBJECTIVE": EPOCH_SELECTION_OBJECTIVE,
            "AUDIO_AGG_PRIMARY_METHOD": AUDIO_AGG_PRIMARY_METHOD,
            "AUDIO_AGG_TRIM_RATIO": float(AUDIO_AGG_TRIM_RATIO),
            "NOTE": "Fold validation is used for monitoring and reporting. The stopping rule uses training loss. The reported model is the last model at training stop.",
        },
        "preprocess": {
            "FEATURE_STANDARDIZE": bool(FEATURE_STANDARDIZE),
            "INCLUDE_TIME": bool(INCLUDE_TIME),
            "T_MAX": float(T_MAX),
            "TARGET_STANDARDIZE": bool(globals().get("TARGET_STANDARDIZE", True)),
            "TARGET_STANDARDIZE_EPS": float(globals().get("TARGET_STANDARDIZE_EPS", 1e-06)),
        },
        "paths": {
            "CONFIG_ROOT_DIR": CONFIG_ROOT_DIR,
            "CONFIG_FEATURE_ROOT": CONFIG_FEATURE_ROOT,
            "CONFIG_OUTPUT_ROOT": CONFIG_OUTPUT_ROOT,
            "OUTPUT_EXPORT_PREFIX": globals().get("OUTPUT_EXPORT_PREFIX", None),
            "OUTPUT_EXPORT_PREFIX_OVERRIDE": OUTPUT_EXPORT_PREFIX_OVERRIDE,
            "training_config_dir": save_dir,
            "training_config_path": save_path,
            "presplit_cache_dir": presplit_cache_dir,
        },
        "dataset_info": dataset_info,
        "extra_info": {} if extra_info is None else dict(extra_info),
    }
    return _json_safe_value(snapshot)


def save_training_config_json(extra_info=None, overwrite=True):
    """Writes the configuration to OUTPUT_EXPORT_PREFIX/training_config.json.
    overwrite=True , overwrites the old configuration of the same experimental directory.
    """
    save_dir = _build_training_config_dir()
    os.makedirs(save_dir, exist_ok=True)

    save_path = os.path.join(save_dir, "training_config.json")

    if os.path.exists(save_path) and not bool(overwrite):
        print("[training_config_json] exists, skip:", save_path)
        return save_path

    snapshot = build_training_config_snapshot(extra_info=extra_info)

    tmp_path = save_path + ".tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(snapshot, f, ensure_ascii=False, indent=2)

    os.replace(tmp_path, save_path)

    if not os.path.exists(save_path):
        raise RuntimeError(f"training_config.json Could not close temporary folder: %s {save_path}")

    print("[training_config_json] saved to:", save_path)
    return save_path


TRAINING_CONFIG_JSON_PATH = save_training_config_json(
    extra_info={
        "save_stage": "after_DEFAULT_MODEL_CONFIG_defined_before_training",
        "note": (
            "This document documents the current training configuration of data sets, models and feature selection."
            "Applicable to ENABLE_RECURSIVE_BATCH=False and ENABLE_RECURSIVE_BATCH=True."
        ),
    },
    overwrite=True,
)


# +++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++


def _maybe_denorm_np(y, normalizer=None):
    y = np.asarray(y, dtype=np.float32).reshape(-1)
    if normalizer is None:
        normalizer = globals().get("ACTIVE_TARGET_NORMALIZER", None)
    return denormalize_targets(y, normalizer)


def _ensure_seq_repr(x):
    """
    Unanimously organize backbone output into [T, H].
    Support:
      []        -> [1,1]
      [H]       -> [1,H]
      [T,H]     -> [T,H]
      [T,H,C]   -> [T, H*C]
    """
    x = jnp.asarray(x)

    if x.ndim == 0:
        return x.reshape(1, 1)

    if x.ndim == 1:
        return x[None, :]

    if x.ndim == 2:
        return x

    t = x.shape[0]
    return x.reshape(t, -1)


def pool_sequence_representation(seq_repr, mode="mean"):
    seq_repr = _ensure_seq_repr(seq_repr)

    if mode == "mean":
        return jnp.mean(seq_repr, axis=0)

    if mode == "last":
        return seq_repr[-1]

    if mode == "meanmax":
        mean_part = jnp.mean(seq_repr, axis=0)
        max_part = jnp.max(seq_repr, axis=0)
        return jnp.concatenate([mean_part, max_part], axis=0)

    raise ValueError(f"Unknown pooling mode: {mode}")


class HiddenStatePooledRegressor(eqx.Module):
    backbone: object
    norm: eqx.nn.LayerNorm
    fc1: eqx.nn.Linear
    fc2: eqx.nn.Linear
    pool_mode: str

    def __init__(self, backbone, repr_dim, mlp_hidden_dim, pool_mode="mean", *, key):
        self.backbone = backbone
        self.pool_mode = str(pool_mode)

        pooled_dim = int(repr_dim) * (2 if str(pool_mode) == "meanmax" else 1)

        k1, k2 = jr.split(key, 2)
        self.norm = eqx.nn.LayerNorm((pooled_dim,))
        self.fc1 = eqx.nn.Linear(pooled_dim, int(mlp_hidden_dim), key=k1)
        self.fc2 = eqx.nn.Linear(int(mlp_hidden_dim), 1, key=k2)

    def __call__(self, x, state, key):
        seq_repr, new_state = self.backbone(x, state, key)
        pooled = pool_sequence_representation(seq_repr, mode=self.pool_mode)
        pooled = self.norm(pooled)
        h = self.fc1(pooled)
        h = jax.nn.gelu(h)
        y = self.fc2(h).reshape(())
        return y, new_state


def create_ssm_model(model_name, data_dim, label_dim, config, seed=400):
    """Build the LRU backbone and its MMSE regression head."""
    model_name = normalize_model_name(model_name)
    key = jr.PRNGKey(seed)
    key_backbone, key_head = jr.split(key, 2)
    repr_dim = int(config.get("repr_dim", config.get("hidden_dim", config.get("d_model", 128))))
    mlp_hidden_dim = int(config.get("mlp_hidden_dim", repr_dim))
    pool_mode = str(config.get("pool", READOUT_POOL))
    if model_name == "lru":
        backbone = LRU(
            num_blocks=int(config["num_blocks"]),
            data_dim=int(data_dim),
            N=int(config["ssm_dim"]),
            H=int(config["hidden_dim"]),
            output_dim=int(repr_dim),
            classification=False,
            output_step=1,
            key=key_backbone,
        )
        model = HiddenStatePooledRegressor(
            backbone=backbone,
            repr_dim=int(repr_dim),
            mlp_hidden_dim=int(mlp_hidden_dim),
            pool_mode=pool_mode,
            key=key_head,
        )
        state = eqx.nn.State(model)
        return (model, state)
    raise ValueError(f"Unsupported model_name: {model_name}")


# =========================
# Training and evaluation core
# =========================


@eqx.filter_jit
def calc_output(model, X, state, key):
    output, state = jax.vmap(
        model,
        axis_name="batch",
        in_axes=(0, None, None),
        out_axes=(0, None),
    )(X, state, key)
    return output, state


def squeeze_regression_output(y_pred):
    y_pred = jnp.asarray(y_pred)

    if y_pred.ndim == 0:
        return y_pred.reshape(1)

    if y_pred.ndim == 1:
        return y_pred

    if y_pred.ndim == 2 and y_pred.shape[1] == 1:
        return y_pred[:, 0]

    # Underground: Keep batch dimensions, with the rest to be equalized
    bsz = y_pred.shape[0]
    y_pred = y_pred.reshape(bsz, -1)
    return jnp.mean(y_pred, axis=1)


def squeeze_regression_target(y_true):
    """
    Back to labeling.

    Compatibility in two formats:
    1) Normal tag:
        y_true shape [B]
    2) PROCESS-2 weighted loss Label:
        y_true shape [B, 2]
        Column 0 is target, column 1 is sample night

    Only column 0 will be returned to target at the time of evaluation.
    """
    y_true = jnp.asarray(y_true)

    if y_true.ndim == 0:
        return y_true.reshape(1)

    if y_true.ndim == 1:
        return y_true

    if y_true.ndim == 2 and y_true.shape[1] >= 1:
        return y_true[:, 0]

    return y_true.reshape(-1)


def split_regression_target_and_weight_jax(y_true):
    """
    Remove target and sample_weight from y_true.

    General data set:
        y_true = [B]
        weight = ones

    PROCESS-2:
        y_true = [B, 2]
        target = y_true[:, 0]
        weight = y_true[:, 1]
    """
    y_true = jnp.asarray(y_true)

    if y_true.ndim == 2 and y_true.shape[1] >= 2:
        target = y_true[:, 0]
        weight = y_true[:, 1]
        weight = jnp.maximum(weight, float(PROCESS2_WEIGHT_EPS))
        return target, weight

    target = squeeze_regression_target(y_true)
    weight = jnp.ones_like(target)
    return target, weight


@eqx.filter_jit
@eqx.filter_value_and_grad(has_aux=True)
def regression_loss(diff_model, static_model, X, y, state, key):
    """
    Return to loss.

    General data set:
        sample_weight All 1, and therefore ordinary_mse == weighted_mse,
        mixed loss The automatic equivalent is normal MSE.

    PROCESS-2:
        y (a) is packaged to [target, weight];
        Use mixed loss:
            ordinary_mse = mean(error^2)
            weighted_mse = sum(weight * error^2) / sum(weight)
            loss = (1 - alpha) * ordinary_mse + alpha * weighted_mse
    """
    model = eqx.combine(diff_model, static_model)
    pred_y, new_state = calc_output(model, X, state, key)
    pred_y = squeeze_regression_output(pred_y)

    target, sample_weight = split_regression_target_and_weight_jax(y)

    sq_error = (pred_y - target) ** 2

    ordinary_mse = jnp.mean(sq_error)

    denom = jnp.maximum(jnp.sum(sample_weight), float(PROCESS2_WEIGHT_EPS))
    weighted_mse = jnp.sum(sample_weight * sq_error) / denom

    alpha = jnp.asarray(float(PROCESS2_MIXED_LOSS_ALPHA), dtype=ordinary_mse.dtype)
    alpha = jnp.clip(alpha, 0.0, 1.0)

    loss = (1.0 - alpha) * ordinary_mse + alpha * weighted_mse

    return loss, new_state


@eqx.filter_jit
def make_step(model, filter_spec, X, y, state, opt, opt_state, key):
    """
    One-step training update.

    Modify point:
    - It turns out that opt.update(grads, opt_state) applies only to Adam such optimisers that do not require params;
    - AdamW The current parameter params is required to implement decoupled weight decay;
    - Therefore, this entry is integrated into params=eqx.filter(model, eqx.is_inexact_array).

    This will not affect even if the current model is still Adam;
    If the current model uses AdamW + gradient clipping, the missing params will not be reported.
    """
    diff_model, static_model = eqx.partition(model, filter_spec)

    (loss_value, new_state), grads = regression_loss(
        diff_model,
        static_model,
        X,
        y,
        state,
        key,
    )

    params = eqx.filter(model, eqx.is_inexact_array)

    updates, new_opt_state = opt.update(
        grads,
        opt_state,
        params=params,
    )

    new_model = eqx.apply_updates(model, updates)

    return new_model, new_state, new_opt_state, loss_value


# =========================


def compute_regression_metrics_np(y_true, y_pred, already_denormalized=False):
    """
    If already_denormalized=False:
        Enter the value considered to be " standardized space ", within which the indicator will be calculated in reverse to the original MMSE.
    If already_denormalized=True:
        Enter the original MMSE to no longer be counter-standardized.
    """
    if already_denormalized:
        y_true = np.asarray(y_true, dtype=np.float32).reshape(-1)
        y_pred = np.asarray(y_pred, dtype=np.float32).reshape(-1)
    else:
        y_true = _maybe_denorm_np(y_true).reshape(-1)
        y_pred = _maybe_denorm_np(y_pred).reshape(-1)

    if len(y_true) == 0:
        return {
            "count": 0,
            "rmse": float("nan"),
            "mae": float("nan"),
            "r2": float("nan"),
            "pearson": float("nan"),
        }

    rmse = float(np.sqrt(np.mean((y_pred - y_true) ** 2)))
    mae = float(np.mean(np.abs(y_pred - y_true)))

    if len(y_true) >= 2 and float(np.std(y_true)) > 1e-12:
        r2 = float(r2_score(y_true, y_pred))
    else:
        r2 = float("nan")

    if len(y_true) >= 2 and float(np.std(y_true)) > 1e-12 and float(np.std(y_pred)) > 1e-12:
        pearson = float(np.corrcoef(y_true, y_pred)[0, 1])
    else:
        pearson = float("nan")

    return {
        "count": int(len(y_true)),
        "rmse": rmse,
        "mae": mae,
        "r2": r2,
        "pearson": pearson,
    }


# =========================


def predict_segment_values(model, state, dataloader, batch_size, key):
    """
    Returned preds / labels remains in "standardized space".
    The indicator function will be counter-standardized inside.
    """
    inference_model = eqx.tree_inference(model, value=True)
    preds_all = []
    labels_all = []

    for X, y in dataloader.loop_epoch(batch_size):
        key, subkey = jr.split(key)
        y_hat, _ = calc_output(inference_model, X, state, subkey)
        preds = np.asarray(squeeze_regression_output(y_hat))
        labels = np.asarray(squeeze_regression_target(y))
        preds_all.append(preds)
        labels_all.append(labels)

    preds_all = np.concatenate(preds_all, axis=0)
    labels_all = np.concatenate(labels_all, axis=0)
    return preds_all, labels_all


def evaluate_regression_on_dataloader(model, state, dataloader, batch_size, key):
    preds, labels = predict_segment_values(model, state, dataloader, batch_size, key)
    return compute_regression_metrics_np(labels, preds)


def build_warmup_cosine_schedule(base_lr, num_steps, warmup_steps, cosine_alpha):
    ws = int(min(max(warmup_steps, 1), max(num_steps - 1, 1)))
    warmup_schedule = optax.linear_schedule(
        init_value=0.0,
        end_value=base_lr,
        transition_steps=ws,
    )
    cosine_schedule = optax.cosine_decay_schedule(
        init_value=base_lr,
        decay_steps=max(num_steps - ws, 1),
        alpha=cosine_alpha,
    )
    schedule = optax.join_schedules([warmup_schedule, cosine_schedule], boundaries=[ws])
    return schedule


def build_optimizer_for_model(model_name, schedule):
    "build_optimizer_for_model:Models for lru / lstm / transformer retained in this document."
    model_name_norm = normalize_model_name(model_name)
    enabled_models = {
        normalize_model_name(x) for x in globals().get("OPTIMIZER_ADAMW_CLIP_MODELS", ["lru"])
    }

    if bool(globals().get("USE_ADAMW_WITH_GRAD_CLIP", True)) and model_name_norm in enabled_models:
        print(
            f"[optimizer] {model_name_norm}: AdamW + grad_clip | "
            f"clip_norm={float(GRAD_CLIP_NORM)} | weight_decay={float(OPT_WEIGHT_DECAY)}"
        )
        return optax.chain(
            optax.clip_by_global_norm(float(GRAD_CLIP_NORM)),
            optax.adamw(
                learning_rate=schedule,
                weight_decay=float(OPT_WEIGHT_DECAY),
            ),
        )

    print(f"[optimizer] {model_name_norm}: Adam")
    return optax.adam(learning_rate=schedule)


def get_selection_score(metrics_dict, objective):
    objective = str(objective).strip().lower()
    if objective == "audio_rmse":
        return float(metrics_dict["audio"]["rmse"])
    if objective == "segment_rmse":
        return float(metrics_dict["segment"]["rmse"])
    if objective == "audio_mae":
        return float(metrics_dict["audio"]["mae"])
    if objective == "segment_mae":
        return float(metrics_dict["segment"]["mae"])
    raise ValueError(f"Unsupported EPOCH_SELECTION_OBJECTIVE: {objective}")


def train_ssm_model(
    model_name,
    model,
    state,
    dataloaders,
    lr,
    batch_size,
    num_steps,
    print_steps,
    early_stopping_steps,
    warmup_steps,
    cosine_alpha,
    seed,
    dataset_name,
    epoch_selection_objective,
    audio_ids_val,
    use_early_stopping=True,
):
    """
    LogNCDE-style training loop for MMSE regression.

    Fold validation is read from dataloaders["val"] and is evaluated
    repeatedly during training. However, it is monitor/reporting only:

    - official_test does not drive optimizer update;
    - official_test is not used for early stopping;
    - official_test is not used for best epoch selection;
    - official_test is not used for checkpoint selection.

    Early stopping, if enabled, uses official_train train_loss only.
    The reported model is always the last model at training stop:
        - final TARGET_EPOCHS epoch if no early stop;
        - early-stopped epoch if train_loss stops improving.
    It never restores the historical minimum train_loss model.
    """
    key = jr.PRNGKey(seed)
    filter_spec = jax.tree_util.tree_map(lambda _: True, model)
    schedule = build_warmup_cosine_schedule(lr, num_steps, warmup_steps, cosine_alpha)

    opt = build_optimizer_for_model(
        model_name=model_name,
        schedule=schedule,
    )
    opt_state = opt.init(eqx.filter(model, eqx.is_inexact_array))

    steps_per_epoch = int(np.ceil(dataloaders["train"].size / batch_size))
    total_epochs = int(np.ceil(num_steps / max(steps_per_epoch, 1)))

    if (print_steps is None) or (str(print_steps).strip().lower() in ["", "none", "auto"]):
        effective_print_steps = int(max(steps_per_epoch, 1))
    else:
        effective_print_steps = int(max(int(print_steps), 1))

    selection_policy = str(
        globals().get("EPOCH_SELECTION_POLICY", "last_epoch_or_train_loss_early_stop")
    )
    selected_by = "last_epoch_or_train_loss_early_stop_no_test_selection"

    early_monitor = str(globals().get("EARLY_STOPPING_MONITOR", "train_loss")).strip().lower()
    if early_monitor != "train_loss":
        raise ValueError(
            f"For the time being LogNCDE-style only EARLY_STOPPING_MONITOR='train_loss', copy:{early_monitor}"
        )

    early_min_delta = float(globals().get("EARLY_STOPPING_MIN_DELTA", 1e-4))
    restore_best = bool(globals().get("EARLY_STOPPING_RESTORE_BEST", False))
    if restore_best:
        raise ValueError(
            "Current design requirements EARLY_STOPPING_RESTORE_BEST=False;"
            "Can't roll back to history train_los best epoch."
        )

    history = {
        "step": [],
        "loss": [],
        "lr": [],
        "train_segment_rmse": [],
        "val_segment_rmse": [],
        "val_audio_rmse": [],
        "epoch_train_loss": [],
    }
    epoch_trace = []

    # early stopping For "when to stop" only, not for "what model to restore".
    best_train_loss_for_stop = float("inf")
    no_improve_epochs = 0
    stopped_early = False
    stop_reason = "max_steps_reached"

    run_time = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_base_dir = get_output_root(
        OUTPUT_DATASET_TAG, model_name, OUTPUT_FEATURE_TAG, OUTPUT_SELECTION_TAG
    )
    run_dir = os.path.join(run_base_dir, run_time)
    os.makedirs(run_dir, exist_ok=True)

    key, loop_key = jr.split(key)
    train_loop = dataloaders["train"].loop(batch_size, key=loop_key)

    current_epoch_losses = []

    last_epoch = -1
    last_step = -1
    last_model_snapshot, last_state_snapshot = copy.deepcopy((model, state))
    last_epoch_snapshot = None

    t0 = time.time()
    print(
        f"[{model_name}] effective_print_steps={effective_print_steps} (config_print_steps={print_steps})"
    )
    print(f"[{model_name}] readout = hidden-state pooling + MLP")
    print(f"[{model_name}] target_standardize = {bool(globals().get('TARGET_STANDARDIZE', False))}")
    print(
        f"[{model_name}] active_target_normalizer = {globals().get('ACTIVE_TARGET_NORMALIZER', None)}"
    )
    print(f"[{model_name}] selection_policy = {selection_policy}")
    print(
        f"[{model_name}] fold validation monitor only = {bool(globals().get('TEST_MONITOR_ONLY', True))}"
    )
    print(f"[{model_name}] early_stopping_effective = {bool(use_early_stopping)}")
    print(f"[{model_name}] early_stopping_monitor = {early_monitor}")
    print(f"[{model_name}] early_stopping_steps = {int(early_stopping_steps)}")
    print(f"[{model_name}] early_stopping_min_delta = {float(early_min_delta)}")
    print(f"[{model_name}] early_stopping_restore_best = {bool(restore_best)}")

    for step in range(1, num_steps + 1):
        X, y = next(train_loop)
        key, step_key = jr.split(key)
        model, state, opt_state, loss_value = make_step(
            model, filter_spec, X, y, state, opt, opt_state, step_key
        )

        loss_float = float(loss_value)
        current_epoch_losses.append(loss_float)

        is_epoch_end = step % steps_per_epoch == 0
        is_step_log = step % effective_print_steps == 0
        need_eval = is_step_log or is_epoch_end

        if need_eval:
            key, k1 = jr.split(key)
            train_segment_metrics = evaluate_regression_on_dataloader(
                model, state, dataloaders["train"], batch_size, k1
            )

            key, k2 = jr.split(key)
            val_preds, val_labels = predict_segment_values(
                model, state, dataloaders["val"], batch_size, k2
            )
            val_segment_metrics = compute_regression_metrics_np(val_labels, val_preds)
            val_audio_metrics = aggregate_audio_predictions(audio_ids_val, val_preds, val_labels)[
                "metrics"
            ]

            history["step"].append(step)
            history["loss"].append(loss_float)
            history["lr"].append(float(schedule(step)))
            history["train_segment_rmse"].append(float(train_segment_metrics["rmse"]))
            history["val_segment_rmse"].append(float(val_segment_metrics["rmse"]))
            history["val_audio_rmse"].append(float(val_audio_metrics["rmse"]))

            metrics_pack = {
                "segment": val_segment_metrics,
                "audio": val_audio_metrics,
            }
            monitor_score = get_selection_score(metrics_pack, epoch_selection_objective)

            if is_step_log:
                print(
                    f"[{model_name}] step={step}/{num_steps} "
                    f"epoch={int(np.ceil(step / steps_per_epoch))}/{total_epochs} "
                    f"loss={loss_float:.6f} "
                    f"lr={float(schedule(step)):.6e} "
                    f"train_seg_rmse={float(train_segment_metrics['rmse']):.4f} "
                    f"fold_validation_seg_rmse={float(val_segment_metrics['rmse']):.4f} "
                    f"fold_validation_audio_rmse={float(val_audio_metrics['rmse']):.4f} "
                    f"monitor_score={float(monitor_score):.4f} "
                    f"time={time.time()-t0:.2f}s"
                )

            if is_epoch_end:
                epoch_id = int(step // steps_per_epoch)
                epoch_train_loss = (
                    float(np.mean(current_epoch_losses))
                    if len(current_epoch_losses) > 0
                    else loss_float
                )
                current_epoch_losses = []

                last_epoch = int(epoch_id)
                last_step = int(step)
                last_model_snapshot, last_state_snapshot = copy.deepcopy((model, state))

                improved_train_loss = epoch_train_loss < (
                    best_train_loss_for_stop - early_min_delta
                )
                if improved_train_loss:
                    best_train_loss_for_stop = float(epoch_train_loss)
                    no_improve_epochs = 0
                else:
                    no_improve_epochs += 1

                last_epoch_snapshot = {
                    "epoch": int(epoch_id),
                    "step": int(step),
                    "epoch_train_loss": float(epoch_train_loss),
                    "val_segment_rmse": float(val_segment_metrics["rmse"]),
                    "val_segment_mae": float(val_segment_metrics["mae"]),
                    "val_segment_r2": float(val_segment_metrics["r2"]),
                    "val_audio_rmse": float(val_audio_metrics["rmse"]),
                    "val_audio_mae": float(val_audio_metrics["mae"]),
                    "val_audio_r2": float(val_audio_metrics["r2"]),
                    "val_selection_score": float(monitor_score),
                    "model_snapshot": last_model_snapshot,
                    "state_snapshot": last_state_snapshot,
                }

                history["epoch_train_loss"].append(float(epoch_train_loss))

                epoch_trace.append(
                    {
                        "epoch": int(epoch_id),
                        "step": int(step),
                        "loss": float(loss_float),
                        "epoch_train_loss": float(epoch_train_loss),
                        "best_train_loss_for_stop": float(best_train_loss_for_stop),
                        "train_loss_improved": int(improved_train_loss),
                        "no_improve_epochs": int(no_improve_epochs),
                        "lr": float(schedule(step)),
                        "train_segment_rmse": float(train_segment_metrics["rmse"]),
                        "train_segment_mae": float(train_segment_metrics["mae"]),
                        "val_segment_rmse": float(val_segment_metrics["rmse"]),
                        "val_segment_mae": float(val_segment_metrics["mae"]),
                        "val_segment_r2": float(val_segment_metrics["r2"]),
                        "val_audio_rmse": float(val_audio_metrics["rmse"]),
                        "val_audio_mae": float(val_audio_metrics["mae"]),
                        "val_audio_r2": float(val_audio_metrics["r2"]),
                        # Compatibility with old field: val_selection_score is only monitor score, not participating in the selection.
                        "epoch_selection_objective": str(epoch_selection_objective),
                        "val_selection_score": float(monitor_score),
                        "is_best_epoch": 0,
                        # New semantic field.
                        "selection_policy": str(selection_policy),
                        "selected_by": str(selected_by),
                        "val_semantics": "fold_validation",
                        "early_stopping_monitor": "train_loss",
                        "early_stopping_used": int(bool(use_early_stopping)),
                        "test_monitor_used_for_selection": 0,
                        "is_selected_epoch": 0,
                    }
                )

                print(
                    f"[{model_name}] epoch={epoch_id}/{total_epochs} "
                    f"epoch_train_loss={float(epoch_train_loss):.6f} "
                    f"best_train_loss_for_stop={float(best_train_loss_for_stop):.6f} "
                    f"no_improve_epochs={int(no_improve_epochs)}/{int(early_stopping_steps)} "
                    f"fold_validation_segment_rmse={float(val_segment_metrics['rmse']):.4f} "
                    f"fold_validation_audio_rmse={float(val_audio_metrics['rmse']):.4f} "
                    f"monitor_score={float(monitor_score):.4f} "
                    f"selected_by={selected_by}"
                )

                if bool(use_early_stopping) and int(no_improve_epochs) >= int(early_stopping_steps):
                    stopped_early = True
                    stop_reason = f"train_loss_no_improve_for_{int(early_stopping_steps)}_epochs"
                    print(
                        f"[{model_name}] early stopping at epoch={epoch_id} | "
                        f"monitor=train_loss | restore_best=False | "
                        f"reported_model=last_epoch_at_stop"
                    )
                    break

    # If num_steps is not epoch integer, the final model will remain last model.
    if last_epoch < 0:
        last_epoch = int(np.ceil(num_steps / max(steps_per_epoch, 1)))
        last_step = int(num_steps)
        last_model_snapshot, last_state_snapshot = copy.deepcopy((model, state))
        last_epoch_snapshot = {
            "epoch": int(last_epoch),
            "step": int(last_step),
            "epoch_train_loss": (
                float(np.mean(current_epoch_losses)) if len(current_epoch_losses) > 0 else np.nan
            ),
            "val_selection_score": np.nan,
            "model_snapshot": last_model_snapshot,
            "state_snapshot": last_state_snapshot,
        }

    # Marking "Final Report epoch": Last epoch when training ceases.
    for row in epoch_trace:
        row["is_selected_epoch"] = int(int(row["epoch"]) == int(last_epoch))

        # Compatibility with old field: is_ Best_epoch no longer means val/test best;
        # The final report epoch is marked here as 1 and the true meaning is found in selected_by / selection_policy.
        row["is_best_epoch"] = int(int(row["epoch"]) == int(last_epoch))

        row["stopped_early"] = int(bool(stopped_early))
        row["stop_reason"] = str(stop_reason)

    # Saves the final model when stopping.
    eqx.tree_serialise_leaves(os.path.join(run_dir, "last_model.eqx"), last_model_snapshot)
    eqx.tree_serialise_leaves(os.path.join(run_dir, "selected_last_model.eqx"), last_model_snapshot)

    # Compatibility with the old path: best_model.eqx also saves the last epoch model.
    # Note: It is not val/test-best or train-loss-best, but it is an alias last_model.
    eqx.tree_serialise_leaves(os.path.join(run_dir, "best_model.eqx"), last_model_snapshot)

    with open(os.path.join(run_dir, "selection_policy_note.txt"), "w", encoding="utf-8") as f:
        f.write(
            "EPOCH_SELECTION_POLICY=last_epoch_or_train_loss_early_stop\n"
            "selected_by=last_epoch_or_train_loss_early_stop_no_test_selection\n"
            "Fold validation is monitored and is not used for checkpoint selection.\n"
            "early stopping monitor=train_loss\n"
            "early stopping restore_best=False\n"
            "reported model=last model at training stop\n"
        )

    np.save(os.path.join(run_dir, "steps.npy"), np.array(history["step"]))
    np.save(os.path.join(run_dir, "loss.npy"), np.array(history["loss"]))
    np.save(os.path.join(run_dir, "lr.npy"), np.array(history["lr"]))
    np.save(
        os.path.join(run_dir, "train_segment_rmse.npy"), np.array(history["train_segment_rmse"])
    )
    np.save(os.path.join(run_dir, "val_segment_rmse.npy"), np.array(history["val_segment_rmse"]))
    np.save(os.path.join(run_dir, "val_audio_rmse.npy"), np.array(history["val_audio_rmse"]))
    np.save(os.path.join(run_dir, "epoch_train_loss.npy"), np.array(history["epoch_train_loss"]))

    candidate_snapshots = []
    if last_epoch_snapshot is not None:
        candidate_snapshots = [last_epoch_snapshot]

    return {
        "model": last_model_snapshot,
        "state": last_state_snapshot,
        # New main field.
        "selected_model": last_model_snapshot,
        "selected_state": last_state_snapshot,
        "selected_epoch": int(last_epoch),
        "selected_step": int(last_step),
        "selected_by": str(selected_by),
        "selection_policy": str(selection_policy),
        "test_monitor_used_for_selection": 0,
        "early_stopping_monitor": "train_loss",
        "early_stopping_used": int(bool(use_early_stopping)),
        "early_stopping_steps": int(early_stopping_steps),
        "early_stopping_min_delta": float(early_min_delta),
        "early_stopping_restore_best": False,
        "stopped_early": int(bool(stopped_early)),
        "stop_reason": str(stop_reason),
        "best_train_loss_for_stop": float(best_train_loss_for_stop),
        # Compatibility with old fields: val/test-best is no longer expressed, but last epoch alias.
        "best_model": last_model_snapshot,
        "best_state": last_state_snapshot,
        "best_epoch": int(last_epoch),
        "best_val_selection_score": np.nan,
        # Compatibility with old fields: only last epoch snapshot will be retained.
        "candidate_snapshots": candidate_snapshots,
        "last_epoch_snapshot": last_epoch_snapshot,
        "run_dir": run_dir,
        "history": history,
        "epoch_trace": epoch_trace,
        "steps_per_epoch": steps_per_epoch,
        "total_epochs": total_epochs,
        "num_steps_run": int(last_step),
    }


# ===== 8. Return indicators and candidatures checkpoint tool =====


def evaluate_segment_metrics(segment_preds, segment_true_labels):
    """The segment level projection directly calculates the regression indicator and is a semantic envelope for `compute_regression_metrics_np`."""
    return compute_regression_metrics_np(segment_true_labels, segment_preds)


def _resolve_audio_agg_method(agg_method=None):
    method = (
        str(
            agg_method
            if agg_method is not None
            else globals().get("AUDIO_AGG_PRIMARY_METHOD", "mean")
        )
        .strip()
        .lower()
    )

    alias_map = {
        "mean": "mean",
        "avg": "mean",
        "average": "mean",
        "median": "median",
        "trimmed": "trimmed_mean",
        "trimmed_mean": "trimmed_mean",
        "trimmean": "trimmed_mean",
    }
    if method not in alias_map:
        raise ValueError(f"Unknown audio polymeric mode: {agg_method}")
    return alias_map[method]


def _resolve_audio_trim_ratio(trim_ratio=None):
    ratio = float(
        trim_ratio if trim_ratio is not None else globals().get("AUDIO_AGG_TRIM_RATIO", 0.10)
    )
    # Avoid extremes leading to all being emptied
    ratio = max(0.0, min(0.49, ratio))
    return ratio


def _trimmed_mean_1d(values, trim_ratio=0.10):
    arr = np.asarray(values, dtype=np.float32).reshape(-1)
    if arr.size == 0:
        return float("nan")
    if arr.size == 1:
        return float(arr[0])

    ratio = _resolve_audio_trim_ratio(trim_ratio)
    k = int(np.floor(arr.size * ratio))

    # Degradation to normal mean when too short
    if k <= 0 or (2 * k) >= arr.size:
        return float(np.mean(arr))

    arr_sorted = np.sort(arr)
    arr_trimmed = arr_sorted[k : arr.size - k]
    if arr_trimmed.size == 0:
        return float(np.mean(arr))
    return float(np.mean(arr_trimmed))


def _reduce_segment_predictions(values, method="mean", trim_ratio=0.10):
    method = _resolve_audio_agg_method(method)
    arr = np.asarray(values, dtype=np.float32).reshape(-1)

    if arr.size == 0:
        return float("nan")

    if method == "mean":
        return float(np.mean(arr))
    if method == "median":
        return float(np.median(arr))
    if method == "trimmed_mean":
        return _trimmed_mean_1d(arr, trim_ratio=trim_ratio)

    raise ValueError(f"Unknown Aggregation: {method}")


def aggregate_audio_predictions(
    audio_ids,
    segment_preds,
    segment_true,
    agg_method=None,
    trim_ratio=None,
):
    """
    segment_preds / segment_true Inputs are usually still standardized.
    This is a counter-standardization to the original MMSE and then to aggregate at audio_id.

    Return:
      - metrics: Results of the current Main Aggregation Method (AUDIO_AGG_PRIMARY_METHOD)
      - all_methods: mean / median / trimmed_mean Three sets of results.
    """
    agg_method = _resolve_audio_agg_method(agg_method)
    trim_ratio = _resolve_audio_trim_ratio(trim_ratio)

    audio_ids = np.asarray(audio_ids).astype(int).reshape(-1)
    segment_preds = _maybe_denorm_np(segment_preds).reshape(-1)
    segment_true = _maybe_denorm_np(segment_true).reshape(-1)

    if not (len(audio_ids) == len(segment_preds) == len(segment_true)):
        raise ValueError("audio_ids / segment_preds / segment_true Length is inconsistent.")

    if len(audio_ids) == 0:
        empty = {
            "sorted_audio_ids": np.asarray([], dtype=int),
            "y_true_audio": np.asarray([], dtype=np.float32),
            "y_pred_audio": np.asarray([], dtype=np.float32),
            "metrics": compute_regression_metrics_np([], [], already_denormalized=True),
        }
        return {
            "aggregation_method": agg_method,
            "trim_ratio": float(trim_ratio),
            "sorted_audio_ids": empty["sorted_audio_ids"],
            "y_true_audio": empty["y_true_audio"],
            "y_pred_audio": empty["y_pred_audio"],
            "metrics": empty["metrics"],
            "all_methods": {
                "mean": dict(empty),
                "median": dict(empty),
                "trimmed_mean": dict(empty),
            },
        }

    pred_map = {}
    true_map = {}
    for aid, pred, y in zip(audio_ids, segment_preds, segment_true):
        aid = int(aid)
        pred_map.setdefault(aid, []).append(float(pred))
        true_map.setdefault(aid, []).append(float(y))

    sorted_ids = np.asarray(sorted(pred_map.keys()), dtype=int)
    y_true_audio = np.asarray(
        [float(np.mean(true_map[int(aid)])) for aid in sorted_ids],
        dtype=np.float32,
    )

    all_methods = {}
    for method_name in ["mean", "median", "trimmed_mean"]:
        y_pred_audio = np.asarray(
            [
                _reduce_segment_predictions(
                    pred_map[int(aid)],
                    method=method_name,
                    trim_ratio=trim_ratio,
                )
                for aid in sorted_ids
            ],
            dtype=np.float32,
        )

        metrics = compute_regression_metrics_np(
            y_true_audio,
            y_pred_audio,
            already_denormalized=True,  # Key: Avoid duplication of anti-standardization
        )

        per_bin_result = None
        if _is_process2_dataset(globals().get("DATASET_NAME", globals().get("DATASET_OPTION", ""))):
            per_bin_result = compute_process2_audio_bin_metrics(
                y_true_audio=y_true_audio,
                y_pred_audio=y_pred_audio,
            )
            metrics = dict(metrics)
            metrics.update(per_bin_result["macro"])

        all_methods[method_name] = {
            "sorted_audio_ids": sorted_ids.copy(),
            "y_true_audio": y_true_audio.copy(),
            "y_pred_audio": y_pred_audio,
            "metrics": metrics,
            "process2_per_bin_metrics": (
                None if per_bin_result is None else per_bin_result["per_bin"]
            ),
            "process2_macro_bin_metrics": (
                None if per_bin_result is None else per_bin_result["macro"]
            ),
        }

    selected = all_methods[agg_method]
    return {
        "aggregation_method": agg_method,
        "trim_ratio": float(trim_ratio),
        "sorted_audio_ids": selected["sorted_audio_ids"],
        "y_true_audio": selected["y_true_audio"],
        "y_pred_audio": selected["y_pred_audio"],
        "metrics": selected["metrics"],
        "process2_per_bin_metrics": selected.get("process2_per_bin_metrics", None),
        "process2_macro_bin_metrics": selected.get("process2_macro_bin_metrics", None),
        "all_methods": all_methods,
    }


def evaluate_audio_metrics(
    audio_ids, segment_preds, segment_true_labels, agg_method=None, trim_ratio=None
):
    """The full audio-level forecast results and indicators are then returned by audio-consolidation."""
    return aggregate_audio_predictions(
        audio_ids=audio_ids,
        segment_preds=segment_preds,
        segment_true=segment_true_labels,
        agg_method=agg_method,
        trim_ratio=trim_ratio,
    )


def evaluate_checkpoint_regression_pipeline(
    model,
    state,
    dataloaders,
    batch_size,
    seed_base,
    audio_ids_train,
    audio_ids_val,
    audio_ids_test=None,
    run_test=False,
    audio_agg_method=None,
    audio_trim_ratio=None,
):
    """
    segment / audio level evaluation of a checkpoint.

    Default run_test=False:
      - Candidate checkpoint only runs in train/ val, not touch test
    When run_test=True:
      - Only run one more run for the last selected checkpoint
    """
    train_key = jr.PRNGKey(int(seed_base) + 998)
    val_key = jr.PRNGKey(int(seed_base) + 999)

    train_preds, train_labels = predict_segment_values(
        model, state, dataloaders["train"], batch_size, train_key
    )
    val_preds, val_labels = predict_segment_values(
        model, state, dataloaders["val"], batch_size, val_key
    )

    train_segment_metrics = evaluate_segment_metrics(train_preds, train_labels)
    val_segment_metrics = evaluate_segment_metrics(val_preds, val_labels)

    train_audio_metrics = evaluate_audio_metrics(
        audio_ids_train,
        train_preds,
        train_labels,
        agg_method=audio_agg_method,
        trim_ratio=audio_trim_ratio,
    )
    val_audio_metrics = evaluate_audio_metrics(
        audio_ids_val,
        val_preds,
        val_labels,
        agg_method=audio_agg_method,
        trim_ratio=audio_trim_ratio,
    )

    result = {
        "train_preds": train_preds,
        "train_labels": train_labels,
        "val_preds": val_preds,
        "val_labels": val_labels,
        "test_preds": None,
        "test_labels": None,
        "train_segment_metrics": train_segment_metrics,
        "val_segment_metrics": val_segment_metrics,
        "test_segment_metrics": None,
        "train_audio_metrics": train_audio_metrics,
        "val_audio_metrics": val_audio_metrics,
        "test_audio_metrics": None,
    }

    if run_test:
        if ("test" not in dataloaders) or (audio_ids_test is None):
            raise ValueError("run_test=True dataloaders['test'] and audio_ids_test must be made available.")

        test_key = jr.PRNGKey(int(seed_base) + 1000)
        test_preds, test_labels = predict_segment_values(
            model, state, dataloaders["test"], batch_size, test_key
        )

        test_segment_metrics = evaluate_segment_metrics(test_preds, test_labels)
        test_audio_metrics = evaluate_audio_metrics(
            audio_ids_test,
            test_preds,
            test_labels,
            agg_method=audio_agg_method,
            trim_ratio=audio_trim_ratio,
        )

        result.update(
            {
                "test_preds": test_preds,
                "test_labels": test_labels,
                "test_segment_metrics": test_segment_metrics,
                "test_audio_metrics": test_audio_metrics,
            }
        )

    return result


# ===== 9. Retrodiagnosis mapping (repair version: avoid re-standardization in drawing) =====


import os


import sys


import io


import atexit


import pprint


from datetime import datetime


import pandas as pd


# ============================================================
# Standard outputs, errors, tables and images for the training phase are recorded uniformly.
# On the basis of the additional tool CSV,
# Log systems providing compatible terminals and interactive environments:
#
# Objectives:
# 1) From the training stage, output the follow-up print/ misreporting / display form
#    (b) Harmonize to the same log document;
# 2) (c) Retain display behaviour in standard output and interactive environments;
# 3) Keep repeatable execution as much as possible: when you repeat logs, you automatically unmount old logger,
#    Reload a new logger to avoid repeating the same article output.
#
# Note:
# - The "log" here is a pure text log;
# - matplotlib The image cannot be embedded directly into the txt log, so here it is:
#   a) Write in the log a description of "the map is shown";
#   b) Save the map as png file and write the saving path to log;
# - pandas.DataFrame / Series / dict / list , if display()
#   The presentation will also be translated into readable text and written to the same log, to the extent possible.
# ============================================================


# =========================
# 1) Log Path Configuration
# =========================
# Logs are centrally placed under the current experimental output directory, so that the results of the CSV / checkpoint / projections are managed together.


NOTEBOOK_LOG_DIR = os.path.join(OUTPUT_EXPORT_PREFIX, "notebook_logs")


os.makedirs(NOTEBOOK_LOG_DIR, exist_ok=True)


# Use the time stamp to generate the log filename for this run.
# Benefits:
# - New files are generated every time a log is restarted, and no logs from the previous experiment are covered;
# - From the training stage to the final export of the shared path.


NOTEBOOK_LOG_TIME_TAG = datetime.now().strftime("%Y%m%d_%H%M%S")


NOTEBOOK_OUTPUT_LOG_PATH = os.path.join(
    NOTEBOOK_LOG_DIR, f"cell17_and_after_output_{NOTEBOOK_LOG_TIME_TAG}.log"
)


# Saves the image separately to figures subdirectories and writes the image path to the same txt log.


NOTEBOOK_LOG_FIGURE_DIR = os.path.join(NOTEBOOK_LOG_DIR, f"figures_{NOTEBOOK_LOG_TIME_TAG}")


os.makedirs(NOTEBOOK_LOG_FIGURE_DIR, exist_ok=True)


# =========================
# 2) Some basic tool functions
# =========================


def _safe_close_notebook_log_handle():
    """
    Securely closes the handle of the old log file.
    Repeat this log phase before trying to close the old handle and prevent the leaking of the file handle.
    """
    handle = globals().get("_NOTEBOOK_LOG_FILE_HANDLE", None)
    if handle is not None:
        try:
            handle.flush()
            handle.close()
        except Exception:
            pass
    globals()["_NOTEBOOK_LOG_FILE_HANDLE"] = None


def _open_notebook_log_handle(log_path):
    """
    Opens the log file handle (additional mode).
    This is a separate envelope that allows repeats of the log phase.
    """
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    handle = open(log_path, "a", encoding="utf-8")
    globals()["_NOTEBOOK_LOG_FILE_HANDLE"] = handle
    return handle


def _get_notebook_log_handle():
    """
    Take the current global log file handle.
    If the handle does not exist or is closed, press the current NOTEBOOK_OUTPUT_LOG_PATH to reopen.
    """
    handle = globals().get("_NOTEBOOK_LOG_FILE_HANDLE", None)
    if handle is None or getattr(handle, "closed", False):
        handle = _open_notebook_log_handle(NOTEBOOK_OUTPUT_LOG_PATH)
    return handle


def _write_notebook_log_raw(text):
    """
    Original text to txt log without additional formatting.

    Note:
    - There's no extra print to the terminal.
    - Responsibility for writing documents only.
    """
    if text is None:
        return
    handle = _get_notebook_log_handle()
    handle.write(str(text))
    handle.flush()


def write_notebook_log_line(text=""):
    """
    Writes a whole line of text to the log.
    An automatic line break will be added to facilitate the follow-up to grep / search for / manually.
    """
    _write_notebook_log_raw(f"{text}\n")


def notebook_log_section(title):
    """
    Insert a distinct "subsection heading" in the same log.

    Purpose:
    - Mark " Which implementation to start now cell ";
    - To make it easier to locate follow-up training logs, DataFrame output, and misdirected information.
    """
    title = str(title)
    bar = "=" * 100
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    write_notebook_log_line("")
    write_notebook_log_line(bar)
    write_notebook_log_line(f"[{now_str}] {title}")
    write_notebook_log_line(bar)


def _format_object_for_log(obj):
    """
    Converts the object displayed at display() to a string that is suitable for writing the pure text at log as far as possible.

    Dealing with priority:
    1) DataFrame / Series:Converted to table text;
    2) dict / list / tuple / set:Use of pprint beauty;
    3) matplotlib Figure:Recording summary information such as map titles, axes quantities;
    4) Other object: Return to repr(obj).
    """
    try:
        import matplotlib.figure as mpl_figure
    except Exception:
        mpl_figure = None

    if obj is None:
        return "None"

    if isinstance(obj, pd.DataFrame):
        with pd.option_context(
            "display.max_rows",
            None,
            "display.max_columns",
            None,
            "display.width",
            200,
            "display.max_colwidth",
            200,
        ):
            return obj.to_string(index=True)

    if isinstance(obj, pd.Series):
        with pd.option_context(
            "display.max_rows",
            None,
            "display.width",
            200,
            "display.max_colwidth",
            200,
        ):
            return obj.to_string()

    if isinstance(obj, (dict, list, tuple, set)):
        return pprint.pformat(obj, width=140, compact=False, sort_dicts=False)

    if (mpl_figure is not None) and isinstance(obj, mpl_figure.Figure):
        fig_title = ""
        try:
            if getattr(obj, "_suptitle", None) is not None:
                fig_title = obj._suptitle.get_text()
        except Exception:
            fig_title = ""
        return f"<matplotlib.figure.Figure axes={len(obj.axes)} suptitle={fig_title!r}>"

    try:
        return repr(obj)
    except Exception as e:
        return f"<unreprable object: {type(obj).__name__}, error={e}>"


# =========================
# 3) stdout / stderr Double (Tee)
# =========================


class NotebookLogTee(io.TextIOBase):
    """
    A simple tee lieam:
    - One remains on the original stdout / stderr;
    - An additional entry is included in NOTEBOOK_OUTPUT_LOG_PATH.

    The benefits of doing so are:
    - You can still see print in real time in a terminal or interface;
    - All print / traceback will be kept in the unified log.
    """

    def __init__(self, original_stream, stream_name="STDOUT"):
        super().__init__()
        self.original_stream = original_stream
        self.stream_name = stream_name
        self._is_notebook_log_tee = True

    def write(self, s):
        # Retain the original display behaviour notebook
        if self.original_stream is not None:
            self.original_stream.write(s)

        # Write back to the uniform log file
        _write_notebook_log_raw(s)
        return len(s)

    def flush(self):
        if self.original_stream is not None:
            self.original_stream.flush()
        handle = globals().get("_NOTEBOOK_LOG_FILE_HANDLE", None)
        if handle is not None and not getattr(handle, "closed", False):
            handle.flush()

    def isatty(self):
        return False


def _restore_previous_notebook_logger_if_needed():
    """
    If the last logger has been hung, the original stdout / stderr / display / plt.show will be restored here.
    Re-installation of new logger to avoid "same output being repeated several times".
    """
    # Restore stdout
    if getattr(sys.stdout, "_is_notebook_log_tee", False):
        try:
            sys.stdout = sys.stdout.original_stream
        except Exception:
            pass

    # Restore stderr
    if getattr(sys.stderr, "_is_notebook_log_tee", False):
        try:
            sys.stderr = sys.stderr.original_stream
        except Exception:
            pass

    # Restore display
    if globals().get("_NOTEBOOK_LOGGER_DISPLAY_PATCHED", False):
        if "_NOTEBOOK_LOG_ORIGINAL_DISPLAY" in globals():
            globals()["display"] = globals()["_NOTEBOOK_LOG_ORIGINAL_DISPLAY"]
        globals()["_NOTEBOOK_LOGGER_DISPLAY_PATCHED"] = False

    # Restore plt.show
    if globals().get("_NOTEBOOK_LOGGER_PLT_SHOW_PATCHED", False):
        try:
            import matplotlib.pyplot as plt

            if "_NOTEBOOK_LOG_ORIGINAL_PLT_SHOW" in globals():
                plt.show = globals()["_NOTEBOOK_LOG_ORIGINAL_PLT_SHOW"]
        except Exception:
            pass
        globals()["_NOTEBOOK_LOGGER_PLT_SHOW_PATCHED"] = False

    # Close old file handles
    _safe_close_notebook_log_handle()


# =========================
# 4) display() Supplementary log with plt.show()
# =========================


def _patch_display_for_logging():
    """
    Packaging display():
    - The page is still displayed as normal;
    - The text of an object display is also written into the same log.
    """
    try:
        from IPython.display import display as ipy_display
    except Exception:
        return

    original_display = globals().get("display", None)
    if original_display is None:
        original_display = ipy_display

    globals()["_NOTEBOOK_LOG_ORIGINAL_DISPLAY"] = original_display

    def logged_display(*objs, **kwargs):
        # Maintain normal rendering behavior for notebook
        original_display(*objs, **kwargs)

        # And then the text of the summary of objects / will be added to log
        if len(objs) == 0:
            write_notebook_log_line("[display] <no object>")
            return

        write_notebook_log_line("[display] Output objects are as follows:")
        for idx, obj in enumerate(objs, start=1):
            write_notebook_log_line(f"[display][obj_{idx}] type={type(obj).__name__}")
            write_notebook_log_line(_format_object_for_log(obj))
            write_notebook_log_line("-" * 80)

    globals()["display"] = logged_display
    globals()["_NOTEBOOK_LOGGER_DISPLAY_PATCHED"] = True


def _patch_matplotlib_show_for_logging():
    """
    Packaging plt.show():
    - Still displays maps in the current interface;
    - Saves the current to be displayed image to png;
    - and write the image save path to txt log.
    """
    try:
        import matplotlib.pyplot as plt
    except Exception:
        return

    original_show = plt.show
    globals()["_NOTEBOOK_LOG_ORIGINAL_PLT_SHOW"] = original_show

    def logged_show(*args, **kwargs):
        fig_nums = list(plt.get_fignums())

        # Keep all current figure drives and write logs before the true show.
        for local_idx, fig_num in enumerate(fig_nums, start=1):
            try:
                fig = plt.figure(fig_num)
                fig_title = ""
                if getattr(fig, "_suptitle", None) is not None:
                    fig_title = fig._suptitle.get_text()

                fig_path = os.path.join(
                    NOTEBOOK_LOG_FIGURE_DIR,
                    f"figure_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}_{local_idx:02d}.png",
                )
                fig.savefig(fig_path, dpi=200, bbox_inches="tight")
                write_notebook_log_line(
                    f"[figure] Saved Image | fig_num={fig_num} | title={fig_title!r} | path={fig_path}"
                )
            except Exception as e:
                write_notebook_log_line(
                    f"[figure] Failed to save image | fig_num={fig_num} | error={repr(e)}"
                )

        return original_show(*args, **kwargs)

    plt.show = logged_show
    globals()["_NOTEBOOK_LOGGER_PLT_SHOW_PATCHED"] = True


# =========================
# 5) Activate log system
# =========================


def enable_notebook_output_logging():
    """
    Launch of the notebook Harmonized Log system, which will be effective after the current phase.

    Scope of entry into force:
    - print(...) -> Write terminal or interactive interface + to the same txt log
    - Error reporting traceback -> Write terminal or interactive interface + Add to the same txt log
    - display(df / dict / list / series / figure Summary ) -> to the same txt log
    - plt.show() -> Save extra png and write the path to the same txt log
    """
    # Unmount old logger and avoid repeating patch
    _restore_previous_notebook_logger_if_needed()

    # Open a new log file
    _open_notebook_log_handle(NOTEBOOK_OUTPUT_LOG_PATH)

    # Record start
    write_notebook_log_line("#" * 100)
    write_notebook_log_line("# Training output log")
    write_notebook_log_line(f"# start_time = {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    write_notebook_log_line(f"# log_path   = {NOTEBOOK_OUTPUT_LOG_PATH}")
    write_notebook_log_line(f"# figure_dir = {NOTEBOOK_LOG_FIGURE_DIR}")
    write_notebook_log_line("#" * 100)

    # Save original stdout / stderr, followed by tee
    globals()["_NOTEBOOK_LOG_ORIGINAL_STDOUT"] = sys.stdout
    globals()["_NOTEBOOK_LOG_ORIGINAL_STDERR"] = sys.stderr

    sys.stdout = NotebookLogTee(globals()["_NOTEBOOK_LOG_ORIGINAL_STDOUT"], "STDOUT")
    sys.stderr = NotebookLogTee(globals()["_NOTEBOOK_LOG_ORIGINAL_STDERR"], "STDERR")

    # Patch display / plt.show
    _patch_display_for_logging()
    _patch_matplotlib_show_for_logging()

    # Close file handle automatically when registered to exit
    atexit.register(_safe_close_notebook_log_handle)

    # Give this log a general title
    notebook_log_section("The log system has been activated: from the training phase, the same log has been integrated.")

    # Enables direct opening of the log at the current output interface
    print("[RunLog] A uniform output log has been enabled.")
    print("[RunLog] log_path   =", NOTEBOOK_OUTPUT_LOG_PATH)
    print("[RunLog] figure_dir =", NOTEBOOK_LOG_FIGURE_DIR)


# Start immediately.
# As long as the log is enabled, follow-up training and export output will automatically fall into the same log.


enable_notebook_output_logging()


# Marks the current operating phase in the uniform log.


# ===== Run baseline =====
# Marks the current operating phase in the uniform log.


# Marks the current operating phase in the uniform log.


# Marks the current operating phase in the uniform log.


notebook_log_section("Seed (lru / transformer / lstm)")


if not should_run_multi_seed_for_model(MODEL_NAME):
    print(f"[SKIP] Current active model = {MODEL_NAME},Not implemented more than seed.")
else:
    SEEDS_TO_RUN = list(MULTI_SEEDS)
    dataset_ms = build_raw_dataset(
        DATASET_NAME, include_time=INCLUDE_TIME, T=T_MAX, seed=RANDOM_SEED
    )
    dataloaders_ms = dataset_ms.raw_dataloaders
    steps_per_epoch_ms = int(np.ceil(dataloaders_ms["train"].size / BATCH_SIZE))
    if USE_FIXED_EPOCHS:
        num_steps_run_ms = int(TARGET_EPOCHS * steps_per_epoch_ms)
    else:
        num_steps_run_ms = int(NUM_STEPS)
    effective_warmup_steps_ms = int(max(1, WARMUP_EPOCHS * steps_per_epoch_ms))
    total_epochs_run_ms = int(np.ceil(num_steps_run_ms / max(steps_per_epoch_ms, 1)))
    print(
        f"multi-seed train plan => steps_per_epoch={steps_per_epoch_ms}, warmup_steps={effective_warmup_steps_ms}, num_steps_run={num_steps_run_ms}, total_epochs={total_epochs_run_ms}, use_early_stopping={USE_EARLY_STOPPING}"
    )
    multi_seed_ds_dir = get_presplit_cache_dir(
        data_dir=DATA_DIR,
        dataset_name=DATASET_NAME,
        feature_model_tag=FEATURE_MODEL_TAG,
        feature_selection_tag=FEATURE_SELECTION_TAG,
        file_tag=FILE_TAG,
    )
    idx_train_pkl_ms = os.path.join(multi_seed_ds_dir, "idx_train.pkl")
    idx_val_pkl_ms = os.path.join(multi_seed_ds_dir, "idx_val.pkl")
    idx_test_pkl_ms = os.path.join(multi_seed_ds_dir, "idx_test.pkl")
    print("[multi_seed] presplit ds_dir =", multi_seed_ds_dir)
    audio_ids_train_ms = np.asarray(pickle.load(open(idx_train_pkl_ms, "rb"))).astype(int)
    audio_ids_val_ms = np.asarray(pickle.load(open(idx_val_pkl_ms, "rb"))).astype(int)
    audio_ids_test_ms = np.asarray(pickle.load(open(idx_test_pkl_ms, "rb"))).astype(int)
    seed_epoch_rows = []
    seed_best_rows = []
    multi_run_contexts = []
    model_name_ms = MODEL_NAME
    model_cfg_ms = dict(DEFAULT_MODEL_CONFIG[model_name_ms])
    if model_name_ms == "lru":
        base_lr_ms = LR_LRU
    elif model_name_ms == "transformer":
        base_lr_ms = LR_TRANSFORMER
    elif model_name_ms == "lstm":
        base_lr_ms = LR_LSTM
    else:
        raise ValueError(f"Currently multiple seed main processes do not support models: {model_name_ms}")
    for seed_ms in SEEDS_TO_RUN:
        print(f"\n[MultiSeed] start model={model_name_ms} seed={seed_ms}")
        model_ms, state_ms = create_ssm_model(
            model_name_ms, dataset_ms.data_dim, dataset_ms.label_dim, model_cfg_ms, seed=seed_ms
        )
        train_result_ms = train_ssm_model(
            model_name=model_name_ms,
            model=model_ms,
            state=state_ms,
            dataloaders=dataloaders_ms,
            lr=base_lr_ms,
            batch_size=BATCH_SIZE,
            num_steps=num_steps_run_ms,
            print_steps=PRINT_STEPS,
            early_stopping_steps=EARLY_STOPPING_STEPS,
            warmup_steps=effective_warmup_steps_ms,
            cosine_alpha=COSINE_ALPHA,
            seed=seed_ms,
            dataset_name=DATASET_NAME,
            epoch_selection_objective=EPOCH_SELECTION_OBJECTIVE,
            audio_ids_val=audio_ids_val_ms,
            use_early_stopping=USE_EARLY_STOPPING,
        )
        for em in train_result_ms["epoch_trace"]:
            seed_epoch_rows.append(
                {
                    "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    "dataset": DATASET_NAME,
                    "paper_dataset": paper_dataset_name(DATASET_NAME),
                    "model": model_name_ms,
                    "seed": int(seed_ms),
                    "epoch": int(em["epoch"]),
                    "step": int(em["step"]),
                    "loss": float(em["loss"]),
                    "lr": float(em["lr"]),
                    "train_segment_rmse": float(em["train_segment_rmse"]),
                    "train_segment_mae": float(em["train_segment_mae"]),
                    "val_segment_rmse": float(em["val_segment_rmse"]),
                    "val_segment_mae": float(em["val_segment_mae"]),
                    "val_segment_r2": float(em["val_segment_r2"]),
                    "val_audio_rmse": float(em["val_audio_rmse"]),
                    "val_audio_mae": float(em["val_audio_mae"]),
                    "val_audio_r2": float(em["val_audio_r2"]),
                    "epoch_selection_objective": str(
                        em.get("epoch_selection_objective", EPOCH_SELECTION_OBJECTIVE)
                    ),
                    "val_selection_score": float(em.get("val_selection_score", np.nan)),
                    "is_best_epoch": int(em.get("is_best_epoch", 0)),
                    "is_selected_epoch": int(em.get("is_selected_epoch", 0)),
                    "selection_policy": str(
                        em.get("selection_policy", "last_epoch_or_train_loss_early_stop")
                    ),
                    "selected_by": str(
                        em.get(
                            "selected_by", "last_epoch_or_train_loss_early_stop_no_test_selection"
                        )
                    ),
                    "val_semantics": str(em.get("val_semantics", "fold_validation")),
                    "early_stopping_monitor": str(em.get("early_stopping_monitor", "train_loss")),
                    "early_stopping_used": int(em.get("early_stopping_used", 0)),
                    "test_monitor_used_for_selection": int(
                        em.get("test_monitor_used_for_selection", 0)
                    ),
                    "epoch_train_loss": float(em.get("epoch_train_loss", np.nan)),
                    "best_train_loss_for_stop": float(em.get("best_train_loss_for_stop", np.nan)),
                    "train_loss_improved": int(em.get("train_loss_improved", 0)),
                    "no_improve_epochs": int(em.get("no_improve_epochs", 0)),
                    "stopped_early": int(em.get("stopped_early", 0)),
                    "stop_reason": str(em.get("stop_reason", "")),
                    "run_dir": train_result_ms["run_dir"],
                }
            )
        selected_epoch_ms = int(train_result_ms["selected_epoch"])
        selected_by_ms = str(
            train_result_ms.get(
                "selected_by", "last_epoch_or_train_loss_early_stop_no_test_selection"
            )
        )
        selection_policy_ms = str(
            train_result_ms.get("selection_policy", "last_epoch_or_train_loss_early_stop")
        )
        test_monitor_used_for_selection_ms = int(
            train_result_ms.get("test_monitor_used_for_selection", 0)
        )
        early_stopping_monitor_ms = str(train_result_ms.get("early_stopping_monitor", "train_loss"))
        early_stopping_used_ms = int(train_result_ms.get("early_stopping_used", 0))
        stopped_early_ms = int(train_result_ms.get("stopped_early", 0))
        stop_reason_ms = str(train_result_ms.get("stop_reason", "max_steps_reached"))
        selected_pipeline_ms = evaluate_checkpoint_regression_pipeline(
            model=train_result_ms["selected_model"],
            state=train_result_ms["selected_state"],
            dataloaders=dataloaders_ms,
            batch_size=BATCH_SIZE,
            seed_base=int(seed_ms) + 9000 + int(selected_epoch_ms),
            audio_ids_train=audio_ids_train_ms,
            audio_ids_val=audio_ids_val_ms,
            audio_ids_test=audio_ids_test_ms,
            run_test=EVAL_OFFICIAL_TEST,
            audio_agg_method=AUDIO_AGG_PRIMARY_METHOD,
            audio_trim_ratio=AUDIO_AGG_TRIM_RATIO,
        )
        print(
            f"[MultiSeed] seed={seed_ms} selected_epoch={selected_epoch_ms} selected_by={selected_by_ms} selection_policy={selection_policy_ms} test_monitor_used_for_selection={test_monitor_used_for_selection_ms} early_stopping_monitor={early_stopping_monitor_ms} early_stopping_used={early_stopping_used_ms} stopped_early={stopped_early_ms} stop_reason={stop_reason_ms}"
        )
        row = {
            "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "dataset": DATASET_NAME,
            "paper_dataset": paper_dataset_name(DATASET_NAME),
            "model": model_name_ms,
            "split_protocol": "cv_fold_train_val_train_loss_stop_last_epoch",
            "train_semantics": "fold_train",
            "val_semantics": "fold_validation",
            "test_semantics": "not_loaded",
            "seed": int(seed_ms),
            "selected_epoch": int(selected_epoch_ms),
            "selection_policy": str(selection_policy_ms),
            "selected_by": str(selected_by_ms),
            "test_monitor_used_for_selection": int(test_monitor_used_for_selection_ms),
            "early_stopping_monitor": str(early_stopping_monitor_ms),
            "early_stopping_used": int(early_stopping_used_ms),
            "stopped_early": int(stopped_early_ms),
            "stop_reason": str(stop_reason_ms),
            "val_segment_rmse": float(selected_pipeline_ms["val_segment_metrics"]["rmse"]),
            "val_segment_mae": float(selected_pipeline_ms["val_segment_metrics"]["mae"]),
            "val_segment_r2": float(selected_pipeline_ms["val_segment_metrics"]["r2"]),
            "val_segment_pearson": float(selected_pipeline_ms["val_segment_metrics"]["pearson"]),
            "val_audio_rmse": float(selected_pipeline_ms["val_audio_metrics"]["metrics"]["rmse"]),
            "val_audio_mae": float(selected_pipeline_ms["val_audio_metrics"]["metrics"]["mae"]),
            "val_audio_r2": float(selected_pipeline_ms["val_audio_metrics"]["metrics"]["r2"]),
            "val_audio_pearson": float(
                selected_pipeline_ms["val_audio_metrics"]["metrics"]["pearson"]
            ),
        }
        if EVAL_OFFICIAL_TEST and selected_pipeline_ms.get("test_audio_metrics") is not None:
            row.update(
                {
                    "test_segment_rmse": float(
                        selected_pipeline_ms["test_segment_metrics"]["rmse"]
                    ),
                    "test_segment_mae": float(selected_pipeline_ms["test_segment_metrics"]["mae"]),
                    "test_segment_r2": float(selected_pipeline_ms["test_segment_metrics"]["r2"]),
                    "test_segment_pearson": float(
                        selected_pipeline_ms["test_segment_metrics"]["pearson"]
                    ),
                    "test_audio_rmse": float(
                        selected_pipeline_ms["test_audio_metrics"]["metrics"]["rmse"]
                    ),
                    "test_audio_mae": float(
                        selected_pipeline_ms["test_audio_metrics"]["metrics"]["mae"]
                    ),
                    "test_audio_r2": float(
                        selected_pipeline_ms["test_audio_metrics"]["metrics"]["r2"]
                    ),
                    "test_audio_pearson": float(
                        selected_pipeline_ms["test_audio_metrics"]["metrics"]["pearson"]
                    ),
                }
            )
        seed_best_rows.append(row)
        multi_run_contexts.append(
            {
                "dataset": DATASET_NAME,
                "paper_dataset": paper_dataset_name(DATASET_NAME),
                "model": model_name_ms,
                "seed": int(seed_ms),
                "selected_epoch": int(selected_epoch_ms),
                "selection_policy": str(selection_policy_ms),
                "selected_by": str(selected_by_ms),
                "test_monitor_used_for_selection": int(test_monitor_used_for_selection_ms),
                "early_stopping_monitor": str(early_stopping_monitor_ms),
                "early_stopping_used": int(early_stopping_used_ms),
                "stopped_early": int(stopped_early_ms),
                "stop_reason": str(stop_reason_ms),
                "selected_pipeline": selected_pipeline_ms,
                "audio_ids_test": None if not EVAL_OFFICIAL_TEST else audio_ids_test_ms,
                "run_dir": train_result_ms["run_dir"],
            }
        )
    seed_epoch_df = pd.DataFrame(seed_epoch_rows)
    seed_best_df = pd.DataFrame(seed_best_rows)
    export_prefix_ms = os.path.join(OUTPUT_EXPORT_PREFIX, f"{DATASET_NAME}_multiseed")
    os.makedirs(OUTPUT_EXPORT_PREFIX, exist_ok=True)
    epoch_csv_ms = export_prefix_ms + "_epoch_trace.csv"
    best_csv_ms = export_prefix_ms + "_best_metrics.csv"
    if len(seed_epoch_df) > 0:
        seed_epoch_df.to_csv(epoch_csv_ms, index=False, encoding="utf-8-sig")
        print("epoch trace CSV saved to:", epoch_csv_ms)
    if len(seed_best_df) > 0:
        numeric_cols = [
            "val_segment_rmse",
            "val_segment_mae",
            "val_segment_r2",
            "val_segment_pearson",
            "val_audio_rmse",
            "val_audio_mae",
            "val_audio_r2",
            "val_audio_pearson",
        ]
        if EVAL_OFFICIAL_TEST:
            numeric_cols.extend(
                [
                    "test_segment_rmse",
                    "test_segment_mae",
                    "test_segment_r2",
                    "test_segment_pearson",
                    "test_audio_rmse",
                    "test_audio_mae",
                    "test_audio_r2",
                    "test_audio_pearson",
                ]
            )
        summary_rows = []
        for model_name_ms in sorted(seed_best_df["model"].unique()):
            sub = seed_best_df[seed_best_df["model"] == model_name_ms].copy()
            mean_row = {col: "" for col in seed_best_df.columns}
            var_row = {col: "" for col in seed_best_df.columns}
            mean_row["time"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            mean_row["dataset"] = DATASET_NAME
            mean_row["model"] = model_name_ms
            mean_row["seed"] = "mean"
            var_row["time"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            var_row["dataset"] = DATASET_NAME
            var_row["model"] = model_name_ms
            var_row["seed"] = "variance"
            for col in numeric_cols:
                vals = sub[col].astype(float).values
                mean_row[col] = float(np.mean(vals))
                var_row[col] = float(np.var(vals))
            summary_rows.extend([mean_row, var_row])
        out_best_df = pd.concat([seed_best_df, pd.DataFrame(summary_rows)], ignore_index=True)
        out_best_df.to_csv(best_csv_ms, index=False, encoding="utf-8-sig")
        print("best metrics CSV saved to:", best_csv_ms)
        display(out_best_df.tail(10))
    LAST_MULTI_RUN_CONTEXT = multi_run_contexts


# Marks the current operating phase in the uniform log.


notebook_log_section("Export audio-level Forecast and Summary Results")


# ===== 12. Export of summary results: by default val_audio; test optional =====


contexts = []


if (
    ("LAST_MULTI_RUN_CONTEXT" in globals())
    and isinstance(LAST_MULTI_RUN_CONTEXT, list)
    and (len(LAST_MULTI_RUN_CONTEXT) > 0)
):
    contexts = LAST_MULTI_RUN_CONTEXT
    print(f"[PostExport] Use multi-seed context, number ={len(contexts)}")
elif "LAST_SINGLE_RUN_CONTEXT" in globals():
    contexts = [LAST_SINGLE_RUN_CONTEXT]
    print("[PostExport] Use single seed context")
else:
    print("[PostExport] If no available context has been detected, please run a single model or multi-seed cell.")


def _safe_get_audio_method_block(audio_metric_result, method_name):
    """
    Compatibility with old and new structures:
    - New structure: audio_metric_result["all_methods"][method_name]
    - Old structure: only current main aggregate results
    """
    if audio_metric_result is None:
        return None

    if isinstance(audio_metric_result, dict) and ("all_methods" in audio_metric_result):
        return audio_metric_result["all_methods"].get(method_name)

    # Compatibility with old structure: No all_methods, only return to the group primary
    primary_method = str(audio_metric_result.get("aggregation_method", "mean")).strip().lower()
    if method_name == primary_method:
        return {
            "sorted_audio_ids": np.asarray(audio_metric_result.get("sorted_audio_ids", [])),
            "y_true_audio": np.asarray(audio_metric_result.get("y_true_audio", [])),
            "y_pred_audio": np.asarray(audio_metric_result.get("y_pred_audio", [])),
            "metrics": dict(audio_metric_result.get("metrics", {})),
        }
    return None


def _empty_metric_dict():
    return {
        "rmse": np.nan,
        "mae": np.nan,
        "r2": np.nan,
        "pearson": np.nan,
    }


def _flatten_metric_block(prefix, metric_block):
    """
    A metrics display of method in a single-store dictionary, easy to write summary CSV.
    prefix For example:
      - "val_audio_mean"
      - "test_audio_trimmed_mean"
    """
    metrics = _empty_metric_dict()
    if metric_block is not None and isinstance(metric_block, dict):
        metrics_raw = metric_block.get("metrics", {})
        if isinstance(metrics_raw, dict):
            metrics.update(metrics_raw)

    return {
        f"{prefix}_rmse": float(metrics["rmse"]) if pd.notna(metrics["rmse"]) else np.nan,
        f"{prefix}_mae": float(metrics["mae"]) if pd.notna(metrics["mae"]) else np.nan,
        f"{prefix}_r2": float(metrics["r2"]) if pd.notna(metrics["r2"]) else np.nan,
        f"{prefix}_pearson": float(metrics["pearson"]) if pd.notna(metrics["pearson"]) else np.nan,
    }


def build_audio_prediction_df(contexts, split="test"):
    """
    Export audio-level forecast details.
    Each audio corresponds to three lines (mean/ median/trimmed_mean), which facilitates reprocessing comparisons.
    """
    split = str(split).strip().lower()
    if split not in {"val", "test"}:
        raise ValueError(f"split Must be val or test, currently received: {split}")

    rows = []
    for ctx in contexts:
        ds_name = str(ctx["dataset"])
        md_name = str(ctx["model"])
        sd = int(ctx["seed"])
        selected_epoch = int(ctx["selected_epoch"])
        pipe = ctx["selected_pipeline"]

        audio_metric_result = pipe.get(f"{split}_audio_metrics")
        if audio_metric_result is None:
            continue

        primary_method = str(audio_metric_result.get("aggregation_method", "mean"))
        trim_ratio = float(
            audio_metric_result.get("trim_ratio", globals().get("AUDIO_AGG_TRIM_RATIO", 0.10))
        )

        for method_name in ["mean", "median", "trimmed_mean"]:
            block = _safe_get_audio_method_block(audio_metric_result, method_name)
            if block is None:
                continue

            sorted_audio_ids = np.asarray(block.get("sorted_audio_ids", []))
            y_true_audio = np.asarray(block.get("y_true_audio", []))
            y_pred_audio = np.asarray(block.get("y_pred_audio", []))

            for aid, y_true, y_pred in zip(sorted_audio_ids, y_true_audio, y_pred_audio):
                rows.append(
                    {
                        "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                        "dataset": ds_name,
                        "paper_dataset": paper_dataset_name(ds_name),
                        "model": md_name,
                        "seed": sd,
                        "selected_epoch": selected_epoch,
                        "split": split,
                        "agg_method": method_name,
                        "is_primary_agg": int(method_name == primary_method),
                        "trim_ratio": float(trim_ratio),
                        "audio_id": int(aid),
                        "true_mmse": float(y_true),
                        "pred_mmse": float(y_pred),
                        "squared_error": float((float(y_pred) - float(y_true)) ** 2),
                        "abs_error": float(abs(float(y_pred) - float(y_true))),
                    }
                )

    return pd.DataFrame(rows)


def build_context_summary_df(contexts, include_test=False):
    """
    Scale the core indicators for each context (each seed / model) into one row.

    Default:
    - Only summary of results (historical column *)
    - include_test=True , and then the test column will be rolled out together
    """
    rows = []
    for ctx in contexts:
        pipe = ctx["selected_pipeline"]

        row = {
            "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "dataset": str(ctx["dataset"]),
            "paper_dataset": paper_dataset_name(str(ctx["dataset"])),
            "model": str(ctx["model"]),
            "seed": int(ctx["seed"]),
            "selected_epoch": int(ctx["selected_epoch"]),
        }

        # ===== val segment-level =====
        if pipe.get("val_segment_metrics") is not None:
            row.update(
                {
                    "val_segment_rmse": float(pipe["val_segment_metrics"]["rmse"]),
                    "val_segment_mae": float(pipe["val_segment_metrics"]["mae"]),
                    "val_segment_r2": float(pipe["val_segment_metrics"]["r2"]),
                    "val_segment_pearson": float(pipe["val_segment_metrics"]["pearson"]),
                }
            )
        else:
            row.update(
                {
                    "val_segment_rmse": np.nan,
                    "val_segment_mae": np.nan,
                    "val_segment_r2": np.nan,
                    "val_segment_pearson": np.nan,
                }
            )

        # ===== val audio-level =====
        val_audio_metric_result = pipe.get("val_audio_metrics")
        if val_audio_metric_result is None:
            row.update(
                {
                    "val_audio_primary_method": np.nan,
                    "val_audio_trim_ratio": np.nan,
                    "val_audio_rmse_primary": np.nan,
                    "val_audio_mae_primary": np.nan,
                    "val_audio_r2_primary": np.nan,
                    "val_audio_pearson_primary": np.nan,
                }
            )
            for method_name in ["mean", "median", "trimmed_mean"]:
                row.update(_flatten_metric_block(f"val_audio_{method_name}", None))
        else:
            primary_method = str(val_audio_metric_result.get("aggregation_method", "mean"))
            trim_ratio = float(
                val_audio_metric_result.get(
                    "trim_ratio", globals().get("AUDIO_AGG_TRIM_RATIO", 0.10)
                )
            )
            primary_metrics = val_audio_metric_result.get("metrics", _empty_metric_dict())

            row.update(
                {
                    "val_audio_primary_method": primary_method,
                    "val_audio_trim_ratio": float(trim_ratio),
                    "val_audio_rmse_primary": float(primary_metrics.get("rmse", np.nan)),
                    "val_audio_mae_primary": float(primary_metrics.get("mae", np.nan)),
                    "val_audio_r2_primary": float(primary_metrics.get("r2", np.nan)),
                    "val_audio_pearson_primary": float(primary_metrics.get("pearson", np.nan)),
                }
            )

            for method_name in ["mean", "median", "trimmed_mean"]:
                block = _safe_get_audio_method_block(val_audio_metric_result, method_name)
                row.update(_flatten_metric_block(f"val_audio_{method_name}", block))

        # ===== test(== sync, corrected by elderman ==
        if include_test:
            if pipe.get("test_segment_metrics") is not None:
                row.update(
                    {
                        "test_segment_rmse": float(pipe["test_segment_metrics"]["rmse"]),
                        "test_segment_mae": float(pipe["test_segment_metrics"]["mae"]),
                        "test_segment_r2": float(pipe["test_segment_metrics"]["r2"]),
                        "test_segment_pearson": float(pipe["test_segment_metrics"]["pearson"]),
                    }
                )
            else:
                row.update(
                    {
                        "test_segment_rmse": np.nan,
                        "test_segment_mae": np.nan,
                        "test_segment_r2": np.nan,
                        "test_segment_pearson": np.nan,
                    }
                )

            test_audio_metric_result = pipe.get("test_audio_metrics")
            if test_audio_metric_result is None:
                row.update(
                    {
                        "test_audio_primary_method": np.nan,
                        "test_audio_trim_ratio": np.nan,
                        "test_audio_rmse_primary": np.nan,
                        "test_audio_mae_primary": np.nan,
                        "test_audio_r2_primary": np.nan,
                        "test_audio_pearson_primary": np.nan,
                    }
                )
                for method_name in ["mean", "median", "trimmed_mean"]:
                    row.update(_flatten_metric_block(f"test_audio_{method_name}", None))
            else:
                primary_method = str(test_audio_metric_result.get("aggregation_method", "mean"))
                trim_ratio = float(
                    test_audio_metric_result.get(
                        "trim_ratio", globals().get("AUDIO_AGG_TRIM_RATIO", 0.10)
                    )
                )
                primary_metrics = test_audio_metric_result.get("metrics", _empty_metric_dict())

                row.update(
                    {
                        "test_audio_primary_method": primary_method,
                        "test_audio_trim_ratio": float(trim_ratio),
                        "test_audio_rmse_primary": float(primary_metrics.get("rmse", np.nan)),
                        "test_audio_mae_primary": float(primary_metrics.get("mae", np.nan)),
                        "test_audio_r2_primary": float(primary_metrics.get("r2", np.nan)),
                        "test_audio_pearson_primary": float(primary_metrics.get("pearson", np.nan)),
                    }
                )

                for method_name in ["mean", "median", "trimmed_mean"]:
                    block = _safe_get_audio_method_block(test_audio_metric_result, method_name)
                    row.update(_flatten_metric_block(f"test_audio_{method_name}", block))

        rows.append(row)

    return pd.DataFrame(rows)


def build_seed_metric_df(contexts, split="test"):
    """
    Export audio-level indicators for each seed x each polymer method.
    Focused on rmse to facilitate follow-up to the 5-seed average RMSE summary.
    """
    split = str(split).strip().lower()
    if split not in {"val", "test"}:
        raise ValueError(f"split Must be val or test, currently received: {split}")

    rows = []
    for ctx in contexts:
        ds_name = str(ctx["dataset"])
        md_name = str(ctx["model"])
        sd = int(ctx["seed"])
        selected_epoch = int(ctx["selected_epoch"])
        pipe = ctx["selected_pipeline"]

        audio_metric_result = pipe.get(f"{split}_audio_metrics")
        if audio_metric_result is None:
            continue

        primary_method = str(audio_metric_result.get("aggregation_method", "mean"))
        trim_ratio = float(
            audio_metric_result.get("trim_ratio", globals().get("AUDIO_AGG_TRIM_RATIO", 0.10))
        )

        for method_name in ["mean", "median", "trimmed_mean"]:
            block = _safe_get_audio_method_block(audio_metric_result, method_name)
            if block is None:
                continue

            metrics = _empty_metric_dict()
            metrics_raw = block.get("metrics", {})
            if isinstance(metrics_raw, dict):
                metrics.update(metrics_raw)

            rows.append(
                {
                    "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    "dataset": ds_name,
                    "paper_dataset": paper_dataset_name(ds_name),
                    "model": md_name,
                    "seed": sd,
                    "selected_epoch": selected_epoch,
                    "split": split,
                    "agg_method": method_name,
                    "is_primary_agg": int(method_name == primary_method),
                    "trim_ratio": float(trim_ratio),
                    "rmse": float(metrics["rmse"]) if pd.notna(metrics["rmse"]) else np.nan,
                    "mae": float(metrics["mae"]) if pd.notna(metrics["mae"]) else np.nan,
                    "r2": float(metrics["r2"]) if pd.notna(metrics["r2"]) else np.nan,
                    "pearson": (
                        float(metrics["pearson"]) if pd.notna(metrics["pearson"]) else np.nan
                    ),
                }
            )

    return pd.DataFrame(rows)


def build_seed_mean_rmse_df(seed_metric_df):
    """
    By dataset / model / agg_method, do multi-seed average RMSE.
    If you're currently five random seeds, here n_seeds should show five.
    """
    if seed_metric_df is None or len(seed_metric_df) == 0:
        return pd.DataFrame(
            columns=[
                "dataset",
                "model",
                "split",
                "agg_method",
                "n_seeds",
                "mean_rmse",
                "std_rmse",
                "min_rmse",
                "max_rmse",
            ]
        )

    out_df = (
        seed_metric_df.groupby(["dataset", "model", "split", "agg_method"], as_index=False)
        .agg(
            n_seeds=("seed", "nunique"),
            mean_rmse=("rmse", "mean"),
            std_rmse=("rmse", "std"),
            min_rmse=("rmse", "min"),
            max_rmse=("rmse", "max"),
            mean_mae=("mae", "mean"),
            mean_r2=("r2", "mean"),
            mean_pearson=("pearson", "mean"),
        )
        .sort_values(["dataset", "model", "split", "agg_method"])
        .reset_index(drop=True)
    )

    return out_df


if len(contexts) > 0:
    post_prefix = os.path.join(OUTPUT_EXPORT_PREFIX, f"{DATASET_NAME}_posthoc")
    os.makedirs(OUTPUT_EXPORT_PREFIX, exist_ok=True)

    # ===== Default lead: official_test_monitor (Retain val_* filename) =====
    val_audio_pred_df = build_audio_prediction_df(contexts, split="val")
    summary_df = build_context_summary_df(contexts, include_test=EVAL_OFFICIAL_TEST)
    val_seed_metric_df = build_seed_metric_df(contexts, split="val")
    val_seed_mean_rmse_df = build_seed_mean_rmse_df(val_seed_metric_df)

    val_audio_pred_csv = post_prefix + "_val_audio_predictions_all_aggs.csv"
    summary_csv = post_prefix + "_summary_val_focus.csv"
    val_seed_metric_csv = post_prefix + "_val_seed_rmse_all_aggs.csv"
    val_seed_mean_rmse_csv = post_prefix + "_val_seed_rmse_mean_all_aggs.csv"

    val_audio_pred_df.to_csv(val_audio_pred_csv, index=False, encoding="utf-8-sig")
    summary_df.to_csv(summary_csv, index=False, encoding="utf-8-sig")
    val_seed_metric_df.to_csv(val_seed_metric_csv, index=False, encoding="utf-8-sig")
    val_seed_mean_rmse_df.to_csv(val_seed_mean_rmse_csv, index=False, encoding="utf-8-sig")

    print("[PostExport] fold validation audio prediction CSV saved to:", val_audio_pred_csv)
    print("[PostExport] summary CSV saved to:", summary_csv)
    print("[PostExport] val seed RMSE CSV saved to:", val_seed_metric_csv)
    print("[PostExport] val seed mean RMSE CSV saved to:", val_seed_mean_rmse_csv)

    print("\n[PostExport] summary_df")
    display(summary_df)

    print("\n[PostExport] val seed RMSE by aggregation method")
    display(
        val_seed_metric_df[
            ["dataset", "model", "seed", "agg_method", "rmse", "mae", "r2", "pearson"]
        ]
        .sort_values(["dataset", "model", "seed", "agg_method"])
        .reset_index(drop=True)
    )

    print("\n[PostExport] val aggregation overview (multi-seed mean RMSE)")
    display(
        val_seed_mean_rmse_df[
            [
                "dataset",
                "model",
                "split",
                "agg_method",
                "n_seeds",
                "mean_rmse",
                "std_rmse",
                "min_rmse",
                "max_rmse",
            ]
        ]
    )

    # ===== test Export ===== only on switch open
    if EVAL_OFFICIAL_TEST:
        test_audio_pred_df = build_audio_prediction_df(contexts, split="test")
        test_seed_metric_df = build_seed_metric_df(contexts, split="test")
        test_seed_mean_rmse_df = build_seed_mean_rmse_df(test_seed_metric_df)

        test_audio_pred_csv = post_prefix + "_test_audio_predictions_all_aggs.csv"
        test_seed_metric_csv = post_prefix + "_test_seed_rmse_all_aggs.csv"
        test_seed_mean_rmse_csv = post_prefix + "_test_seed_rmse_mean_all_aggs.csv"

        test_audio_pred_df.to_csv(test_audio_pred_csv, index=False, encoding="utf-8-sig")
        test_seed_metric_df.to_csv(test_seed_metric_csv, index=False, encoding="utf-8-sig")
        test_seed_mean_rmse_df.to_csv(test_seed_mean_rmse_csv, index=False, encoding="utf-8-sig")

        print("[PostExport] test audio prediction CSV saved to:", test_audio_pred_csv)
        print("[PostExport] test seed RMSE CSV saved to:", test_seed_metric_csv)
        print("[PostExport] test seed mean RMSE CSV saved to:", test_seed_mean_rmse_csv)

        print("\n[PostExport] test seed RMSE by aggregation method")
        display(
            test_seed_metric_df[
                ["dataset", "model", "seed", "agg_method", "rmse", "mae", "r2", "pearson"]
            ]
            .sort_values(["dataset", "model", "seed", "agg_method"])
            .reset_index(drop=True)
        )

        print("\n[PostExport] test aggregation overview (multi-seed mean RMSE)")
        display(
            test_seed_mean_rmse_df[
                [
                    "dataset",
                    "model",
                    "split",
                    "agg_method",
                    "n_seeds",
                    "mean_rmse",
                    "std_rmse",
                    "min_rmse",
                    "max_rmse",
                ]
            ]
        )
