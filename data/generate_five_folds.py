"""Build MMSE cross-validation splits and define their on-disk format."""

import argparse
import fcntl
import hashlib
import json
import math
import os
import re
import tempfile
from contextlib import contextmanager
from pathlib import Path

DATASETS = ("ADReSS-IS2020", "ADReSSo21", "Pitt", "PROCESS-2")
FOLDS = (1, 2, 3, 4, 5)
LAYERS = range(1, 13)
SEEDS = (401, 402, 403, 404, 405)
MODEL_TAG = "CPFT_lr5e-5_epo5"
FEATURE_TAGS = {"frozen": "whisper_small", "cpft": f"{MODEL_TAG}_s3_maskoff1_ft"}


def dataset_key(value):
    key = {"ADReSS": "ADReSS-IS2020", "ADReSSo": "ADReSSo21", "DB": "Pitt"}.get(value, value)
    if key not in DATASETS:
        raise ValueError(f"Unknown dataset {value!r}. Use {', '.join(DATASETS)} or DB.")
    return key


def natural_key(value):
    return tuple((1, int(x)) if x.isdigit() else (0, x.lower())
                 for x in re.findall(r"\d+|\D+", Path(str(value)).name))


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                     prefix=f".{path.name}.", delete=False) as stream:
        temporary = Path(stream.name)
        try:
            json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
            stream.write("\n")
            stream.close()
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)


def fingerprint(value):
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def selection(method, layer, unfreeze):
    return f"single{layer}" if method == "frozen" else f"single{layer}_unfree{unfreeze}"


def file_tag(layer):
    return f"whisper_single{layer}_0.3_30s"


def split_dir(work, dataset):
    return work / "split" / dataset


def feature_dir(work, dataset, method, layer, unfreeze, fold):
    directory = work / "feature_tensor" / dataset / FEATURE_TAGS[method] / selection(method, layer, unfreeze)
    return directory if method == "frozen" else directory / f"fold{fold}"


def result_dir(work, dataset, method, layer, unfreeze):
    return work / "outputs" / dataset / FEATURE_TAGS[method] / "lru" / selection(method, layer, unfreeze)


def checkpoint_dir(work, dataset, layer, unfreeze, fold):
    return work / "checkpoints" / dataset / MODEL_TAG / selection("cpft", layer, unfreeze) / f"fold{fold}"


def read_fold(work, dataset, fold):
    folder = split_dir(work, dataset)
    cohort = read_json(folder / "cohort.json")
    manifest = read_json(folder / f"fold{fold}.json")
    if (cohort["dataset"] != dataset or manifest["dataset"] != dataset
            or manifest["fold"] != fold or manifest.get("total_folds") != len(FOLDS)):
        raise ValueError("The split metadata does not match the requested dataset/fold.")
    if fingerprint(cohort["entries"]) != manifest["cohort_id"] or cohort["cohort_id"] != manifest["cohort_id"]:
        raise ValueError("The fold and cohort files describe different input data.")
    entries = {row["audio_id"]: row for row in cohort["entries"]}
    train_ids, val_ids = set(manifest["train_audio_ids"]), set(manifest["val_audio_ids"])
    if (not train_ids or not val_ids or train_ids & val_ids or train_ids | val_ids != entries.keys()
            or len(train_ids) != len(manifest["train_audio_ids"])
            or len(val_ids) != len(manifest["val_audio_ids"])):
        raise ValueError("Fold audio IDs fail the coverage or disjointness check.")
    manifest["train"] = [entries[i] for i in sorted(train_ids)]
    manifest["val"] = [entries[i] for i in sorted(val_ids)]
    if dataset == "Pitt":
        train_subjects = {row["subject_id"] for row in manifest["train"]}
        val_subjects = {row["subject_id"] for row in manifest["val"]}
        if train_subjects & val_subjects:
            raise ValueError("A Pitt subject occurs in both parts of the fold.")
        heldout_subjects = set(cohort["heldout_subjects"])
        if heldout_subjects & (train_subjects | val_subjects):
            raise ValueError("An official held-out Pitt subject occurs in cross-validation.")
    return cohort, manifest


def check_all_folds(work, dataset):
    validation_audio = set()
    validation_subjects = set()
    for fold_id in FOLDS:
        cohort, fold = read_fold(work, dataset, fold_id)
        ids = set(fold["val_audio_ids"])
        if validation_audio & ids:
            raise ValueError(f"Validation recordings repeat across folds for {dataset}.")
        validation_audio.update(ids)
        if dataset == "Pitt":
            subjects = {row["subject_id"] for row in fold["val"]}
            if validation_subjects & subjects:
                raise ValueError("A Pitt subject appears in multiple validation folds.")
            validation_subjects.update(subjects)
    if validation_audio != {row["audio_id"] for row in cohort["entries"]}:
        raise ValueError(f"Five validation folds do not cover the {dataset} training cohort.")


def assert_training_entries(entries, fold):
    expected = {row["wav_path"]: row for row in fold["train"]}
    observed = set()
    for row in entries:
        path = row["wav_path"]
        if path not in expected:
            raise ValueError(f"Audio outside the requested fold's training set: {path}")
        source = expected[path]
        if not math.isclose(float(row["target_mmse"]), float(source["target_mmse"]), abs_tol=1e-6):
            raise ValueError(f"MMSE differs from the fold manifest: {path}")
        if fold["dataset"] == "Pitt" and str(row.get("subject_id")) != str(source["subject_id"]):
            raise ValueError(f"Pitt subject differs from the fold manifest: {path}")
        observed.add(path)
    if observed != expected.keys():
        raise ValueError(f"The training artifact is missing {len(expected.keys() - observed)} fold recordings.")


def assign_folds(entries, dataset):
    """Balance by diagnostic group and MMSE, keeping Pitt visits together."""
    subjects = {}
    for row in entries:
        unit = row["subject_id"] if dataset == "Pitt" else row["audio_id"]
        subjects.setdefault(unit, []).append(row)

    by_group = {}
    for unit, rows in subjects.items():
        controls = sum(row["group"] == "cc" for row in rows)
        group = rows[0]["group"] if dataset != "Pitt" else ("cc" if controls >= len(rows) - controls else "cd")
        by_group.setdefault(group, []).append((unit, rows))

    folds = [[] for _ in FOLDS]
    snake = list(range(len(FOLDS))) + list(reversed(range(len(FOLDS))))
    for group in sorted(by_group):
        units = sorted(by_group[group], key=lambda item: (
            sum(row["target_mmse"] for row in item[1]) / len(item[1]),
            natural_key(item[0] if dataset == "Pitt" else item[1][0]["wav_path"]),
            item[1][0]["wav_path"],
        ))
        for index, (_, rows) in enumerate(units):
            folds[snake[index % len(snake)]].extend(row["audio_id"] for row in rows)

    known = {row["audio_id"] for row in entries}
    assigned = [item for fold in folds for item in fold]
    if not all(folds) or len(set(assigned)) != len(assigned) or set(assigned) != known:
        raise ValueError("The cohort does not provide five complete, disjoint validation sets.")
    return [sorted(fold) for fold in folds]


def generate_splits(work, dataset, config):
    if __package__:
        from . import CPFT_cv_stage1 as stage1
    else:
        import CPFT_cv_stage1 as stage1

    source = config["datasets"][dataset]
    stage1.DATASETS[dataset] = source["audio"]
    stage1.MMSE_META_PATHS[dataset] = dict(stage1.MMSE_META_PATHS[dataset], **source["mmse"])
    stage1.FEATURE_ROOT_DIR = str(work / "audit")
    if dataset == "Pitt":
        stage1._PITT_SUBJECT_DISJOINT_CACHE = None

    if dataset == "Pitt":
        # Call the release's canonical visit and original-test-subject policy verbatim.
        entries, heldout = stage1._build_pitt_subject_disjoint_train_test_entries()
        missing = stage1._PITT_SUBJECT_DISJOINT_CACHE["missing_records"]
    else:
        entries = stage1.load_official_train_entries(dataset)
        mmse = stage1.MMSE_META_PATHS[dataset]
        if dataset == "ADReSS-IS2020":
            mmse_maps = stage1._read_adress_is2020_mmse(mmse, include_test=False)
        elif dataset == "ADReSSo21":
            mmse_maps = stage1._read_adresso21_mmse(mmse, include_test=False)
        else:
            mmse_maps = stage1.load_mmse_maps_for_dataset(dataset)
        entries, missing = stage1.enrich_entries_with_mmse(entries, dataset, mmse_maps)
        heldout = []

    for audio_id, row in enumerate(entries):
        row["wav_path"] = stage1.canonical_wav_path(row["wav_path"])
        row["audio_id"] = row["official_audio_id"] = audio_id
        if not math.isfinite(row["target_mmse"]):
            raise ValueError(f"Non-finite MMSE in {row['wav_path']}")
    if len({row["wav_path"] for row in entries}) != len(entries):
        raise ValueError("The official training cohort contains duplicate WAV paths.")
    if {row["wav_path"] for row in heldout} & {row["wav_path"] for row in entries}:
        raise ValueError("An official held-out recording leaked into the training cohort.")

    cohort_id = fingerprint(entries)
    folds = assign_folds(entries, dataset)
    directory = split_dir(work, dataset)
    cohort = {
        "dataset": dataset, "cohort_id": cohort_id, "entries": entries,
        "heldout_subjects": sorted({row["subject_id"] for row in heldout}),
        "official_heldout_recordings": len(heldout) if dataset == "Pitt" else None,
    }
    all_ids = {row["audio_id"] for row in entries}
    manifests = {
        fold: {
            "dataset": dataset, "fold": fold, "total_folds": 5, "cohort_id": cohort_id,
            "split_unit": "subject" if dataset == "Pitt" else "recording",
            "train_audio_ids": sorted(all_ids - set(val_ids)), "val_audio_ids": val_ids,
        }
        for fold, val_ids in zip(FOLDS, folds)
    }
    # Refuse changed membership before writing any split. Use a separate work root for a new data revision.
    files = [(directory / "cohort.json", cohort)]
    files += [(directory / f"fold{fold}.json", info) for fold, info in manifests.items()]
    for path, value in files:
        if path.exists() and read_json(path) != value:
            raise ValueError(f"Existing split disagrees with current inputs: {path}")
    for path, value in files:
        if not path.exists():
            write_json(path, value)
    write_json(directory / "excluded_mmse.json", missing)
    for fold, manifest in manifests.items():
        _, checked = read_fold(work, dataset, fold)
        print(f"{dataset} fold{fold}: {len(checked['train'])} train / {len(checked['val'])} validation")


@contextmanager
def dataset_lock(work, dataset):
    lock_dir = work / ".cv-locks"
    lock_dir.mkdir(parents=True, exist_ok=True)
    with (lock_dir / f"{dataset}.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise ValueError(f"Another CV command is already using {dataset} in {work}.") from error
        yield lock


def add_work_arguments(parser):
    parser.add_argument("--work", type=Path, required=True, help="Experiment root.")
    parser.add_argument("--dataset", type=dataset_key, required=True,
                        metavar="DATASET", help="ADReSS, ADReSSo21, DB (Pitt), or PROCESS-2.")


def add_fold_argument(parser):
    parser.add_argument("--fold", type=int, nargs="+", choices=FOLDS, default=FOLDS,
                        help="Fold IDs. Defaults to all five.")


def cpft_arguments(description):
    parser = argparse.ArgumentParser(description=description)
    add_work_arguments(parser)
    add_fold_argument(parser)
    parser.add_argument("--layer", type=int, choices=LAYERS, default=12)
    parser.add_argument("--unfreeze", type=int, choices=LAYERS,
                        help="One unfrozen-layer count. Defaults to every count through the feature layer.")
    parser.add_argument("--whisper-model", type=Path, required=True, help="Local Whisper model directory.")
    args = parser.parse_args()
    if args.unfreeze is not None and args.unfreeze > args.layer:
        parser.error("--unfreeze cannot exceed --layer")
    args.work = args.work.expanduser().resolve()
    args.whisper_model = args.whisper_model.expanduser().resolve()
    return args


def job_signature(dataset, step, layer, unfreeze, cohort, fold=None, **settings):
    return {
        "dataset": dataset, "step": step, "layer": layer, "unfreeze": unfreeze,
        "cohort_id": cohort["cohort_id"], "fold": fold["fold"] if fold is not None else None,
        "split_id": fingerprint(fold) if fold is not None else None, **settings,
    }


def require_artifacts(directory, filenames):
    for name in filenames:
        path = directory / name
        if not path.is_file() or not path.stat().st_size:
            raise FileNotFoundError(f"Missing or empty artifact: {path}")


def completed_job(directory, signature, filenames):
    marker = directory / "cv_completed.json"
    if not marker.is_file():
        return False
    if read_json(marker) != signature:
        raise ValueError(f"Existing results use different data or settings: {directory}")
    require_artifacts(directory, filenames)
    print(f"Using completed job: {directory}", flush=True)
    return True


CPFT_STAGES = {
    "stage1": ("stage1_mmse", ("last.ckpt", "train_manifest.json")),
    "stage2": ("stage2_clusters", ("train/chunks_manifest.json", "train/all-clus.json")),
    "stage3": ("stage3_CPFT_maskoff1", ("last.ckpt",)),
}


def cpft_stage_dir(work, dataset, layer, unfreeze, fold, stage):
    return checkpoint_dir(work, dataset, layer, unfreeze, fold) / CPFT_STAGES[stage][0]


def require_cpft_stage(work, dataset, layer, unfreeze, stage, cohort, fold, whisper_model):
    directory = cpft_stage_dir(work, dataset, layer, unfreeze, fold["fold"], stage)
    require_artifacts(directory, CPFT_STAGES[stage][1])
    marker = directory / "cv_completed.json"
    signature = job_signature(dataset, stage, layer, unfreeze, cohort, fold, whisper_model=str(whisper_model))
    if marker.is_file() and read_json(marker) != signature:
        raise ValueError(f"CPFT artifacts belong to a different experiment: {directory}")
    return directory


def run_cpft_stage(module, stage):
    args = cpft_arguments(f"Run CPFT {stage} for the requested cross-validation folds.")
    with dataset_lock(args.work, args.dataset):
        check_all_folds(args.work, args.dataset)
        counts = range(1, args.layer + 1) if args.unfreeze is None else (args.unfreeze,)
        for unfreeze in counts:
            for fold_id in sorted(set(args.fold)):
                cohort, fold = read_fold(args.work, args.dataset, fold_id)
                destination = cpft_stage_dir(args.work, args.dataset, args.layer, unfreeze, fold_id, stage)
                signature = job_signature(args.dataset, stage, args.layer, unfreeze, cohort, fold,
                                          whisper_model=str(args.whisper_model))
                files = CPFT_STAGES[stage][1]
                if completed_job(destination, signature, files):
                    continue
                if destination.exists():
                    raise FileExistsError(f"Incomplete stage output. Move it aside before retrying: {destination}")
                prerequisites = {"stage1": (), "stage2": ("stage1",), "stage3": ("stage1", "stage2")}
                for previous in prerequisites[stage]:
                    require_cpft_stage(args.work, args.dataset, args.layer, unfreeze, previous,
                                       cohort, fold, args.whisper_model)

                module.CV_FOLD = fold
                module.CV_MANIFEST = split_dir(args.work, args.dataset) / f"fold{fold_id}.json"
                module.DATASET_OPTION = args.dataset
                module.PROJECT_ROOT = str(args.work)
                module.PROJECT_ROOT_MAIN = str(args.work)
                module.FEATURE_ROOT_DIR = str(args.work / "audit")
                module.MMSE_CPFT_ROOT = str(args.work / "checkpoints")
                module.MODEL_ROOT_TAG = MODEL_TAG
                module.WHISPER_MODEL_NAME = str(args.whisper_model)
                module.UNFREEZE_ENCODER_LAYERS = unfreeze
                if stage == "stage1":
                    module.seed_everything_for_repro(module.SEED)
                    module.run_one_stage1_experiment(args.dataset, args.layer, fold_id)
                elif stage == "stage2":
                    module.run_one_experiment(module.build_stage2_run_config(args.dataset, args.layer, fold_id))
                else:
                    module.run_one_experiment(module.build_stage3_run_config(args.dataset, args.layer, 1, fold_id))
                require_artifacts(destination, files)
                write_json(destination / "cv_completed.json", signature)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_work_arguments(parser)
    parser.add_argument("--config", type=Path, required=True, help="JSON data and MMSE metadata paths.")
    args = parser.parse_args()
    config_path = args.config.expanduser().resolve()
    source = read_json(config_path)["datasets"][args.dataset]
    for section in ("audio", "mmse"):
        for key, value in source[section].items():
            if section == "audio" or key in {"train_cc", "train_cd", "train_all", "all_meta", "meta"}:
                path = Path(value).expanduser()
                source[section][key] = str((config_path.parent / path).resolve())
    work = args.work.expanduser().resolve()
    with dataset_lock(work, args.dataset):
        generate_splits(work, args.dataset, {"datasets": {args.dataset: source}})
        check_all_folds(work, args.dataset)


if __name__ == "__main__":
    main()
