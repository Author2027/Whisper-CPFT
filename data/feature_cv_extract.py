"""Single-layer Whisper features for frozen and CPFT MMSE experiments."""

import argparse
import os
import random
from pathlib import Path
from tempfile import TemporaryDirectory

import librosa
import numpy as np
import torch

if __package__:
    from .generate_five_folds import (
        LAYERS, add_work_arguments, check_all_folds, completed_job, dataset_lock,
        feature_dir, file_tag, job_signature, read_fold, selection, write_json,
    )
else:
    from generate_five_folds import (
        LAYERS, add_work_arguments, check_all_folds, completed_job, dataset_lock,
        feature_dir, file_tag, job_signature, read_fold, selection, write_json,
    )


SAMPLE_RATE = 16000
SEGMENT_LENGTH = 30 * SAMPLE_RATE
OVERLAP_RATE = 0.3


def load_whisper(model_path, checkpoint=None):
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "5" if checkpoint is None else "4")
    os.environ["PYTHONHASHSEED"] = "400"
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    random.seed(400)
    np.random.seed(400)
    torch.manual_seed(400)
    torch.cuda.manual_seed_all(400)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.set_num_threads(1)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    from transformers import WhisperModel, WhisperProcessor

    processor = WhisperProcessor.from_pretrained(model_path, local_files_only=True)
    model = WhisperModel.from_pretrained(model_path, local_files_only=True)
    if checkpoint is not None:
        load_stage3_checkpoint(model, checkpoint)
    model.eval().to("cuda" if torch.cuda.is_available() else "cpu")
    return processor, model


def load_stage3_checkpoint(model, checkpoint):
    # A Lightning checkpoint contains module metadata as well as tensors.
    try:
        saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
    except TypeError:
        saved = torch.load(checkpoint, map_location="cpu")
    state = saved.get("state_dict", saved)
    target = model.state_dict()
    best = {}
    for prefix in ("model.", "whisper.model.", "whisper.", ""):
        matched = {}
        for key, value in state.items():
            if key.startswith(prefix):
                name = key[len(prefix):]
                if name in target and target[name].shape == value.shape:
                    matched[name] = value
        if len(matched) > len(best):
            best = matched
    if not best:
        raise ValueError(f"No Whisper weights found in {checkpoint}")
    missing, unexpected = model.load_state_dict(best, strict=False)
    print(f"[Stage3] Loaded {len(best)} weights from {checkpoint}; missing={len(missing)}, unexpected={len(unexpected)}")


@torch.inference_mode()
def get_segment_features(
    audio_path, audio_id, processor, model, layer, *, keep_empty_segment=False,
):
    waveform, _ = librosa.load(audio_path, sr=SAMPLE_RATE, mono=True, dtype=np.float32)
    if len(waveform):
        peak = float(np.max(np.abs(waveform)))
        if peak > 1e-8:
            waveform = waveform / peak
    elif not keep_empty_segment:
        return [], []

    stride = int(SEGMENT_LENGTH * (1 - OVERLAP_RATE))
    whole_steps, remainder = divmod(len(waveform), stride)
    n_segments = max(1, whole_steps + (remainder > OVERLAP_RATE * SEGMENT_LENGTH))
    features, indices = [], []
    for segment_id in range(n_segments):
        start = segment_id * stride
        chunk = waveform[start:start + SEGMENT_LENGTH]
        if segment_id > 0 and len(chunk) < SEGMENT_LENGTH:
            # Match the release's tail padding with samples preceding the end of the previous window.
            previous_end = start + SEGMENT_LENGTH - stride
            padding_start = max(0, previous_end - (SEGMENT_LENGTH - len(chunk)))
            chunk = np.concatenate((chunk, waveform[padding_start:previous_end]))

        inputs = processor(chunk, sampling_rate=SAMPLE_RATE, return_tensors="pt")
        outputs = model.encoder(
            input_features=inputs.input_features.to(model.device),
            output_hidden_states=True,
            return_dict=True,
        )
        layers = outputs.hidden_states[1:]
        if not 1 <= layer <= len(layers):
            raise ValueError(f"Whisper layer {layer} unavailable for {Path(audio_path).name}")
        feature = layers[layer - 1]
        if layer not in (len(layers), int(model.config.encoder_layers)):
            feature = model.encoder.layer_norm(feature)
        features.append(feature.squeeze(0).detach().cpu())
        indices.append((int(audio_id), segment_id))
    return features, indices


def stack_with_time_padding(features):
    if not features:
        return torch.empty((0, 0, 0), dtype=torch.float32)

    target_length = max(int(feature.shape[0]) for feature in features)
    feature_dim = int(features[0].shape[1])
    padded = []
    for feature in features:
        if feature.ndim != 2 or feature.shape[1] != feature_dim:
            raise ValueError(f"Expected time-major features with {feature_dim} channels")
        if feature.shape[0] < target_length:
            padding = torch.zeros((target_length - feature.shape[0], feature_dim), dtype=feature.dtype)
            feature = torch.cat((feature, padding), dim=0)
        padded.append(feature)
    return torch.stack(padded, dim=0)


def export_features(work, dataset, layer, whisper_model, *, cohort, fold=None, unfreeze=None, checkpoint=None):
    """Write the officially eligible training cohort with one frozen or fold-specific encoder."""
    from tqdm import tqdm

    method = "frozen" if checkpoint is None else "cpft"
    step = "frozen" if method == "frozen" else "cpft-features"
    fold_id = None if fold is None else fold["fold"]
    output = feature_dir(work, dataset, method, layer, unfreeze, fold_id)
    signature = job_signature(dataset, step, layer, unfreeze, cohort, fold, whisper_model=str(whisper_model))
    tag = file_tag(layer)
    filenames = (f"feature_{tag}_train.pt", f"labels1_{tag}_train.pt", f"indices_{tag}_train.pt")
    if completed_job(output, signature, (*filenames, "feature_meta.json")):
        return output
    if output.exists():
        raise FileExistsError(f"Incomplete feature bundle. Move it aside before retrying: {output}")

    processor, model = load_whisper(whisper_model, checkpoint)
    features, labels, indices = [], [], []
    for row in tqdm(cohort["entries"], desc=f"{dataset} {selection(method, layer, unfreeze)}"):
        wav = Path(row["wav_path"])
        if not wav.is_file():
            raise FileNotFoundError(wav)
        vectors, pairs = get_segment_features(wav, row["audio_id"], processor, model, layer,
                                              keep_empty_segment=checkpoint is not None)
        if not vectors or len(vectors) != len(pairs):
            raise ValueError(f"Whisper did not produce aligned segments for {wav}")
        features.extend(vectors)
        labels.extend([float(row["target_mmse"])] * len(vectors))
        indices.extend(pairs)

    metadata = {
        "dataset": dataset, "method": method, "cohort_id": cohort["cohort_id"], "layer": layer,
        "unfreeze": unfreeze, "fold": fold_id, "fold_id": signature["split_id"],
        "checkpoint": str(checkpoint) if checkpoint is not None else None,
        "n_recordings": len(cohort["entries"]), "n_segments": len(indices),
        "scope": "official_training_cv_cohort",
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".whisper-cv-", dir=output.parent) as temporary:
        bundle = Path(temporary) / "features"
        bundle.mkdir()
        torch.save(stack_with_time_padding(features), bundle / filenames[0])
        torch.save(torch.tensor(labels, dtype=torch.float32), bundle / filenames[1])
        torch.save(torch.tensor(indices, dtype=torch.int64), bundle / filenames[2])
        write_json(bundle / "feature_meta.json", metadata)
        write_json(bundle / "cv_completed.json", signature)
        bundle.rename(output)
    return output


def main():
    parser = argparse.ArgumentParser(description="Extract frozen Whisper features for MMSE cross-validation.")
    add_work_arguments(parser)
    parser.add_argument("--whisper-model", type=Path, required=True)
    parser.add_argument("--layer", type=int, choices=LAYERS, help="One feature layer. Defaults to layers 1–12.")
    args = parser.parse_args()
    work = args.work.expanduser().resolve()
    whisper_model = args.whisper_model.expanduser().resolve()
    with dataset_lock(work, args.dataset):
        check_all_folds(work, args.dataset)
        cohort, _ = read_fold(work, args.dataset, 1)
        for layer in (LAYERS if args.layer is None else (args.layer,)):
            print(export_features(work, args.dataset, layer, whisper_model, cohort=cohort))


if __name__ == "__main__":
    main()
