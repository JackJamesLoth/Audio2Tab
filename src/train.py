import argparse
import array
import bisect
import csv
import inspect
import json
import math
import os
import random
import re
import shutil
import tempfile
import warnings
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple


DEFAULT_MODEL_NAME = "openai/whisper-small"
DEFAULT_MAX_AUDIO_SECONDS = 15.0
DEFAULT_TARGET_SAMPLE_RATE = 16000
SPECIAL_TOKENS = {
    "pad_token": "<|pad|>",
    "bos_token": "<|bos|>",
    "eos_token": "<|eos|>",
    "unk_token": "<|unk|>",
}
REMOVED_HEADER_PREFIXES = ("artist:", "genre:")
GLOBAL_HEADER_PREFIXES = ("downtune:", "tempo:", "start")
TEMPO_CHANGE_MARKER = ":tempo_change:"
WAIT_PREFIX = "wait:"
MIN_VALID_STRING = 1
MAX_VALID_STRING = 6
MIN_VALID_FRET = -2
MAX_VALID_FRET = 24
MAX_AUDIO_LOAD_ATTEMPTS = 8
DEFAULT_AUGMENTATION_PROBABILITY = 0.5
DEFAULT_TRAIN_SAMPLING_MODE = "random"
PITCH_SHIFT_CANDIDATES = (-3, -2, -1, 1, 2, 3)
TEMPO_SCALE_FACTORS = (0.9, 0.95, 1.05, 1.1)
TEMPO_BPM_DELTA_CANDIDATES = tuple(range(-10, 0)) + tuple(range(1, 11))
MIN_AUGMENTED_TEMPO = 60
MAX_AUGMENTED_TEMPO = 220


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train Whisper on DadaGP transcriptions from a CSV manifest.")
    parser.add_argument("--manifest_csv", type=str, required=True, help="CSV containing tab/audio pairs.")
    parser.add_argument(
        "--fold_cross_validation",
        action="store_true",
        help=(
            "Run sequential fold cross validation using the manifest's integer 'fold' column. "
            "When enabled, the existing split column is ignored."
        ),
    )
    parser.add_argument("--train_split", type=str, default="train", help="Manifest split label for training rows.")
    parser.add_argument(
        "--train_on_validation",
        action="store_true",
        help=(
            "Include the manifest's validation/val split in the training rows and use the test split for evaluation. "
            "When unset, evaluation defaults to validation/val, falling back to test when no validation split exists, "
            "unless --test_split is passed."
        ),
    )
    parser.add_argument(
        "--test_split",
        type=str,
        default=None,
        help=(
            "Manifest split label for evaluation rows. If omitted, evaluation defaults to the manifest's "
            "'validation' split, falling back to 'val' and then 'test' if no validation split exists."
        ),
    )
    parser.add_argument(
        "--model_name_or_path",
        type=str,
        default=DEFAULT_MODEL_NAME,
        help="Base Whisper model or local checkpoint directory.",
    )
    parser.add_argument(
        "--init_model_from_scratch",
        action="store_true",
        help=(
            "Initialize a randomly weighted Whisper model from the config at --model_name_or_path "
            "instead of loading pretrained checkpoint weights."
        ),
    )
    parser.add_argument("--output_dir", type=str, required=True, help="Directory to save checkpoints and artifacts.")
    parser.add_argument(
        "--tokenizer_dir",
        type=str,
        default=None,
        help="Optional existing tokenizer directory. If omitted, one is loaded from output_dir/tokenizer or built anew.",
    )
    parser.add_argument(
        "--rebuild_tokenizer",
        action="store_true",
        help="Force rebuilding the tokenizer from the training split even if one exists on disk.",
    )
    parser.add_argument(
        "--token_list_path",
        type=str,
        required=True,
        help="JSON file containing the full allowed token list used for tokenizer creation and validation.",
    )
    parser.add_argument(
        "--ignore_token_list_path",
        type=str,
        default=None,
        help=(
            "Optional JSON file of exact tokens to remove from annotations in memory during training/eval "
            "dataset preparation, including attached param tokens for ignored nfx/bfx effects."
        ),
    )
    parser.add_argument(
        "--max_audio_seconds",
        type=float,
        default=DEFAULT_MAX_AUDIO_SECONDS,
        help="Minimum target chunk duration in seconds before allowing the last event to end.",
    )
    parser.add_argument(
        "--train_sampling_mode",
        type=str,
        default=DEFAULT_TRAIN_SAMPLING_MODE,
        choices=("random", "regular"),
        help="Training chunk sampling strategy: random preserves current behavior, regular sweeps through songs.",
    )
    parser.add_argument(
        "--train_hop_seconds",
        type=float,
        default=None,
        help=(
            "Hop size in seconds between regular-training chunk start targets when sweeping across a whole song. "
            "Defaults to --max_audio_seconds when omitted."
        ),
    )
    parser.add_argument(
        "--eval_hop_seconds",
        type=float,
        default=DEFAULT_MAX_AUDIO_SECONDS,
        help="Hop size in seconds between evaluation chunk start targets when sweeping across a whole song.",
    )
    parser.add_argument(
        "--target_sample_rate",
        type=int,
        default=DEFAULT_TARGET_SAMPLE_RATE,
        help="Audio sample rate expected by Whisper.",
    )
    parser.add_argument(
        "--shift_audio",
        action="store_true",
        help="Shift audio by one quarter note based on the initial tempo before slicing chunks.",
    )
    parser.add_argument(
        "--audio_augmentations",
        nargs="*",
        default=None,
        help=(
            "Optional train-time audio augmentation names to apply after chunk loading, "
            "e.g. --audio_augmentations pitch_shift tempo_scale, "
            "--audio_augmentations tempo_scale_old, or --audio_augmentations noop."
        ),
    )
    parser.add_argument(
        "--augmentation_probability",
        type=float,
        default=DEFAULT_AUGMENTATION_PROBABILITY,
        help="Probability of applying the configured train-time audio augmentation pipeline to each training chunk.",
    )
    parser.add_argument("--seed", type=int, default=1234, help="Random seed.")
    parser.add_argument("--per_device_train_batch_size", type=int, default=32)
    parser.add_argument("--per_device_eval_batch_size", type=int, default=32)
    parser.add_argument("--learning_rate", type=float, default=1e-5)
    parser.add_argument("--weight_decay", type=float, default=0.0)
    parser.add_argument("--warmup_steps", type=int, default=0)
    parser.add_argument("--num_train_epochs", type=float, default=3.0)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=1)
    parser.add_argument("--save_steps", type=int, default=500)
    parser.add_argument("--eval_steps", type=int, default=50)
    parser.add_argument("--logging_steps", type=int, default=50)
    parser.add_argument("--save_total_limit", type=int, default=2)
    parser.add_argument("--generation_max_length", type=int, default=448)
    parser.add_argument("--max_label_length", type=int, default=448)
    parser.add_argument("--dataloader_num_workers", type=int, default=4)
    parser.add_argument("--fp16", action="store_true")
    parser.add_argument("--bf16", action="store_true")
    parser.add_argument("--gradient_checkpointing", action="store_true")
    parser.add_argument("--overwrite_output_dir", action="store_true")
    parser.add_argument(
        "--dev",
        action="store_true",
        help="Limit each active split to a small subset for faster iteration.",
    )
    parser.add_argument(
        "--dev_max_files",
        type=int,
        default=200,
        help="Maximum number of files to load per active split when --dev is set.",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Print warnings for files skipped during vocab building and dataset preparation.",
    )
    parser.add_argument(
        "--report_to",
        nargs="*",
        default=None,
        help="Optional Trainer reporting integrations, e.g. --report_to wandb tensorboard.",
    )
    parser.add_argument(
        "--use_wandb",
        action="store_true",
        help="Enable first-class Weights & Biases logging for this training run.",
    )
    parser.add_argument("--wandb_project", type=str, default=None, help="W&B project name.")
    parser.add_argument("--wandb_entity", type=str, default=None, help="Optional W&B entity/team.")
    parser.add_argument("--wandb_run_name", type=str, default=None, help="Optional W&B run name.")
    parser.add_argument("--wandb_group", type=str, default=None, help="Optional W&B run group.")
    parser.add_argument("--wandb_job_type", type=str, default=None, help="Optional W&B job type.")
    parser.add_argument(
        "--wandb_tags",
        nargs="*",
        default=None,
        help="Optional W&B tags, e.g. --wandb_tags synthtab a100 dev.",
    )
    parser.add_argument(
        "--wandb_mode",
        type=str,
        default="online",
        choices=("online", "offline", "disabled"),
        help="W&B sync mode to use when --use_wandb is enabled.",
    )
    parser.add_argument(
        "--resume_from_checkpoint",
        type=str,
        default=None,
        help="Optional checkpoint path to resume the Trainer state from.",
    )
    parser.add_argument(
        "--check_alignment",
        action="store_true",
        help="Write the first alignment examples to disk instead of training.",
    )
    parser.add_argument(
        "--check_alignment_count",
        type=int,
        default=50,
        help="Number of examples to export when --check_alignment is enabled.",
    )
    parser.add_argument(
        "--analyze",
        action="store_true",
        help=(
            "Prepare datasets, export cleaned manifest CSVs based on the rows actually kept after filtering, "
            "report tempo-change counts, and exit without training."
        ),
    )
    return parser.parse_args()


def lazy_import_training_modules():
    try:
        import numpy as np
        import torch
        from datasets import Dataset
        from tokenizers import Tokenizer
        from tokenizers.models import WordLevel
        from tokenizers.pre_tokenizers import WhitespaceSplit
        from tokenizers.processors import TemplateProcessing
        from transformers import (
            PreTrainedTokenizerFast,
            Seq2SeqTrainer,
            Seq2SeqTrainingArguments,
            TrainerCallback,
            WhisperConfig,
            WhisperFeatureExtractor,
            WhisperForConditionalGeneration,
        )
    except ImportError as exc:
        raise RuntimeError(
            "Runtime dependencies for training are missing. Install torch, transformers, datasets, and tokenizers "
            "in the requested runtime session before executing train.py."
        ) from exc

    return {
        "np": np,
        "torch": torch,
        "Dataset": Dataset,
        "Tokenizer": Tokenizer,
        "WordLevel": WordLevel,
        "WhitespaceSplit": WhitespaceSplit,
        "TemplateProcessing": TemplateProcessing,
        "PreTrainedTokenizerFast": PreTrainedTokenizerFast,
        "Seq2SeqTrainer": Seq2SeqTrainer,
        "Seq2SeqTrainingArguments": Seq2SeqTrainingArguments,
        "TrainerCallback": TrainerCallback,
        "WhisperConfig": WhisperConfig,
        "WhisperFeatureExtractor": WhisperFeatureExtractor,
        "WhisperForConditionalGeneration": WhisperForConditionalGeneration,
    }


def set_global_seed(seed: int) -> None:
    random.seed(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:
        pass


def ensure_directory(path: Path, overwrite: bool = False) -> None:
    if path.exists() and any(path.iterdir()) and not overwrite:
        raise FileExistsError(
            f"Output directory '{path}' already exists and is not empty. Use --overwrite_output_dir to reuse it."
        )
    path.mkdir(parents=True, exist_ok=True)


def validate_augmentation_probability(probability: float) -> float:
    if probability < 0.0 or probability > 1.0:
        raise ValueError(f"--augmentation_probability must be within [0.0, 1.0], got {probability}.")
    return probability


def validate_positive_hop_seconds(value: float, argument_name: str) -> float:
    if value <= 0.0:
        raise ValueError(f"{argument_name} must be positive, got {value}.")
    return value


def validate_eval_hop_seconds(value: float) -> float:
    return validate_positive_hop_seconds(value, "--eval_hop_seconds")


def validate_train_hop_seconds(value: float) -> float:
    return validate_positive_hop_seconds(value, "--train_hop_seconds")


def validate_audio_augmentation_selection(augmentation_names: Optional[Sequence[str]]) -> List[str]:
    resolved_names = list(augmentation_names or [])
    if "tempo_scale" in resolved_names and "tempo_scale_old" in resolved_names:
        raise ValueError("Use either 'tempo_scale' or 'tempo_scale_old', not both at the same time.")
    return resolved_names


@dataclass(frozen=True)
class AudioAugmentationContext:
    sample_id: str
    dataset_name: str
    split_name: str
    audio_path: str
    start_time: float
    end_time: float
    valid_token_set: Optional[Sequence[str]] = None


@dataclass
class AudioAugmentationPayload:
    audio_array: Any
    tokens: List[str]
    text: str


class AudioAugmentationPipeline:
    def __init__(
        self,
        augmentation_names: Sequence[str],
        transforms: Sequence[
            Callable[[AudioAugmentationPayload, int, random.Random, AudioAugmentationContext], AudioAugmentationPayload]
        ],
    ) -> None:
        self.augmentation_names = list(augmentation_names)
        self.transforms = list(transforms)

    def is_enabled(self) -> bool:
        return bool(self.transforms)

    def __call__(
        self,
        payload: AudioAugmentationPayload,
        sample_rate: int,
        rng: random.Random,
        context: AudioAugmentationContext,
    ) -> AudioAugmentationPayload:
        augmented = AudioAugmentationPayload(
            audio_array=payload.audio_array,
            tokens=list(payload.tokens),
            text=payload.text,
        )
        for transform in self.transforms:
            augmented = transform(augmented, sample_rate, rng, context)
        return augmented


def apply_noop_audio_augmentation(
    payload: AudioAugmentationPayload,
    sample_rate: int,
    rng: random.Random,
    context: AudioAugmentationContext,
) -> AudioAugmentationPayload:
    del sample_rate, rng, context
    return AudioAugmentationPayload(
        audio_array=payload.audio_array,
        tokens=list(payload.tokens),
        text=payload.text,
    )


def build_audio_augmentation_pipeline(augmentation_names: Optional[Sequence[str]]) -> AudioAugmentationPipeline:
    registry: Dict[
        str,
        Callable[[AudioAugmentationPayload, int, random.Random, AudioAugmentationContext], AudioAugmentationPayload],
    ] = {
        "noop": apply_noop_audio_augmentation,
        "pitch_shift": apply_pitch_shift_augmentation,
        "tempo_scale": apply_noop_audio_augmentation,
        "tempo_scale_old": apply_noop_audio_augmentation,
    }
    resolved_names = list(augmentation_names or [])
    unknown_names = sorted(name for name in resolved_names if name not in registry)
    if unknown_names:
        available_names = ", ".join(sorted(registry))
        raise ValueError(
            f"Unknown audio augmentation(s): {', '.join(unknown_names)}. Available augmentations: {available_names}"
        )

    transforms = [registry[name] for name in resolved_names]
    return AudioAugmentationPipeline(augmentation_names=resolved_names, transforms=transforms)


def read_manifest_csv(path: Path) -> List[Dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        rows = [dict(row) for row in reader]

    required_columns = {"sample_id", "dataset_name", "split", "tab_path", "audio_path"}
    missing = required_columns.difference(reader.fieldnames or [])
    if missing:
        missing_str = ", ".join(sorted(missing))
        raise ValueError(f"Manifest '{path}' is missing required columns: {missing_str}")

    if not rows:
        raise ValueError(f"Manifest '{path}' contains no rows.")

    return rows


def resolve_validation_split(rows: Sequence[Dict[str, str]]) -> str:
    available_splits = {str(row.get("split", "")).strip() for row in rows if str(row.get("split", "")).strip()}
    for candidate in ("validation", "val"):
        if candidate in available_splits:
            return candidate

    available_display = ", ".join(sorted(available_splits)) if available_splits else "<none>"
    raise ValueError(
        "No validation split could be resolved automatically. Expected manifest split 'validation' or 'val', "
        f"but found: {available_display}."
    )


def resolve_split_assignment(
    rows: Sequence[Dict[str, str]],
    train_split: str,
    requested_eval_split: Optional[str],
    train_on_validation: bool,
) -> Tuple[List[Dict[str, str]], List[Dict[str, str]], List[str], str]:
    train_rows = [row for row in rows if row.get("split") == train_split]
    if not train_rows:
        raise ValueError(f"No rows found for train split '{train_split}'.")

    train_split_labels = [train_split]

    if train_on_validation:
        validation_split = resolve_validation_split(rows)
        validation_rows = [row for row in rows if row.get("split") == validation_split]
        if not validation_rows:
            raise ValueError(f"No rows found for validation split '{validation_split}'.")
        train_rows = train_rows + validation_rows
        train_split_labels.append(validation_split)
        eval_split = requested_eval_split if requested_eval_split is not None else "test"
    else:
        if requested_eval_split is not None:
            eval_split = requested_eval_split
        else:
            try:
                eval_split = resolve_validation_split(rows)
            except ValueError:
                eval_split = "test"

    eval_rows = [row for row in rows if row.get("split") == eval_split]
    if not eval_rows:
        raise ValueError(f"No rows found for evaluation split '{eval_split}'.")

    return train_rows, eval_rows, train_split_labels, eval_split


def resolve_fold_labels(rows: Sequence[Dict[str, str]]) -> List[int]:
    if not rows:
        raise ValueError("Cannot resolve folds from an empty manifest.")
    if "fold" not in rows[0]:
        raise ValueError("Fold cross validation requires the manifest to contain a 'fold' column.")

    fold_labels = set()
    for row in rows:
        raw_value = str(row.get("fold", "")).strip()
        if not raw_value:
            raise ValueError("Fold cross validation requires every manifest row to have a non-empty 'fold' value.")
        try:
            fold_labels.add(int(raw_value))
        except ValueError as exc:
            raise ValueError(f"Manifest fold value must be an integer, got '{raw_value}'.") from exc

    sorted_labels = sorted(fold_labels)
    if len(sorted_labels) < 2:
        raise ValueError(
            f"Fold cross validation requires at least 2 unique folds, found {len(sorted_labels)}."
        )
    return sorted_labels


def resolve_fold_cross_validation_assignment(
    rows: Sequence[Dict[str, str]],
    fold_labels: Sequence[int],
    left_out_fold: int,
) -> Tuple[List[Dict[str, str]], List[Dict[str, str]], List[int], int]:
    if left_out_fold not in fold_labels:
        raise ValueError(f"Requested left-out fold '{left_out_fold}' is not present in the manifest.")

    fold_index = fold_labels.index(left_out_fold)
    eval_fold = fold_labels[(fold_index - 1) % len(fold_labels)]
    train_folds = [fold for fold in fold_labels if fold not in {left_out_fold, eval_fold}]

    train_rows = [row for row in rows if int(str(row["fold"]).strip()) in set(train_folds)]
    eval_rows = [row for row in rows if int(str(row["fold"]).strip()) == eval_fold]

    if not train_rows:
        raise ValueError(
            f"No rows found for fold-CV training folds {train_folds} when left-out fold is {left_out_fold}."
        )
    if not eval_rows:
        raise ValueError(f"No rows found for fold-CV eval fold '{eval_fold}'.")

    return train_rows, eval_rows, train_folds, eval_fold


def maybe_limit_rows_for_dev(
    rows: Sequence[Dict[str, str]],
    split_name: str,
    dev: bool,
    dev_max_files: int,
) -> List[Dict[str, str]]:
    if not dev:
        return list(rows)
    if dev_max_files <= 0:
        raise ValueError("--dev_max_files must be positive when --dev is used.")
    return list(rows[:dev_max_files])


def manifest_output_path(manifest_path: Path, suffix: str) -> Path:
    return manifest_path.with_name(f"{manifest_path.stem}{suffix}{manifest_path.suffix}")


def write_manifest_csv(path: Path, rows: Sequence[Dict[str, str]], fieldnames: Sequence[str]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fieldnames), extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fieldnames})


def song_has_tempo_changes(song: "NormalizedDadaGPSong") -> bool:
    return any(is_tempo_change_token(token) for token in song.full_tokens_for_vocab)


def export_analysis_manifests(
    manifest_path: Path,
    kept_rows: Sequence[Dict[str, str]],
    kept_songs: Sequence["NormalizedDadaGPSong"],
    fieldnames: Sequence[str],
) -> Tuple[Path, Path, int, int, int]:
    clean_rows = list(kept_rows)
    clean_path = manifest_output_path(manifest_path, "_clean")

    sample_ids_with_tempo_changes = {
        song.sample_id for song in kept_songs if song_has_tempo_changes(song)
    }
    clean_no_tempo_rows = [
        row for row in clean_rows if row.get("sample_id") not in sample_ids_with_tempo_changes
    ]
    clean_no_tempo_path = manifest_output_path(manifest_path, "_clean_notempochanges")

    write_manifest_csv(clean_path, clean_rows, fieldnames)
    write_manifest_csv(clean_no_tempo_path, clean_no_tempo_rows, fieldnames)

    total_kept = len(clean_rows)
    total_with_tempo_changes = len(sample_ids_with_tempo_changes)
    total_without_tempo_changes = len(clean_no_tempo_rows)
    return clean_path, clean_no_tempo_path, total_kept, total_with_tempo_changes, total_without_tempo_changes


def load_dadagp_tokens_from_path(tab_path: Path) -> List[str]:
    suffix = tab_path.suffix.lower()
    if suffix == ".txt":
        return load_dadagp_tokens_from_text_file(tab_path)
    return load_dadagp_tokens_from_guitar_pro(tab_path)


def load_dadagp_tokens_from_text_file(tab_path: Path) -> List[str]:
    raw_text = tab_path.read_text(encoding="utf-8")
    tokens = [token.strip() for token in raw_text.replace("\r", "\n").split() if token.strip()]
    if not tokens:
        raise ValueError(f"No DadaGP tokens found in text file '{tab_path}'.")
    return tokens


def load_dadagp_tokens_from_guitar_pro(tab_path: Path) -> List[str]:
    try:
        from dadaGP import DadaGP
    except ImportError as exc:
        raise RuntimeError(
            "Could not import dadaGP-tools. Ensure the dadaGP package is installed in the runtime session."
        ) from exc

    return list(DadaGP(str(tab_path)).get_text_encoding())


@dataclass
class NormalizedDadaGPSong:
    sample_id: str
    dataset_name: str
    tab_path: str
    audio_path: str
    metadata: Dict[str, Any]
    global_header_tokens: List[str]
    body_tokens: List[str]
    body_token_times: List[float]
    note_start_indices: List[int]
    total_duration_seconds: float
    initial_tempo: int
    full_tokens_for_vocab: List[str]
    downtune_value: int


def normalize_dadagp_song(
    record: Dict[str, str], ignored_training_tokens: Optional[Sequence[str]] = None
) -> NormalizedDadaGPSong:
    tab_path = Path(record["tab_path"]).expanduser().resolve()
    if not tab_path.exists():
        raise FileNotFoundError(f"Tab path does not exist: '{tab_path}'")

    raw_tokens = load_dadagp_tokens_from_path(tab_path)
    raw_tokens = remove_artist_token(raw_tokens)
    raw_tokens = [normalize_token(token) for token in raw_tokens]
    raw_tokens, downtune_value = validate_and_remove_downtune_token(raw_tokens)
    raw_tokens = expand_repeat_tokens(raw_tokens)
    raw_tokens = filter_training_only_tokens(raw_tokens, ignored_training_tokens)
    global_header_tokens, body_tokens = split_global_header(raw_tokens)
    filtered_header = [
        token for token in global_header_tokens if not any(token.startswith(prefix) for prefix in REMOVED_HEADER_PREFIXES)
    ]
    filtered_body = [token for token in body_tokens if not any(token.startswith(prefix) for prefix in REMOVED_HEADER_PREFIXES)]
    validate_note_token_ranges(filtered_header + filtered_body)
    initial_tempo = extract_initial_tempo(filtered_header + filtered_body)
    body_token_times, note_start_indices, total_duration_seconds = build_body_timeline(filtered_body, initial_tempo)

    if not note_start_indices:
        raise ValueError(f"No note events found in DadaGP sequence derived from '{tab_path}'.")

    metadata = {
        key: value
        for key, value in record.items()
        if key not in {"sample_id", "dataset_name", "split", "tab_path", "audio_path"}
    }
    full_tokens_for_vocab = filtered_header + filtered_body

    return NormalizedDadaGPSong(
        sample_id=record["sample_id"],
        dataset_name=record["dataset_name"],
        tab_path=str(tab_path),
        audio_path=record["audio_path"],
        metadata=metadata,
        global_header_tokens=filtered_header,
        body_tokens=filtered_body,
        body_token_times=body_token_times,
        note_start_indices=note_start_indices,
        total_duration_seconds=total_duration_seconds,
        initial_tempo=initial_tempo,
        full_tokens_for_vocab=full_tokens_for_vocab,
        downtune_value=downtune_value,
    )


def remove_artist_token(tokens: Sequence[str]) -> List[str]:
    if not tokens:
        raise ValueError("DadaGP token sequence is empty.")
    return list(tokens[1:])


def normalize_token(token: str) -> str:
    if is_note_token(token):
        return normalize_note_token(token)
    if is_rest_token(token):
        return "rest"
    return token


def should_keep_token_for_training(token: str) -> bool:
    if not token:
        return False
    if token in SPECIAL_TOKENS.values():
        return False
    if token.startswith("downtune:"):
        return False
    if token == "unknown":
        return False
    return True


def is_effect_token(token: str) -> bool:
    return token.startswith("nfx:") or token.startswith("bfx:")


def is_param_token(token: str) -> bool:
    return token.startswith("param:")


def filter_training_only_tokens(
    tokens: Sequence[str], ignored_training_tokens: Optional[Sequence[str]]
) -> List[str]:
    ignored_lookup = set(ignored_training_tokens or [])
    if not ignored_lookup:
        return list(tokens)

    filtered_tokens: List[str] = []
    skip_attached_params = False

    for token in tokens:
        if token in ignored_lookup:
            skip_attached_params = is_effect_token(token)
            continue

        if is_param_token(token):
            if skip_attached_params:
                continue
            filtered_tokens.append(token)
            continue

        skip_attached_params = False
        filtered_tokens.append(token)

    return filtered_tokens


def split_global_header(tokens: Sequence[str]) -> Tuple[List[str], List[str]]:
    header: List[str] = []
    body_start = 0
    for index, token in enumerate(tokens):
        if is_header_token(token):
            header.append(token)
            body_start = index + 1
        else:
            break
    body = list(tokens[body_start:])
    return header, body


def is_header_token(token: str) -> bool:
    if token in {"start", "end"}:
        return token == "start"
    return token.startswith(GLOBAL_HEADER_PREFIXES) or token.startswith(REMOVED_HEADER_PREFIXES)


def build_body_timeline(tokens: Sequence[str], initial_tempo: int) -> Tuple[List[float], List[int], float]:
    current_time = 0.0
    current_tempo = initial_tempo
    token_times: List[float] = []
    note_start_indices: List[int] = []

    for index, token in enumerate(tokens):
        token_times.append(current_time)
        if is_note_token(token):
            note_start_indices.append(index)
        if is_tempo_change_token(token):
            current_tempo = extract_tempo_change_value(token)
        elif token.startswith(WAIT_PREFIX):
            wait_ticks = int(token.split(":", 1)[1])
            current_time += wait_ticks / ticks_per_second(current_tempo)

    return token_times, note_start_indices, current_time


def extract_initial_tempo(tokens: Sequence[str]) -> int:
    for token in tokens:
        if token.startswith("tempo:"):
            return int(token.split(":", 1)[1])
        if not is_header_token(token):
            break
    return 120


def is_tempo_change_token(token: str) -> bool:
    return TEMPO_CHANGE_MARKER in token


def extract_tempo_change_value(token: str) -> int:
    if not is_tempo_change_token(token):
        raise ValueError(f"Token is not a tempo change token: '{token}'")
    try:
        return int(token.rsplit(":", 1)[1])
    except ValueError as exc:
        raise ValueError(f"Malformed tempo change token: '{token}'") from exc


def ticks_per_second(tempo: int) -> float:
    return 960.0 * float(tempo) / 60.0


def compute_audio_shift_seconds(initial_tempo: int) -> float:
    return 60.0 / float(initial_tempo)


def is_note_token(token: str) -> bool:
    return token.startswith("note:") or ":note:" in token


def is_rest_token(token: str) -> bool:
    return token == "rest" or token.endswith(":rest")


def normalize_note_token(token: str) -> str:
    if not is_note_token(token):
        return token

    note_content = token.split("note:", 1)[1]
    parts = note_content.split(":")
    string_token = None
    fret_token = None

    for part in parts:
        if part.startswith("s") and string_token is None:
            string_token = part
        elif part.startswith("f") and fret_token is None:
            fret_token = part
        if string_token is not None and fret_token is not None:
            break

    if string_token is None or fret_token is None:
        return token
    return f"note:{string_token}:{fret_token}"


def validate_and_remove_downtune_token(tokens: Sequence[str]) -> Tuple[List[str], int]:
    filtered_tokens: List[str] = []
    downtune_value: Optional[int] = None

    for token in tokens:
        if token.startswith("downtune:"):
            if downtune_value is not None:
                raise ValueError("Multiple downtune tokens found in the same file.")
            try:
                downtune_value = int(token.split(":", 1)[1])
            except ValueError as exc:
                raise ValueError(f"Malformed downtune token: '{token}'") from exc
            if downtune_value % 12 != 0:
                raise ValueError(f"Unsupported non-standard tuning token: '{token}'")
            continue
        filtered_tokens.append(token)

    if downtune_value is None:
        raise ValueError("Missing required downtune token.")
    return filtered_tokens, downtune_value


def validate_note_token_ranges(tokens: Sequence[str]) -> None:
    for token in tokens:
        if not token.startswith("note:"):
            continue
        string_value, fret_value = parse_note_token(token)
        if not (MIN_VALID_STRING <= string_value <= MAX_VALID_STRING):
            raise ValueError(f"Unsupported string number in token '{token}'")
        if not (MIN_VALID_FRET <= fret_value <= MAX_VALID_FRET):
            raise ValueError(f"Unsupported fret number in token '{token}'")


def parse_note_token(token: str) -> Tuple[int, int]:
    try:
        _, string_token, fret_token = token.split(":")
        return int(string_token[1:]), int(fret_token[1:])
    except (ValueError, IndexError) as exc:
        raise ValueError(f"Malformed normalized note token: '{token}'") from exc


def shifted_note_token_is_valid(string_value: int, shifted_fret: int) -> bool:
    if string_value == 6:
        return MIN_VALID_FRET <= shifted_fret <= MAX_VALID_FRET
    return 0 <= shifted_fret <= MAX_VALID_FRET


def transpose_pitch_bearing_token(token: str, semitone_shift: int) -> Optional[str]:
    if token.startswith("note:"):
        string_value, fret_value = parse_note_token(token)
        shifted_fret = fret_value + semitone_shift
        if not shifted_note_token_is_valid(string_value, shifted_fret):
            return None
        return f"note:s{string_value}:f{shifted_fret}"

    if token.startswith("nfx:grace:fret"):
        fret_value = int(token.rsplit("fret", 1)[1])
        shifted_fret = fret_value + semitone_shift
        if not (0 <= shifted_fret <= 24):
            return None
        return f"nfx:grace:fret{shifted_fret}"

    if token.startswith("nfx:trill:fret"):
        fret_value = int(token.rsplit("fret", 1)[1])
        shifted_fret = fret_value + semitone_shift
        if not (0 <= shifted_fret <= 24):
            return None
        return f"nfx:trill:fret{shifted_fret}"

    if token.startswith("nfx:harmonic:3:fret"):
        fret_value = int(token.rsplit("fret", 1)[1])
        shifted_fret = fret_value + semitone_shift
        if not (12 <= shifted_fret <= 35):
            return None
        return f"nfx:harmonic:3:fret{shifted_fret}"

    if token.startswith("nfx:harmonic:2:pitch"):
        match = re.fullmatch(r"nfx:harmonic:2:pitch(-?\d+):octave(-?\d+)", token)
        if match is None:
            raise ValueError(f"Malformed harmonic pitch token: '{token}'")
        pitch_value = int(match.group(1))
        octave_value = int(match.group(2))
        shifted_pitch = pitch_value + semitone_shift
        if not (0 <= shifted_pitch <= 11):
            return None
        return f"nfx:harmonic:2:pitch{shifted_pitch}:octave{octave_value}"

    return token


def compute_valid_pitch_shift_values(tokens: Sequence[str]) -> List[int]:
    valid_shifts: List[int] = []
    for semitone_shift in PITCH_SHIFT_CANDIDATES:
        shift_is_valid = True
        for token in tokens:
            shifted_token = transpose_pitch_bearing_token(token, semitone_shift)
            if shifted_token is None:
                shift_is_valid = False
                break
        if shift_is_valid:
            valid_shifts.append(semitone_shift)
    return valid_shifts


def transpose_chunk_tokens(tokens: Sequence[str], semitone_shift: int) -> List[str]:
    shifted_tokens: List[str] = []
    for token in tokens:
        shifted_token = transpose_pitch_bearing_token(token, semitone_shift)
        if shifted_token is None:
            raise ValueError(f"Invalid pitch shift {semitone_shift} for token '{token}'")
        shifted_tokens.append(shifted_token)
    return shifted_tokens


def apply_audio_pitch_shift(audio_array: Any, sample_rate: int, semitone_shift: int) -> Any:
    torchaudio_error: Optional[Exception] = None
    try:
        import numpy as np
        import torch
        import torchaudio

        waveform_np = np.asarray(audio_array, dtype=np.float32)
        waveform = torch.from_numpy(waveform_np).unsqueeze(0)
        shifted_waveform = torchaudio.functional.pitch_shift(
            waveform,
            sample_rate=sample_rate,
            n_steps=semitone_shift,
            bins_per_octave=12,
        )
        return shifted_waveform.squeeze(0).cpu().numpy().astype(np.float32, copy=False)
    except Exception as exc:
        torchaudio_error = exc

    try:
        import numpy as np
        import librosa

        waveform_np = np.asarray(audio_array, dtype=np.float32)
        shifted_waveform = librosa.effects.pitch_shift(
            waveform_np,
            sr=sample_rate,
            n_steps=semitone_shift,
            bins_per_octave=12,
        )
        return np.asarray(shifted_waveform, dtype=np.float32)
    except Exception as exc:
        raise RuntimeError(
            "Pitch shift augmentation requires torchaudio or librosa support in the runtime environment. "
            f"torchaudio error: {torchaudio_error}; librosa error: {exc}"
        ) from exc


def clamp_augmented_tempo(tempo: int) -> int:
    return max(MIN_AUGMENTED_TEMPO, min(MAX_AUGMENTED_TEMPO, tempo))


def shift_tempo_value(tempo: int, bpm_delta: int) -> int:
    return clamp_augmented_tempo(int(tempo) + int(bpm_delta))


def scale_tempo_value(tempo: int, factor: float) -> int:
    scaled_tempo = int(round(float(tempo) * float(factor)))
    return clamp_augmented_tempo(scaled_tempo)


def rewrite_tempo_tokens(tokens: Sequence[str], bpm_delta: int) -> Tuple[List[str], int, int]:
    original_initial_tempo: Optional[int] = None
    updated_initial_tempo: Optional[int] = None
    updated_tokens: List[str] = []

    for token in tokens:
        if token.startswith("tempo:"):
            original_tempo = int(token.split(":", 1)[1])
            updated_tempo = shift_tempo_value(original_tempo, bpm_delta)
            if original_initial_tempo is None:
                original_initial_tempo = original_tempo
                updated_initial_tempo = updated_tempo
            updated_tokens.append(f"tempo:{updated_tempo}")
            continue

        if is_tempo_change_token(token):
            original_tempo = extract_tempo_change_value(token)
            updated_tempo = shift_tempo_value(original_tempo, bpm_delta)
            token_prefix = token.rsplit(":", 1)[0]
            updated_tokens.append(f"{token_prefix}:{updated_tempo}")
            continue

        updated_tokens.append(token)

    if original_initial_tempo is None or updated_initial_tempo is None:
        original_initial_tempo = extract_initial_tempo(tokens)
        updated_initial_tempo = shift_tempo_value(original_initial_tempo, bpm_delta)

    return updated_tokens, original_initial_tempo, updated_initial_tempo


def rewrite_tempo_tokens_with_factor(tokens: Sequence[str], factor: float) -> Tuple[List[str], int, int]:
    original_initial_tempo: Optional[int] = None
    updated_initial_tempo: Optional[int] = None
    updated_tokens: List[str] = []

    for token in tokens:
        if token.startswith("tempo:"):
            original_tempo = int(token.split(":", 1)[1])
            updated_tempo = scale_tempo_value(original_tempo, factor)
            if original_initial_tempo is None:
                original_initial_tempo = original_tempo
                updated_initial_tempo = updated_tempo
            updated_tokens.append(f"tempo:{updated_tempo}")
            continue

        if is_tempo_change_token(token):
            original_tempo = extract_tempo_change_value(token)
            updated_tempo = scale_tempo_value(original_tempo, factor)
            token_prefix = token.rsplit(":", 1)[0]
            updated_tokens.append(f"{token_prefix}:{updated_tempo}")
            continue

        updated_tokens.append(token)

    if original_initial_tempo is None or updated_initial_tempo is None:
        original_initial_tempo = extract_initial_tempo(tokens)
        updated_initial_tempo = scale_tempo_value(original_initial_tempo, factor)

    return updated_tokens, original_initial_tempo, updated_initial_tempo


def apply_audio_time_scale(audio_array: Any, sample_rate: int, rate: float) -> Any:
    torchaudio_error: Optional[Exception] = None
    try:
        import numpy as np
        import torch
        import torchaudio

        if hasattr(torchaudio, "sox_effects") and hasattr(torchaudio.sox_effects, "apply_effects_tensor"):
            waveform_np = np.asarray(audio_array, dtype=np.float32)
            waveform = torch.from_numpy(waveform_np).unsqueeze(0)
            stretched_waveform, stretched_sample_rate = torchaudio.sox_effects.apply_effects_tensor(
                waveform,
                sample_rate,
                effects=[["tempo", f"{rate:.8f}"]],
            )
            if stretched_sample_rate != sample_rate:
                raise RuntimeError(
                    f"torchaudio sox tempo effect changed sample rate unexpectedly: {stretched_sample_rate} != {sample_rate}"
                )
            return stretched_waveform.squeeze(0).cpu().numpy().astype(np.float32, copy=False)
        raise RuntimeError("torchaudio.sox_effects.apply_effects_tensor is unavailable in this runtime.")
    except Exception as exc:
        torchaudio_error = exc

    try:
        import numpy as np
        import librosa

        waveform_np = np.asarray(audio_array, dtype=np.float32)
        stretched_waveform = librosa.effects.time_stretch(waveform_np, rate=rate)
        return np.asarray(stretched_waveform, dtype=np.float32)
    except Exception as exc:
        raise RuntimeError(
            "Tempo scaling augmentation requires torchaudio sox effects or librosa support in the runtime environment. "
            f"torchaudio error: {torchaudio_error}; librosa error: {exc}"
        ) from exc


def apply_pitch_shift_augmentation(
    payload: AudioAugmentationPayload,
    sample_rate: int,
    rng: random.Random,
    context: AudioAugmentationContext,
) -> AudioAugmentationPayload:
    del context
    valid_shifts = compute_valid_pitch_shift_values(payload.tokens)
    if not valid_shifts:
        return AudioAugmentationPayload(
            audio_array=payload.audio_array,
            tokens=list(payload.tokens),
            text=payload.text,
        )

    semitone_shift = rng.choice(valid_shifts)
    shifted_tokens = transpose_chunk_tokens(payload.tokens, semitone_shift)
    shifted_audio_array = apply_audio_pitch_shift(payload.audio_array, sample_rate, semitone_shift)
    if not shifted_audio_array:
        raise RuntimeError(f"Pitch shift augmentation produced an empty waveform for semitone shift {semitone_shift}.")

    return AudioAugmentationPayload(
        audio_array=shifted_audio_array,
        tokens=shifted_tokens,
        text=" ".join(shifted_tokens),
    )


def expand_repeat_tokens(tokens: Sequence[str]) -> List[str]:
    expanded_tokens: List[str] = []
    notes_so_far: List[str] = []
    repeated_notes: List[str] = []
    repeat_active = False
    final_measure = False
    num_repeats = 0

    for token in tokens:
        if "repeat_alternative" in token:
            raise ValueError("repeat_alternative not supported")

        if "measure:repeat_open" in token:
            repeated_notes = []
            repeat_active = True
            continue

        if repeat_active:
            if "measure:repeat_close" in token:
                final_measure = True
                num_repeats = parse_repeat_count(token)
                continue
            if is_repeat_boundary(token) and final_measure:
                final_measure = False
                repeat_active = False
                for _ in range(num_repeats):
                    expanded_tokens.extend(repeated_notes)
                continue

            repeated_notes.append(token)
            expanded_tokens.append(token)
            continue

        if "measure:repeat_close" in token:
            final_measure = True
            num_repeats = parse_repeat_count(token)
            continue

        if is_repeat_boundary(token) and final_measure:
            final_measure = False
            for _ in range(num_repeats):
                expanded_tokens.extend(notes_so_far)
            continue

        expanded_tokens.append(token)
        notes_so_far.append(token)

    if final_measure:
        source_tokens = repeated_notes if repeat_active else notes_so_far
        for _ in range(num_repeats):
            expanded_tokens.extend(source_tokens)

    return expanded_tokens


def parse_repeat_count(token: str) -> int:
    try:
        return int(token.split("measure:repeat_close:", 1)[1])
    except (IndexError, ValueError) as exc:
        raise ValueError(f"Invalid repeat close token: '{token}'") from exc


def is_repeat_boundary(token: str) -> bool:
    return token == "new_measure" or token == "end"


def sample_chunk(
    song: NormalizedDadaGPSong,
    min_duration_seconds: float,
    rng: random.Random,
    deterministic_index: Optional[int] = None,
) -> Dict[str, Any]:
    if deterministic_index is None:
        start_body_index = rng.choice(song.note_start_indices)
    else:
        start_body_index = song.note_start_indices[deterministic_index % len(song.note_start_indices)]

    return build_chunk_from_start_body_index(song, min_duration_seconds, start_body_index)


def build_chunk_from_start_body_index(
    song: NormalizedDadaGPSong,
    min_duration_seconds: float,
    start_body_index: int,
) -> Dict[str, Any]:
    if start_body_index < 0 or start_body_index >= len(song.body_tokens):
        raise IndexError(f"Invalid body token start index {start_body_index} for sample_id={song.sample_id}")

    start_time = song.body_token_times[start_body_index]
    target_end = start_time + min_duration_seconds
    end_body_index = len(song.body_tokens)

    for index in range(start_body_index, len(song.body_tokens)):
        token = song.body_tokens[index]
        token_time = song.body_token_times[index]
        if token.startswith(WAIT_PREFIX):
            wait_ticks = int(token.split(":", 1)[1])
            wait_end = token_time + (
                wait_ticks / ticks_per_second(resolve_tempo_before_index(song.body_tokens, index, song.initial_tempo))
            )
            if wait_end >= target_end:
                end_body_index = index + 1
                break

    chunk_body_tokens = song.body_tokens[start_body_index:end_body_index]
    if not chunk_body_tokens:
        chunk_body_tokens = [song.body_tokens[start_body_index]]

    if end_body_index < len(song.body_tokens):
        end_time = body_index_end_time(song.body_tokens, song.body_token_times, end_body_index - 1, song.initial_tempo)
    else:
        end_time = song.total_duration_seconds

    chunk_tokens = song.global_header_tokens + chunk_body_tokens
    return {
        "tokens": chunk_tokens,
        "text": " ".join(chunk_tokens),
        "start_time": start_time,
        "end_time": max(end_time, start_time),
        "sample_id": song.sample_id,
        "dataset_name": song.dataset_name,
        "tab_path": song.tab_path,
        "audio_path": song.audio_path,
        "metadata": dict(song.metadata),
    }


def find_closest_later_note_index(song: NormalizedDadaGPSong, current_note_index: int, target_time: float) -> Optional[int]:
    if current_note_index >= len(song.note_start_indices) - 1:
        return None

    note_times = [song.body_token_times[index] for index in song.note_start_indices]
    search_start = current_note_index + 1
    insertion = bisect.bisect_left(note_times, target_time, lo=search_start)
    candidate_indices: List[int] = []
    if insertion < len(note_times):
        candidate_indices.append(insertion)
    if insertion - 1 >= search_start:
        candidate_indices.append(insertion - 1)

    if not candidate_indices:
        return None

    return min(candidate_indices, key=lambda index: (abs(note_times[index] - target_time), note_times[index]))


def build_eval_chunk_schedule(
    song: NormalizedDadaGPSong,
    min_duration_seconds: float,
    eval_hop_seconds: float,
) -> List[int]:
    if not song.note_start_indices:
        return []

    scheduled_note_indices = [0]
    current_note_index = 0

    while True:
        current_start_body_index = song.note_start_indices[current_note_index]
        current_chunk = build_chunk_from_start_body_index(song, min_duration_seconds, current_start_body_index)
        if current_chunk["end_time"] >= song.total_duration_seconds:
            break

        current_start_time = song.body_token_times[current_start_body_index]
        target_time = current_start_time + eval_hop_seconds
        next_note_index = find_closest_later_note_index(song, current_note_index, target_time)
        if next_note_index is None or next_note_index <= current_note_index:
            break

        scheduled_note_indices.append(next_note_index)
        current_note_index = next_note_index

    return scheduled_note_indices


def find_first_note_at_or_after_time(
    song: NormalizedDadaGPSong, current_note_index: int, target_time: float
) -> Optional[int]:
    if current_note_index >= len(song.note_start_indices) - 1:
        return None

    note_times = [song.body_token_times[index] for index in song.note_start_indices]
    search_start = current_note_index + 1
    next_note_index = bisect.bisect_left(note_times, target_time, lo=search_start)
    if next_note_index >= len(note_times):
        return None
    return next_note_index


def find_first_note_after_time(song: NormalizedDadaGPSong, current_note_index: int, target_time: float) -> Optional[int]:
    if current_note_index >= len(song.note_start_indices) - 1:
        return None

    note_times = [song.body_token_times[index] for index in song.note_start_indices]
    search_start = current_note_index + 1
    next_note_index = bisect.bisect(note_times, target_time, lo=search_start)
    if next_note_index >= len(note_times):
        return None
    return next_note_index


def build_full_coverage_eval_chunk_schedule(
    song: NormalizedDadaGPSong,
    min_duration_seconds: float,
) -> List[int]:
    if not song.note_start_indices:
        return []

    scheduled_note_indices = [0]
    current_note_index = 0

    while True:
        current_start_body_index = song.note_start_indices[current_note_index]
        current_chunk = build_chunk_from_start_body_index(song, min_duration_seconds, current_start_body_index)
        if current_chunk["end_time"] >= song.total_duration_seconds:
            break

        next_note_index = find_first_note_after_time(song, current_note_index, current_chunk["end_time"])
        if next_note_index is None or next_note_index <= current_note_index:
            break

        scheduled_note_indices.append(next_note_index)
        current_note_index = next_note_index

    return scheduled_note_indices


def build_regular_train_chunk_schedule(
    song: NormalizedDadaGPSong,
    min_duration_seconds: float,
    train_hop_seconds: float,
) -> List[int]:
    if not song.note_start_indices:
        return []

    scheduled_note_indices = [0]
    current_note_index = 0

    while True:
        current_start_body_index = song.note_start_indices[current_note_index]
        current_chunk = build_chunk_from_start_body_index(song, min_duration_seconds, current_start_body_index)
        if current_chunk["end_time"] >= song.total_duration_seconds:
            break

        current_start_time = song.body_token_times[current_start_body_index]
        target_time = current_start_time + train_hop_seconds
        next_note_index = find_first_note_at_or_after_time(song, current_note_index, target_time)
        if next_note_index is None or next_note_index <= current_note_index:
            break

        scheduled_note_indices.append(next_note_index)
        current_note_index = next_note_index

    return scheduled_note_indices


def resolve_tempo_before_index(tokens: Sequence[str], index: int, initial_tempo: int) -> int:
    tempo = initial_tempo
    for token in tokens[: index + 1]:
        if token.startswith("tempo:"):
            tempo = int(token.split(":", 1)[1])
        elif is_tempo_change_token(token):
            tempo = extract_tempo_change_value(token)
    return tempo


def body_index_end_time(tokens: Sequence[str], token_times: Sequence[float], index: int, initial_tempo: int) -> float:
    token = tokens[index]
    start_time = token_times[index]
    if token.startswith(WAIT_PREFIX):
        wait_ticks = int(token.split(":", 1)[1])
        tempo = resolve_tempo_before_index(tokens, index, initial_tempo)
        return start_time + (wait_ticks / ticks_per_second(tempo))
    return start_time


class DadaGPChunkDataset:
    def __init__(
        self,
        rows: Sequence[Dict[str, str]],
        min_duration_seconds: float,
        target_sample_rate: int,
        max_label_length: int,
        seed: int,
        split_name: str,
        is_train: bool,
        eval_hop_seconds: float,
        train_sampling_mode: str = DEFAULT_TRAIN_SAMPLING_MODE,
        train_hop_seconds: Optional[float] = None,
        eval_schedule_mode: str = "hop",
        shift_audio: bool = False,
        verbose: bool = False,
        valid_token_set: Optional[Sequence[str]] = None,
        ignored_training_tokens: Optional[Sequence[str]] = None,
    ) -> None:
        self.rows = list(rows)
        self.min_duration_seconds = min_duration_seconds
        self.target_sample_rate = target_sample_rate
        self.max_label_length = max_label_length
        self.split_name = split_name
        self.is_train = is_train
        self.train_sampling_mode = train_sampling_mode
        self.train_hop_seconds = train_hop_seconds if train_hop_seconds is not None else min_duration_seconds
        self.eval_hop_seconds = eval_hop_seconds
        self.eval_schedule_mode = eval_schedule_mode
        self.shift_audio = shift_audio
        self.verbose = verbose
        self.valid_token_set = set(valid_token_set) if valid_token_set is not None else None
        self.ignored_training_tokens = list(ignored_training_tokens or [])
        self.rows, self.songs = self._load_valid_songs(self.rows)
        self.train_chunk_index = self._build_train_chunk_index()
        self.eval_chunk_index = self._build_eval_chunk_index()
        self.rng = random.Random(seed)

        if not self.songs:
            raise ValueError(f"No valid songs remained in split '{self.split_name}' after filtering.")
        if self.max_label_length < 2:
            raise ValueError("--max_label_length must be at least 2 so labels can contain content plus EOS.")
        if self.is_train and self.train_sampling_mode not in {"random", "regular"}:
            raise ValueError(f"Unsupported train_sampling_mode: {self.train_sampling_mode}")

    def __len__(self) -> int:
        if self.is_train:
            if self.train_sampling_mode == "regular":
                return len(self.train_chunk_index)
            return len(self.songs)
        return len(self.eval_chunk_index)

    def __getitem__(self, index: int) -> Dict[str, Any]:
        for attempt in range(MAX_AUDIO_LOAD_ATTEMPTS):
            candidate_index = self._resolve_candidate_index(index, attempt)
            song_index, song, row = self._resolve_dataset_entry(candidate_index)
            try:
                return self._build_item(candidate_index, song_index, song, row)
            except RuntimeError as exc:
                emit_verbose_warning(
                    self.verbose,
                    f"Skipping runtime sample_id={song.sample_id} from split '{self.split_name}' because audio "
                    f"loading/preparation failed: {exc}",
                )
                continue

        raise RuntimeError(
            f"Failed to load a valid audio chunk after {MAX_AUDIO_LOAD_ATTEMPTS} attempts in split '{self.split_name}'."
        )

    def _resolve_candidate_index(self, index: int, attempt: int) -> int:
        if attempt == 0:
            return index
        if self.is_train:
            if self.train_sampling_mode == "regular":
                return (index + attempt) % len(self.train_chunk_index)
            return self.rng.randrange(len(self.songs))
        return (index + attempt) % len(self.eval_chunk_index)

    def _resolve_dataset_entry(self, index: int) -> Tuple[int, NormalizedDadaGPSong, Dict[str, str]]:
        if self.is_train:
            if self.train_sampling_mode == "regular":
                song_index, _ = self.train_chunk_index[index]
            else:
                song_index = index
        else:
            song_index, _ = self.eval_chunk_index[index]
        return song_index, self.songs[song_index], self.rows[song_index]

    def _build_item(
        self,
        index: int,
        song_index: int,
        song: NormalizedDadaGPSong,
        row: Dict[str, str],
    ) -> Dict[str, Any]:
        if self.is_train:
            if self.train_sampling_mode == "regular":
                _, note_schedule_index = self.train_chunk_index[index]
                start_body_index = song.note_start_indices[note_schedule_index]
                chunk = build_chunk_from_start_body_index(song, self.min_duration_seconds, start_body_index)
            else:
                chunk = sample_chunk(song, self.min_duration_seconds, self.rng)
        else:
            _, note_schedule_index = self.eval_chunk_index[index]
            start_body_index = song.note_start_indices[note_schedule_index]
            chunk = build_chunk_from_start_body_index(song, self.min_duration_seconds, start_body_index)

        audio_shift_seconds = compute_audio_shift_seconds(song.initial_tempo) if self.shift_audio else 0.0
        audio_start_time = chunk["start_time"] + audio_shift_seconds
        audio_end_time = chunk["end_time"] + audio_shift_seconds
        audio_array = load_audio_chunk(
            record=row,
            start_time=audio_start_time,
            end_time=audio_end_time,
            target_sample_rate=self.target_sample_rate,
        )
        if getattr(audio_array, "size", 0) == 0:
            raise RuntimeError(
                f"Empty audio chunk for sample_id={chunk['sample_id']} audio_path={chunk['audio_path']} "
                f"start_time={audio_start_time:.4f} end_time={audio_end_time:.4f}"
            )

        return {
            "text": chunk["text"],
            "tokens": list(chunk["tokens"]),
            "audio_array": audio_array,
            "sample_id": chunk["sample_id"],
            "dataset_name": chunk["dataset_name"],
            "audio_path": chunk["audio_path"],
            "tab_path": chunk["tab_path"],
            "start_time": chunk["start_time"],
            "end_time": chunk["end_time"],
            "audio_start_time": audio_start_time,
            "audio_end_time": audio_end_time,
            "is_train": self.is_train,
        }

    def _build_train_chunk_index(self) -> List[Tuple[int, int]]:
        if not self.is_train or self.train_sampling_mode != "regular":
            return []

        index_map: List[Tuple[int, int]] = []
        for song_index, song in enumerate(self.songs):
            schedule = build_regular_train_chunk_schedule(
                song,
                min_duration_seconds=self.min_duration_seconds,
                train_hop_seconds=self.train_hop_seconds,
            )
            for note_schedule_index in schedule:
                index_map.append((song_index, note_schedule_index))
        return index_map

    def _build_eval_chunk_index(self) -> List[Tuple[int, int]]:
        if self.is_train:
            return []

        index_map: List[Tuple[int, int]] = []
        for song_index, song in enumerate(self.songs):
            if self.eval_schedule_mode == "hop":
                schedule = build_eval_chunk_schedule(
                    song,
                    min_duration_seconds=self.min_duration_seconds,
                    eval_hop_seconds=self.eval_hop_seconds,
                )
            elif self.eval_schedule_mode == "full_coverage":
                schedule = build_full_coverage_eval_chunk_schedule(
                    song,
                    min_duration_seconds=self.min_duration_seconds,
                )
            else:
                raise ValueError(f"Unsupported eval_schedule_mode: {self.eval_schedule_mode}")

            for note_schedule_index in schedule:
                index_map.append((song_index, note_schedule_index))
        return index_map

    def _load_valid_songs(
        self, rows: Sequence[Dict[str, str]]
    ) -> Tuple[List[Dict[str, str]], List[NormalizedDadaGPSong]]:
        kept_rows: List[Dict[str, str]] = []
        kept_songs: List[NormalizedDadaGPSong] = []

        for row in progress_iterable(rows, description=f"Preparing {self.split_name} dataset", total=len(rows)):
            try:
                song = normalize_dadagp_song(row, ignored_training_tokens=self.ignored_training_tokens)
            except Exception as exc:
                emit_verbose_warning(
                    self.verbose,
                    f"Skipping sample_id={row.get('sample_id', '<unknown>')} from split '{self.split_name}' "
                    f"because DadaGP loading/normalization failed: {exc}",
                )
                continue

            if self.valid_token_set is not None:
                invalid_tokens = collect_invalid_tokens(song.full_tokens_for_vocab, self.valid_token_set)
                if invalid_tokens:
                    emit_verbose_warning(
                        self.verbose,
                        f"Skipping sample_id={row.get('sample_id', '<unknown>')} from split '{self.split_name}' "
                        f"because it contains tokens outside the allowed vocabulary after note normalization: "
                        f"{', '.join(invalid_tokens[:10])}",
                    )
                    continue

            kept_rows.append(row)
            kept_songs.append(song)

        return kept_rows, kept_songs


def load_audio_chunk(
    record: Dict[str, str],
    start_time: float,
    end_time: float,
    target_sample_rate: int,
) -> Any:
    """
    Generic audio loader for paired audio chunks.

    Replace or extend this function if your datasets require custom path resolution or custom chunk extraction logic.
    The current implementation assumes `record["audio_path"]` points directly to a readable audio file.
    """

    audio_path = Path(record["audio_path"]).expanduser().resolve()
    if not audio_path.exists():
        raise FileNotFoundError(f"Audio path does not exist: '{audio_path}'")
    if end_time <= start_time:
        raise RuntimeError(
            f"Requested invalid audio window for '{audio_path}': start_time={start_time:.4f}, end_time={end_time:.4f}"
        )

    try:
        import numpy as np
        import torchaudio

        info = torchaudio.info(str(audio_path))
        source_sample_rate = info.sample_rate
        frame_offset = max(0, int(math.floor(start_time * source_sample_rate)))
        num_frames = max(1, int(math.ceil((end_time - start_time) * source_sample_rate)))
        waveform, sample_rate = torchaudio.load(str(audio_path), frame_offset=frame_offset, num_frames=num_frames)
        if waveform.numel() == 0:
            raise RuntimeError(
                f"torchaudio returned an empty waveform for '{audio_path}' "
                f"(start_time={start_time:.4f}, end_time={end_time:.4f})"
            )
        if waveform.shape[0] > 1:
            waveform = waveform.mean(dim=0, keepdim=True)
        waveform = waveform.squeeze(0)
        if sample_rate != target_sample_rate:
            waveform = torchaudio.functional.resample(waveform, sample_rate, target_sample_rate)
        audio = waveform.cpu().numpy().astype(np.float32, copy=False)
        if audio.size == 0:
            raise RuntimeError(
                f"torchaudio returned an empty audio chunk for '{audio_path}' "
                f"(start_time={start_time:.4f}, end_time={end_time:.4f})"
            )
        return audio
    except Exception:
        pass

    try:
        import numpy as np
        import librosa

        audio, _ = librosa.load(
            str(audio_path),
            sr=target_sample_rate,
            mono=True,
            offset=max(0.0, start_time),
            duration=max(1e-6, end_time - start_time),
        )
        if audio.size == 0:
            raise RuntimeError(
                f"librosa returned an empty audio chunk for '{audio_path}' "
                f"(start_time={start_time:.4f}, end_time={end_time:.4f})"
            )
        result = np.asarray(audio, dtype=np.float32)
        if result.size == 0:
            raise RuntimeError(
                f"librosa returned an empty audio array for '{audio_path}' "
                f"(start_time={start_time:.4f}, end_time={end_time:.4f})"
            )
        return result
    except Exception as exc:
        raise RuntimeError(
            "Audio loading failed. Install torchaudio or librosa in the target runtime session, or edit load_audio_chunk() "
            "for your environment."
        ) from exc


def build_or_load_tokenizer(
    tokenizer_root: Path,
    rebuild: bool,
    token_list_path: Path,
    imports: Dict[str, Any],
) -> Any:
    tokenizer_dir = tokenizer_root
    tokenizer_json = tokenizer_dir / "tokenizer.json"
    if tokenizer_json.exists() and not rebuild:
        return imports["PreTrainedTokenizerFast"].from_pretrained(str(tokenizer_dir))

    tokenizer_dir.mkdir(parents=True, exist_ok=True)
    vocab = load_vocab_from_json(token_list_path)
    specials_in_order = [
        SPECIAL_TOKENS["pad_token"],
        SPECIAL_TOKENS["bos_token"],
        SPECIAL_TOKENS["eos_token"],
        SPECIAL_TOKENS["unk_token"],
    ]
    word_to_id = {token: index for index, token in enumerate(specials_in_order)}

    for token in vocab:
        if token not in word_to_id:
            word_to_id[token] = len(word_to_id)

    backend = imports["Tokenizer"](imports["WordLevel"](vocab=word_to_id, unk_token=SPECIAL_TOKENS["unk_token"]))
    backend.pre_tokenizer = imports["WhitespaceSplit"]()
    backend.post_processor = imports["TemplateProcessing"](
        single=f"{SPECIAL_TOKENS['bos_token']} $A {SPECIAL_TOKENS['eos_token']}",
        special_tokens=[
            (SPECIAL_TOKENS["bos_token"], word_to_id[SPECIAL_TOKENS["bos_token"]]),
            (SPECIAL_TOKENS["eos_token"], word_to_id[SPECIAL_TOKENS["eos_token"]]),
        ],
    )

    tokenizer = imports["PreTrainedTokenizerFast"](
        tokenizer_object=backend,
        bos_token=SPECIAL_TOKENS["bos_token"],
        eos_token=SPECIAL_TOKENS["eos_token"],
        unk_token=SPECIAL_TOKENS["unk_token"],
        pad_token=SPECIAL_TOKENS["pad_token"],
        model_max_length=448,
        padding_side="right",
        truncation_side="right",
    )
    tokenizer.save_pretrained(str(tokenizer_dir))
    return tokenizer


def load_vocab_from_json(path: Path) -> List[str]:
    vocab: List[str] = []
    seen = set()
    for token in load_token_list_json(path):
        if not should_keep_token_for_training(token):
            continue
        if token not in seen:
            seen.add(token)
            vocab.append(token)
    if not vocab:
        raise ValueError(f"Token list JSON '{path}' did not yield any usable tokens.")
    return vocab


def collect_invalid_tokens(tokens: Sequence[str], valid_token_set: Sequence[str]) -> List[str]:
    seen_invalid = []
    seen_lookup = set()
    for token in tokens:
        if token not in valid_token_set and token not in seen_lookup:
            seen_lookup.add(token)
            seen_invalid.append(token)
    return seen_invalid


def extract_valid_token_set(tokenizer: Any) -> List[str]:
    vocab = tokenizer.get_vocab()
    special_tokens = set(tokenizer.all_special_tokens)
    return [token for token in vocab.keys() if token not in special_tokens]


def load_token_list_json(path: Path) -> List[str]:
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)

    if isinstance(payload, dict):
        if "tokens" not in payload:
            raise ValueError(f"Token list JSON '{path}' must contain a top-level 'tokens' key when using an object.")
        payload = payload["tokens"]

    if not isinstance(payload, list):
        raise ValueError(f"Token list JSON '{path}' must be a list of tokens or an object with a 'tokens' list.")

    normalized_tokens: List[str] = []
    for item in payload:
        if not isinstance(item, str):
            raise ValueError(f"Token list JSON '{path}' contains a non-string token: {item!r}")
        token = normalize_token(item.strip())
        if token:
            normalized_tokens.append(token)
    return normalized_tokens


def load_ignored_training_tokens(ignore_token_list_path: Optional[Path], known_token_set: Sequence[str]) -> List[str]:
    if ignore_token_list_path is None:
        return []

    ignored_tokens: List[str] = []
    seen = set()
    for token in load_token_list_json(ignore_token_list_path):
        if token not in seen:
            seen.add(token)
            ignored_tokens.append(token)

    known_lookup = set(known_token_set)
    unknown_tokens = sorted(token for token in ignored_tokens if token not in known_lookup)
    if unknown_tokens:
        preview = ", ".join(unknown_tokens[:20])
        raise ValueError(
            f"Ignore token list '{ignore_token_list_path}' contains tokens not present in the known token set: "
            f"{preview}"
        )

    return ignored_tokens


def emit_verbose_warning(verbose: bool, message: str) -> None:
    if verbose:
        warnings.warn(message)


def progress_iterable(items: Sequence[Any], description: str, total: Optional[int] = None) -> Sequence[Any]:
    try:
        from tqdm.auto import tqdm

        return tqdm(items, desc=description, total=total)
    except ImportError:
        return items


def write_wave_file(path: Path, audio_array: Sequence[float], sample_rate: int) -> None:
    clipped = [max(-1.0, min(1.0, float(sample))) for sample in audio_array]
    pcm = array.array("h", (int(sample * 32767.0) for sample in clipped))
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(sample_rate)
        handle.writeframes(pcm.tobytes())


def sanitize_filename_component(value: str, max_length: int = 120) -> str:
    sanitized = re.sub(r"[^A-Za-z0-9._-]+", "_", value).strip("._-")
    if not sanitized:
        sanitized = "sample"
    return sanitized[:max_length]


def build_decode_ready_chunk_text(tokens: Sequence[str]) -> str:
    header_tokens = [token for token in tokens if token.startswith("tempo:")]
    body_tokens = [token for token in tokens if not token.startswith("tempo:") and token != "start"]
    if not header_tokens:
        raise ValueError("Chunk is missing an initial tempo token required for GP5 decode.")

    decode_body_tokens = [restore_decode_token(token) for token in body_tokens]
    wrapped_tokens = ["unknown", "downtune:0", header_tokens[0], "start", "new_measure"] + decode_body_tokens + ["end"]
    return "\n".join(wrapped_tokens) + "\n"


def restore_decode_token(token: str) -> str:
    if token.startswith("note:"):
        return f"clean0:{token}"
    if token == "rest":
        return "clean0:rest"
    return token


def try_decode_chunk_to_gp5(decode_text: str, gp5_output_path: Path) -> Optional[str]:
    try:
        from dadaGP import DadaGP

        with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=True, encoding="utf-8") as handle:
            handle.write(decode_text)
            handle.flush()
            DadaGP.decode(handle.name, str(gp5_output_path))
        return None
    except Exception as exc:
        return str(exc)


def export_alignment_examples(
    dataset: DadaGPChunkDataset,
    output_dir: Path,
    sample_rate: int,
    max_examples: int,
) -> None:
    alignment_dir = output_dir / "alignment_check"
    alignment_dir.mkdir(parents=True, exist_ok=True)

    num_examples = min(max_examples, len(dataset))
    summary: List[Dict[str, Any]] = []

    for index in progress_iterable(
        list(range(num_examples)),
        description=f"Exporting {dataset.split_name} alignment examples",
        total=num_examples,
    ):
        example = dataset[index]
        safe_sample_id = sanitize_filename_component(str(example["sample_id"]))
        stem = f"{index:04d}_{safe_sample_id}"
        audio_path = alignment_dir / f"{stem}.wav"
        text_path = alignment_dir / f"{stem}.txt"
        gp5_path = alignment_dir / f"{stem}.gp5"
        meta_path = alignment_dir / f"{stem}.json"

        write_wave_file(audio_path, example["audio_array"], sample_rate)
        text_path.write_text(example["text"] + "\n", encoding="utf-8")
        decode_error = None
        gp5_file = None

        try:
            decode_text = build_decode_ready_chunk_text(example["tokens"])
            decode_error = try_decode_chunk_to_gp5(decode_text, gp5_path)
            if decode_error is None:
                gp5_file = str(gp5_path)
        except Exception as exc:
            decode_error = str(exc)

        metadata = {
            "index": index,
            "sample_id": example["sample_id"],
            "dataset_name": example["dataset_name"],
            "tab_path": example["tab_path"],
            "audio_path": example["audio_path"],
            "start_time": example["start_time"],
            "end_time": example["end_time"],
            "audio_start_time": example["audio_start_time"],
            "audio_end_time": example["audio_end_time"],
            "tokens": example["tokens"],
            "text_file": str(text_path),
            "audio_file": str(audio_path),
            "gp5_file": gp5_file,
            "gp5_decode_error": decode_error,
        }
        meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        summary.append(metadata)

    (alignment_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


def build_seq2seq_training_arguments(
    seq2seq_training_arguments_cls: Any,
    args: argparse.Namespace,
    output_dir: Path,
    report_to: Sequence[str],
) -> Any:
    signature = inspect.signature(seq2seq_training_arguments_cls.__init__)
    supported = set(signature.parameters.keys())

    kwargs: Dict[str, Any] = {
        "output_dir": str(output_dir),
        "per_device_train_batch_size": args.per_device_train_batch_size,
        "per_device_eval_batch_size": args.per_device_eval_batch_size,
        "gradient_accumulation_steps": args.gradient_accumulation_steps,
        "learning_rate": args.learning_rate,
        "weight_decay": args.weight_decay,
        "warmup_steps": args.warmup_steps,
        "num_train_epochs": args.num_train_epochs,
        "predict_with_generate": True,
        "generation_max_length": args.generation_max_length,
        "logging_steps": args.logging_steps,
        "eval_steps": args.eval_steps,
        "save_steps": args.save_steps,
        "save_total_limit": args.save_total_limit,
        "dataloader_num_workers": args.dataloader_num_workers,
        "fp16": args.fp16,
        "bf16": args.bf16,
        "report_to": list(report_to),
        "remove_unused_columns": False,
        "label_names": ["labels"],
    }

    if args.wandb_run_name is not None and "run_name" in supported:
        kwargs["run_name"] = args.wandb_run_name

    if "evaluation_strategy" in supported:
        kwargs["evaluation_strategy"] = "steps"
    elif "eval_strategy" in supported:
        kwargs["eval_strategy"] = "steps"

    if "save_strategy" in supported:
        kwargs["save_strategy"] = "steps"

    if "load_best_model_at_end" in supported:
        kwargs["load_best_model_at_end"] = True
    if "metric_for_best_model" in supported:
        kwargs["metric_for_best_model"] = "eval_loss"
    if "greater_is_better" in supported:
        kwargs["greater_is_better"] = False

    if "disable_tqdm" in supported:
        kwargs["disable_tqdm"] = True

    filtered_kwargs = {key: value for key, value in kwargs.items() if key in supported}
    return seq2seq_training_arguments_cls(**filtered_kwargs)


def build_seq2seq_trainer(
    seq2seq_trainer_cls: Any,
    model: Any,
    training_args: Any,
    train_dataset: Any,
    eval_dataset: Any,
    data_collator: Any,
    tokenizer: Any,
    compute_metrics: Any,
) -> Any:
    signature = inspect.signature(seq2seq_trainer_cls.__init__)
    supported = set(signature.parameters.keys())

    kwargs: Dict[str, Any] = {
        "model": model,
        "args": training_args,
        "train_dataset": train_dataset,
        "eval_dataset": eval_dataset,
        "data_collator": data_collator,
        "compute_metrics": compute_metrics,
    }

    if "tokenizer" in supported:
        kwargs["tokenizer"] = tokenizer
    elif "processing_class" in supported:
        kwargs["processing_class"] = tokenizer

    filtered_kwargs = {key: value for key, value in kwargs.items() if key in supported}
    return seq2seq_trainer_cls(**filtered_kwargs)


def configure_custom_tokenizer_generation(model: Any, tokenizer: Any, generation_max_length: int) -> None:
    def remove_attribute(config: Any, name: str) -> None:
        if config is None:
            return
        try:
            if hasattr(config, name):
                delattr(config, name)
        except Exception:
            pass
        config_dict = getattr(config, "__dict__", None)
        if isinstance(config_dict, dict):
            config_dict.pop(name, None)

    config = getattr(model, "config", None)
    if config is not None:
        config.pad_token_id = tokenizer.pad_token_id
        config.bos_token_id = tokenizer.bos_token_id
        config.eos_token_id = tokenizer.eos_token_id
        config.decoder_start_token_id = tokenizer.bos_token_id

    generation_config = getattr(model, "generation_config", None)
    if generation_config is None:
        if config is None:
            return
        generation_config = config
    else:
        if hasattr(config, "max_length"):
            config.max_length = None
        if hasattr(config, "forced_decoder_ids"):
            config.forced_decoder_ids = None
        if hasattr(config, "suppress_tokens"):
            config.suppress_tokens = None
        if hasattr(config, "begin_suppress_tokens"):
            config.begin_suppress_tokens = None
        for attribute_name in (
            "language",
            "task",
            "return_timestamps",
            "no_timestamps_token_id",
            "no_speech_threshold",
            "lang_to_id",
            "task_to_id",
        ):
            remove_attribute(config, attribute_name)

    generation_config.pad_token_id = tokenizer.pad_token_id
    generation_config.bos_token_id = tokenizer.bos_token_id
    generation_config.eos_token_id = tokenizer.eos_token_id
    generation_config.decoder_start_token_id = tokenizer.bos_token_id
    generation_config.max_length = generation_max_length
    generation_config.forced_decoder_ids = None
    generation_config.suppress_tokens = []

    if hasattr(generation_config, "begin_suppress_tokens"):
        generation_config.begin_suppress_tokens = []
    for attribute_name in (
        "language",
        "task",
        "return_timestamps",
        "no_timestamps_token_id",
        "no_speech_threshold",
        "lang_to_id",
        "task_to_id",
    ):
        remove_attribute(generation_config, attribute_name)


def validate_eval_generation_safety(model: Any, tokenizer_size: int) -> None:
    def validate_scalar(config_name: str, field_name: str, value: Any) -> None:
        if value is None:
            return
        if not isinstance(value, int):
            raise ValueError(f"{config_name}.{field_name} must be an int or None, got {type(value).__name__}.")
        if value < 0 or value >= tokenizer_size:
            raise ValueError(
                f"{config_name}.{field_name} contains out-of-range token id {value}; tokenizer size is {tokenizer_size}."
            )

    def validate_list(config_name: str, field_name: str, values: Any) -> None:
        if values is None:
            return
        if not isinstance(values, (list, tuple)):
            raise ValueError(f"{config_name}.{field_name} must be a list/tuple or None, got {type(values).__name__}.")
        invalid = [value for value in values if not isinstance(value, int) or value < 0 or value >= tokenizer_size]
        if invalid:
            raise ValueError(
                f"{config_name}.{field_name} contains out-of-range token ids {invalid}; tokenizer size is {tokenizer_size}."
            )

    def validate_forced_decoder_ids(config_name: str, values: Any) -> None:
        if values is None:
            return
        if not isinstance(values, (list, tuple)):
            raise ValueError(
                f"{config_name}.forced_decoder_ids must be a list/tuple of pairs or None, got {type(values).__name__}."
            )
        invalid: List[Any] = []
        for item in values:
            if not isinstance(item, (list, tuple)) or len(item) != 2:
                invalid.append(item)
                continue
            token_id = item[1]
            if not isinstance(token_id, int) or token_id < 0 or token_id >= tokenizer_size:
                invalid.append(item)
        if invalid:
            raise ValueError(
                f"{config_name}.forced_decoder_ids contains invalid entries {invalid}; tokenizer size is {tokenizer_size}."
            )

    def validate_prompt_attrs_disabled(config_name: str, config: Any) -> None:
        if config is None:
            return
        for attribute_name in (
            "language",
            "task",
            "return_timestamps",
            "no_timestamps_token_id",
            "no_speech_threshold",
            "lang_to_id",
            "task_to_id",
        ):
            if hasattr(config, attribute_name):
                raise ValueError(
                    f"{config_name}.{attribute_name} must be absent for custom-tokenizer eval generation."
                )

    generation_config = getattr(model, "generation_config", None)
    configs_to_validate = [("model.generation_config", generation_config)]
    if generation_config is None:
        configs_to_validate.append(("model.config", getattr(model, "config", None)))
    else:
        config = getattr(model, "config", None)
        if config is not None:
            if getattr(config, "max_length", None) is not None:
                raise ValueError("model.config.max_length must be unset when model.generation_config is available.")
            if getattr(config, "suppress_tokens", None) not in (None,):
                raise ValueError("model.config.suppress_tokens must be unset when model.generation_config is available.")
            if getattr(config, "forced_decoder_ids", None) is not None:
                raise ValueError("model.config.forced_decoder_ids must be unset when model.generation_config is available.")
            if getattr(config, "begin_suppress_tokens", None) not in (None,):
                raise ValueError(
                    "model.config.begin_suppress_tokens must be unset when model.generation_config is available."
                )

    for config_name, config in configs_to_validate:
        if config is None:
            continue
        validate_scalar(config_name, "pad_token_id", getattr(config, "pad_token_id", None))
        validate_scalar(config_name, "bos_token_id", getattr(config, "bos_token_id", None))
        validate_scalar(config_name, "eos_token_id", getattr(config, "eos_token_id", None))
        validate_scalar(config_name, "decoder_start_token_id", getattr(config, "decoder_start_token_id", None))
        validate_list(config_name, "suppress_tokens", getattr(config, "suppress_tokens", None))
        validate_list(config_name, "begin_suppress_tokens", getattr(config, "begin_suppress_tokens", None))
        validate_forced_decoder_ids(config_name, getattr(config, "forced_decoder_ids", None))
        validate_prompt_attrs_disabled(config_name, config)


def build_loss_progress_callback(trainer_callback_cls: Any) -> Any:
    class LossProgressCallback(trainer_callback_cls):
        def __init__(self) -> None:
            self.progress_bar = None
            self.latest_train_loss: Optional[float] = None
            self.latest_val_loss: Optional[float] = None
            self.latest_step: int = 0
            self.latest_epoch: Optional[float] = None

        def _postfix(self) -> Dict[str, str]:
            return {
                "step": str(self.latest_step),
                "epoch": "NA" if self.latest_epoch is None else f"{self.latest_epoch:.2f}",
                "train_loss": "NA" if self.latest_train_loss is None else f"{self.latest_train_loss:.4f}",
                "eval_loss": "NA" if self.latest_val_loss is None else f"{self.latest_val_loss:.4f}",
            }

        def _refresh(self) -> None:
            if self.progress_bar is not None:
                self.progress_bar.set_postfix(self._postfix(), refresh=False)

        def on_train_begin(self, args, state, control, **kwargs):
            try:
                from tqdm.auto import tqdm

                total = getattr(state, "max_steps", None)
                if total is not None and total > 0:
                    self.progress_bar = tqdm(total=total, desc="Training", dynamic_ncols=True)
                    self._refresh()
            except ImportError:
                self.progress_bar = None
            return control

        def on_step_end(self, args, state, control, **kwargs):
            self.latest_step = int(getattr(state, "global_step", 0))
            epoch = getattr(state, "epoch", None)
            self.latest_epoch = None if epoch is None else float(epoch)
            if self.progress_bar is not None:
                self.progress_bar.n = self.latest_step
                self._refresh()
                self.progress_bar.refresh()
            return control

        def on_log(self, args, state, control, logs=None, **kwargs):
            self.latest_step = int(getattr(state, "global_step", 0))
            epoch = getattr(state, "epoch", None)
            self.latest_epoch = None if epoch is None else float(epoch)
            if logs:
                if "loss" in logs and logs["loss"] is not None:
                    self.latest_train_loss = float(logs["loss"])
                if "eval_loss" in logs and logs["eval_loss"] is not None:
                    self.latest_val_loss = float(logs["eval_loss"])
                self._refresh()
            return control

        def on_evaluate(self, args, state, control, metrics=None, **kwargs):
            self.latest_step = int(getattr(state, "global_step", 0))
            epoch = getattr(state, "epoch", None)
            self.latest_epoch = None if epoch is None else float(epoch)
            if metrics and metrics.get("eval_loss") is not None:
                self.latest_val_loss = float(metrics["eval_loss"])
                self._refresh()
            return control

        def on_train_end(self, args, state, control, **kwargs):
            self.latest_step = int(getattr(state, "global_step", 0))
            epoch = getattr(state, "epoch", None)
            self.latest_epoch = None if epoch is None else float(epoch)
            if self.progress_bar is not None:
                self.progress_bar.n = self.latest_step
                self._refresh()
                self.progress_bar.close()
                self.progress_bar = None
            return control

    return LossProgressCallback()


def resolve_report_to_targets(args: argparse.Namespace) -> List[str]:
    targets: List[str] = []
    seen = set()
    for target in args.report_to or []:
        normalized = str(target).strip()
        if not normalized or normalized in seen:
            continue
        seen.add(normalized)
        targets.append(normalized)

    if args.use_wandb and "wandb" not in seen:
        targets.append("wandb")
    return targets


def ensure_wandb_available(args: argparse.Namespace, report_to: Sequence[str]) -> None:
    if not args.use_wandb and "wandb" not in report_to:
        return
    try:
        import wandb  # noqa: F401
    except ImportError as exc:
        raise RuntimeError(
            "Weights & Biases logging was requested, but the 'wandb' package is not installed in this environment."
        ) from exc


def set_env_if_cli_provided(env_name: str, value: Optional[Any]) -> None:
    if value is None:
        return
    if isinstance(value, (list, tuple)):
        os.environ[env_name] = ",".join(str(item) for item in value if str(item).strip())
        return
    os.environ[env_name] = str(value)


def configure_wandb_environment(args: argparse.Namespace, report_to: Sequence[str], output_dir: Path) -> Optional[Path]:
    if not args.use_wandb:
        return None

    set_env_if_cli_provided("WANDB_PROJECT", args.wandb_project)
    set_env_if_cli_provided("WANDB_ENTITY", args.wandb_entity)
    set_env_if_cli_provided("WANDB_NAME", args.wandb_run_name)
    set_env_if_cli_provided("WANDB_RUN_GROUP", args.wandb_group)
    set_env_if_cli_provided("WANDB_JOB_TYPE", args.wandb_job_type)
    set_env_if_cli_provided("WANDB_TAGS", args.wandb_tags)
    set_env_if_cli_provided("WANDB_MODE", args.wandb_mode)
    wandb_dir = output_dir / "wandb"
    wandb_dir.mkdir(parents=True, exist_ok=True)
    os.environ["WANDB_DIR"] = str(wandb_dir)
    return wandb_dir


def clear_wandb_environment() -> None:
    for env_name in (
        "WANDB_PROJECT",
        "WANDB_ENTITY",
        "WANDB_NAME",
        "WANDB_RUN_GROUP",
        "WANDB_JOB_TYPE",
        "WANDB_TAGS",
        "WANDB_MODE",
        "WANDB_DIR",
    ):
        os.environ.pop(env_name, None)


@dataclass
class WhisperDataCollator:
    processor_feature_extractor: Any
    tokenizer: Any
    torch_module: Any
    target_sample_rate: int
    max_label_length: int
    augmentation_names: Sequence[str]
    augmentation_probability: float
    seed: int

    def __post_init__(self) -> None:
        self.rng = random.Random(self.seed)

    def _finalize_label_ids(self, label_ids: Sequence[int], sample_id: str) -> List[int]:
        finalized = list(label_ids)
        eos_token_id = self.tokenizer.eos_token_id

        if eos_token_id is not None and (not finalized or finalized[-1] != eos_token_id):
            finalized.append(eos_token_id)

        if len(finalized) > self.max_label_length:
            raise ValueError(
                f"Prepared label sequence exceeds --max_label_length for sample_id={sample_id}: "
                f"{len(finalized)} > {self.max_label_length}"
            )

        return finalized

    def _tokenize_labels(self, features: Sequence[Dict[str, Any]]) -> Any:
        label_sequences = []
        for feature in features:
            label_ids = self.tokenizer(
                feature["text"],
                truncation=True,
                max_length=self.max_label_length - 1,
                add_special_tokens=True,
            )["input_ids"]
            label_sequences.append(
                {"input_ids": self._finalize_label_ids(label_ids, feature["sample_id"])}
            )
        labels_batch = self.tokenizer.pad(label_sequences, return_tensors="pt")
        return labels_batch["input_ids"].masked_fill(labels_batch["attention_mask"].ne(1), -100)

    def _choose_uniform_pitch_shift(self, features: Sequence[Dict[str, Any]]) -> Tuple[Optional[int], set[int]]:
        coverage_by_shift: Dict[int, List[int]] = {shift: [] for shift in PITCH_SHIFT_CANDIDATES}
        for index, feature in enumerate(features):
            for shift in compute_valid_pitch_shift_values(feature["tokens"]):
                coverage_by_shift[shift].append(index)

        available_shifts = [shift for shift, indices in coverage_by_shift.items() if indices]
        if not available_shifts:
            return None, set()

        chosen_shift = self.rng.choice(available_shifts)
        return chosen_shift, set(coverage_by_shift[chosen_shift])

    def _maybe_apply_batch_pitch_shift(self, features: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
        is_train_batch = bool(features) and bool(features[0].get("is_train"))
        if not is_train_batch:
            return list(features)
        if "pitch_shift" not in set(self.augmentation_names):
            return list(features)
        if self.rng.random() >= self.augmentation_probability:
            return list(features)

        chosen_shift, eligible_indices = self._choose_uniform_pitch_shift(features)
        if chosen_shift is None:
            return list(features)

        augmented_features: List[Dict[str, Any]] = []
        for index, feature in enumerate(features):
            if index in eligible_indices:
                updated_feature = dict(feature)
                updated_feature["tokens"] = transpose_chunk_tokens(feature["tokens"], chosen_shift)
                updated_feature["text"] = " ".join(updated_feature["tokens"])
                updated_feature["audio_array"] = apply_audio_pitch_shift(
                    feature["audio_array"], self.target_sample_rate, chosen_shift
                )
                augmented_features.append(updated_feature)
                continue
            augmented_features.append(feature)
        return augmented_features

    def _maybe_apply_batch_tempo_scale(self, features: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
        is_train_batch = bool(features) and bool(features[0].get("is_train"))
        if not is_train_batch:
            return list(features)
        if "tempo_scale" not in set(self.augmentation_names):
            return list(features)
        if self.rng.random() >= self.augmentation_probability:
            return list(features)

        chosen_bpm_delta = self.rng.choice(TEMPO_BPM_DELTA_CANDIDATES)
        augmented_features: List[Dict[str, Any]] = []
        for feature in features:
            updated_feature = dict(feature)
            updated_tokens, original_initial_tempo, updated_initial_tempo = rewrite_tempo_tokens(
                feature["tokens"], chosen_bpm_delta
            )
            stretch_rate = float(updated_initial_tempo) / float(original_initial_tempo)
            updated_feature["tokens"] = updated_tokens
            updated_feature["text"] = " ".join(updated_tokens)
            updated_feature["audio_array"] = apply_audio_time_scale(
                feature["audio_array"], self.target_sample_rate, stretch_rate
            )
            if getattr(updated_feature["audio_array"], "size", 0) == 0:
                raise RuntimeError(
                    f"Tempo scaling augmentation returned an empty waveform for sample_id={feature['sample_id']}"
                )
            augmented_features.append(updated_feature)
        return augmented_features

    def _maybe_apply_batch_tempo_scale_old(self, features: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
        is_train_batch = bool(features) and bool(features[0].get("is_train"))
        if not is_train_batch:
            return list(features)
        if "tempo_scale_old" not in set(self.augmentation_names):
            return list(features)
        if self.rng.random() >= self.augmentation_probability:
            return list(features)

        chosen_factor = self.rng.choice(TEMPO_SCALE_FACTORS)
        augmented_features: List[Dict[str, Any]] = []
        for feature in features:
            updated_feature = dict(feature)
            updated_tokens, original_initial_tempo, updated_initial_tempo = rewrite_tempo_tokens_with_factor(
                feature["tokens"], chosen_factor
            )
            stretch_rate = float(updated_initial_tempo) / float(original_initial_tempo)
            updated_feature["tokens"] = updated_tokens
            updated_feature["text"] = " ".join(updated_tokens)
            updated_feature["audio_array"] = apply_audio_time_scale(
                feature["audio_array"], self.target_sample_rate, stretch_rate
            )
            if getattr(updated_feature["audio_array"], "size", 0) == 0:
                raise RuntimeError(
                    f"Tempo scaling augmentation returned an empty waveform for sample_id={feature['sample_id']}"
                )
            augmented_features.append(updated_feature)
        return augmented_features

    def __call__(self, features: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
        processed_features = self._maybe_apply_batch_pitch_shift(features)
        processed_features = self._maybe_apply_batch_tempo_scale(processed_features)
        processed_features = self._maybe_apply_batch_tempo_scale_old(processed_features)
        audio_arrays = [feature["audio_array"] for feature in processed_features]
        batch = self.processor_feature_extractor(
            audio_arrays,
            sampling_rate=self.target_sample_rate,
            return_attention_mask=False,
            return_tensors="pt",
        )
        batch["labels"] = self._tokenize_labels(processed_features)
        return batch


def decode_predictions(predictions: Sequence[Sequence[int]], tokenizer: Any) -> List[str]:
    return tokenizer.batch_decode(predictions, skip_special_tokens=True)


def compute_word_error_rate(references: Sequence[str], predictions: Sequence[str]) -> float:
    total_words = 0
    total_errors = 0
    for reference, prediction in zip(references, predictions):
        ref_words = reference.split()
        pred_words = prediction.split()
        total_words += len(ref_words)
        total_errors += edit_distance(ref_words, pred_words)
    if total_words == 0:
        return 0.0
    return total_errors / total_words


def compute_token_accuracy(references: Sequence[str], predictions: Sequence[str]) -> float:
    total_tokens = 0
    total_correct = 0
    for reference, prediction in zip(references, predictions):
        ref_tokens = reference.split()
        pred_tokens = prediction.split()
        total_tokens += len(ref_tokens)
        total_correct += sum(1 for ref, pred in zip(ref_tokens, pred_tokens) if ref == pred)
    if total_tokens == 0:
        return 0.0
    return total_correct / total_tokens


def edit_distance(reference: Sequence[str], prediction: Sequence[str]) -> int:
    if not reference:
        return len(prediction)
    if not prediction:
        return len(reference)

    rows = len(reference) + 1
    cols = len(prediction) + 1
    matrix = [[0] * cols for _ in range(rows)]

    for row in range(rows):
        matrix[row][0] = row
    for col in range(cols):
        matrix[0][col] = col

    for row in range(1, rows):
        for col in range(1, cols):
            substitution_cost = 0 if reference[row - 1] == prediction[col - 1] else 1
            matrix[row][col] = min(
                matrix[row - 1][col] + 1,
                matrix[row][col - 1] + 1,
                matrix[row - 1][col - 1] + substitution_cost,
            )
    return matrix[-1][-1]


def save_run_metadata(
    output_dir: Path,
    args: argparse.Namespace,
    train_rows: Sequence[Dict[str, str]],
    eval_rows: Sequence[Dict[str, str]],
    report_to: Sequence[str],
    wandb_dir: Optional[Path],
    resolved_train_splits: Sequence[str],
    resolved_eval_split: str,
    ignored_training_tokens: Sequence[str],
    extra_metadata: Optional[Dict[str, Any]] = None,
) -> None:
    metadata = {
        "manifest_csv": args.manifest_csv,
        "fold_cross_validation": args.fold_cross_validation,
        "train_split": args.train_split,
        "resolved_train_splits": list(resolved_train_splits),
        "train_on_validation": args.train_on_validation,
        "eval_split": resolved_eval_split,
        "test_split": resolved_eval_split,
        "requested_test_split": args.test_split,
        "dev": args.dev,
        "dev_max_files": args.dev_max_files,
        "model_name_or_path": args.model_name_or_path,
        "init_model_from_scratch": args.init_model_from_scratch,
        "model_initialization": "random_config" if args.init_model_from_scratch else "pretrained_checkpoint",
        "token_list_path": args.token_list_path,
        "ignore_token_list_path": args.ignore_token_list_path,
        "num_ignored_training_tokens": len(ignored_training_tokens),
        "max_audio_seconds": args.max_audio_seconds,
        "train_sampling_mode": args.train_sampling_mode,
        "train_hop_seconds": args.train_hop_seconds,
        "eval_hop_seconds": args.eval_hop_seconds,
        "target_sample_rate": args.target_sample_rate,
        "shift_audio": args.shift_audio,
        "audio_augmentations": list(args.audio_augmentations or []),
        "augmentation_probability": args.augmentation_probability,
        "check_alignment": args.check_alignment,
        "check_alignment_count": args.check_alignment_count,
        "use_wandb": args.use_wandb,
        "wandb_project": args.wandb_project,
        "wandb_entity": args.wandb_entity,
        "wandb_run_name": args.wandb_run_name,
        "wandb_group": args.wandb_group,
        "wandb_job_type": args.wandb_job_type,
        "wandb_tags": args.wandb_tags,
        "wandb_mode": args.wandb_mode,
        "wandb_dir": None if wandb_dir is None else str(wandb_dir),
        "best_model_policy": {
            "load_best_model_at_end": True,
            "metric_for_best_model": "eval_loss",
            "greater_is_better": False,
        },
        "resolved_report_to": list(report_to),
        "train_dataset_names": sorted({row["dataset_name"] for row in train_rows}),
        "eval_dataset_names": sorted({row["dataset_name"] for row in eval_rows}),
        "test_dataset_names": sorted({row["dataset_name"] for row in eval_rows}),
        "num_train_rows": len(train_rows),
        "num_train_dataset_items": getattr(args, "num_train_dataset_items", None),
        "num_eval_rows": len(eval_rows),
        "num_eval_dataset_items": getattr(args, "num_eval_dataset_items", None),
        "num_test_rows": len(eval_rows),
        "arguments": vars(args),
    }
    if extra_metadata:
        metadata.update(extra_metadata)
    with (output_dir / "run_config.json").open("w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2, sort_keys=True)


def clone_args_namespace(args: argparse.Namespace) -> argparse.Namespace:
    return argparse.Namespace(**vars(args))


def export_best_validation_checkpoint(trainer: Any, destination_dir: Path, overwrite: bool) -> None:
    best_checkpoint = getattr(getattr(trainer, "state", None), "best_model_checkpoint", None)
    if not best_checkpoint:
        raise RuntimeError("Fold cross validation expected a best validation checkpoint, but none was recorded.")

    best_checkpoint_path = Path(best_checkpoint).expanduser().resolve()
    if not best_checkpoint_path.exists() or not best_checkpoint_path.is_dir():
        raise FileNotFoundError(f"Best validation checkpoint directory does not exist: '{best_checkpoint_path}'")

    if destination_dir.exists():
        if not overwrite:
            raise FileExistsError(
                f"Best-validation export directory '{destination_dir}' already exists. "
                "Use --overwrite_output_dir to replace it."
            )
        shutil.rmtree(destination_dir)

    shutil.copytree(best_checkpoint_path, destination_dir)


def execute_training_run(
    args: argparse.Namespace,
    manifest_path: Path,
    output_dir: Path,
    manifest_fieldnames: Sequence[str],
    train_rows: Sequence[Dict[str, str]],
    eval_rows: Sequence[Dict[str, str]],
    resolved_train_splits: Sequence[Any],
    resolved_eval_split: Any,
    fold_metadata: Optional[Dict[str, Any]] = None,
    export_bestvalloss: bool = False,
) -> None:
    train_rows = maybe_limit_rows_for_dev(train_rows, str(resolved_train_splits), args.dev, args.dev_max_files)
    eval_rows = maybe_limit_rows_for_dev(eval_rows, str(resolved_eval_split), args.dev, args.dev_max_files)

    print("Getting tokenizer...")

    imports = lazy_import_training_modules()
    report_to = resolve_report_to_targets(args)
    ensure_wandb_available(args, report_to)
    clear_wandb_environment()
    wandb_dir = configure_wandb_environment(args, report_to, output_dir)
    tokenizer_root = (
        Path(args.tokenizer_dir).expanduser().resolve() if args.tokenizer_dir else output_dir / "tokenizer"
    )
    tokenizer = build_or_load_tokenizer(
        tokenizer_root=tokenizer_root,
        rebuild=args.rebuild_tokenizer,
        token_list_path=Path(args.token_list_path).expanduser().resolve(),
        imports=imports,
    )
    valid_token_set = extract_valid_token_set(tokenizer)
    ignored_training_tokens = load_ignored_training_tokens(
        Path(args.ignore_token_list_path).expanduser().resolve() if args.ignore_token_list_path else None,
        known_token_set=load_vocab_from_json(Path(args.token_list_path).expanduser().resolve()),
    )
    build_audio_augmentation_pipeline(args.audio_augmentations)

    print("Getting datasets...")
    train_dataset = DadaGPChunkDataset(
        rows=train_rows,
        min_duration_seconds=args.max_audio_seconds,
        target_sample_rate=args.target_sample_rate,
        max_label_length=args.max_label_length,
        seed=args.seed,
        split_name=str(resolved_train_splits),
        is_train=True,
        train_sampling_mode=args.train_sampling_mode,
        train_hop_seconds=args.train_hop_seconds,
        eval_hop_seconds=args.eval_hop_seconds,
        shift_audio=args.shift_audio,
        verbose=args.verbose,
        valid_token_set=valid_token_set,
        ignored_training_tokens=ignored_training_tokens,
    )
    eval_dataset = DadaGPChunkDataset(
        rows=eval_rows,
        min_duration_seconds=args.max_audio_seconds,
        target_sample_rate=args.target_sample_rate,
        max_label_length=args.max_label_length,
        seed=args.seed,
        split_name=str(resolved_eval_split),
        is_train=False,
        train_sampling_mode=DEFAULT_TRAIN_SAMPLING_MODE,
        train_hop_seconds=args.train_hop_seconds,
        eval_hop_seconds=args.eval_hop_seconds,
        shift_audio=args.shift_audio,
        verbose=args.verbose,
        valid_token_set=valid_token_set,
        ignored_training_tokens=ignored_training_tokens,
    )
    args.num_train_dataset_items = len(train_dataset)
    args.num_eval_dataset_items = len(eval_dataset)
    print(f"Train dataset items: {len(train_dataset)}")
    print(f"Eval dataset items: {len(eval_dataset)}")

    if args.analyze:
        kept_rows = list(train_dataset.rows) + list(eval_dataset.rows)
        kept_songs = list(train_dataset.songs) + list(eval_dataset.songs)
        (
            clean_path,
            clean_no_tempo_path,
            total_kept,
            total_with_tempo_changes,
            total_without_tempo_changes,
        ) = export_analysis_manifests(
            manifest_path=manifest_path,
            kept_rows=kept_rows,
            kept_songs=kept_songs,
            fieldnames=manifest_fieldnames,
        )
        print("Analysis complete.")
        print(f"Total kept files: {total_kept}")
        print(f"Files with tempo changes: {total_with_tempo_changes}")
        print(f"Files without tempo changes: {total_without_tempo_changes}")
        print(f"Clean manifest: {clean_path}")
        print(f"Clean manifest without tempo changes: {clean_no_tempo_path}")
        return

    if args.check_alignment:
        export_alignment_examples(
            dataset=train_dataset,
            output_dir=output_dir,
            sample_rate=args.target_sample_rate,
            max_examples=args.check_alignment_count,
        )
        return

    print("Getting feature extractor...")
    feature_extractor = imports["WhisperFeatureExtractor"](
        feature_size=80,
        sampling_rate=args.target_sample_rate,
        hop_length=160,
        chunk_length=int(max(args.max_audio_seconds, 30)),
        n_fft=400,
        padding_value=0.0,
        return_attention_mask=False,
    )
    feature_extractor.save_pretrained(str(output_dir / "feature_extractor"))

    print("Getting model...")
    if args.init_model_from_scratch:
        model_config = imports["WhisperConfig"].from_pretrained(args.model_name_or_path)
        model = imports["WhisperForConditionalGeneration"](model_config)
    else:
        model = imports["WhisperForConditionalGeneration"].from_pretrained(args.model_name_or_path)
    model.resize_token_embeddings(len(tokenizer))
    configure_custom_tokenizer_generation(model, tokenizer, args.generation_max_length)
    validate_eval_generation_safety(model, len(tokenizer))

    if args.gradient_checkpointing:
        model.gradient_checkpointing_enable()

    print("Getting trainer...")
    training_args = build_seq2seq_training_arguments(
        seq2seq_training_arguments_cls=imports["Seq2SeqTrainingArguments"],
        args=args,
        output_dir=output_dir,
        report_to=report_to,
    )

    print("Getting data collator...")
    data_collator = WhisperDataCollator(
        processor_feature_extractor=feature_extractor,
        tokenizer=tokenizer,
        torch_module=imports["torch"],
        target_sample_rate=args.target_sample_rate,
        max_label_length=args.max_label_length,
        augmentation_names=list(args.audio_augmentations or []),
        augmentation_probability=args.augmentation_probability,
        seed=args.seed,
    )

    def compute_metrics(eval_pred: Any) -> Dict[str, float]:
        predictions = eval_pred.predictions
        label_ids = eval_pred.label_ids

        if isinstance(predictions, tuple):
            predictions = predictions[0]

        label_ids = imports["np"].where(label_ids != -100, label_ids, tokenizer.pad_token_id)
        decoded_predictions = decode_predictions(predictions, tokenizer)
        decoded_labels = decode_predictions(label_ids, tokenizer)

        return {
            "token_accuracy": compute_token_accuracy(decoded_labels, decoded_predictions),
            "wer": compute_word_error_rate(decoded_labels, decoded_predictions),
        }

    print("Gettig trainer...")
    trainer = build_seq2seq_trainer(
        seq2seq_trainer_cls=imports["Seq2SeqTrainer"],
        model=model,
        training_args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=data_collator,
        tokenizer=tokenizer,
        compute_metrics=compute_metrics,
    )
    if hasattr(trainer, "add_callback"):
        trainer.add_callback(build_loss_progress_callback(imports["TrainerCallback"]))

    print("Starting training!")
    save_run_metadata(
        output_dir=output_dir,
        args=args,
        train_rows=train_rows,
        eval_rows=eval_rows,
        report_to=report_to,
        wandb_dir=wandb_dir,
        resolved_train_splits=resolved_train_splits,
        resolved_eval_split=resolved_eval_split,
        ignored_training_tokens=ignored_training_tokens,
        extra_metadata=fold_metadata,
    )
    trainer.train(resume_from_checkpoint=args.resume_from_checkpoint)
    trainer.save_model(str(output_dir))
    tokenizer.save_pretrained(str(output_dir / "tokenizer"))
    feature_extractor.save_pretrained(str(output_dir / "feature_extractor"))

    if export_bestvalloss:
        export_best_validation_checkpoint(
            trainer=trainer,
            destination_dir=output_dir / "bestvalloss",
            overwrite=args.overwrite_output_dir,
        )


def run_standard_training(
    args: argparse.Namespace,
    manifest_path: Path,
    output_dir: Path,
    rows: Sequence[Dict[str, str]],
    manifest_fieldnames: Sequence[str],
) -> None:
    train_rows, eval_rows, resolved_train_splits, resolved_eval_split = resolve_split_assignment(
        rows,
        args.train_split,
        args.test_split,
        args.train_on_validation,
    )
    execute_training_run(
        args=args,
        manifest_path=manifest_path,
        output_dir=output_dir,
        manifest_fieldnames=manifest_fieldnames,
        train_rows=train_rows,
        eval_rows=eval_rows,
        resolved_train_splits=resolved_train_splits,
        resolved_eval_split=resolved_eval_split,
        fold_metadata={"fold_cross_validation": False},
        export_bestvalloss=False,
    )


def run_fold_cross_validation(
    args: argparse.Namespace,
    manifest_path: Path,
    output_dir: Path,
    rows: Sequence[Dict[str, str]],
    manifest_fieldnames: Sequence[str],
) -> None:
    if args.resume_from_checkpoint is not None:
        raise ValueError("--resume_from_checkpoint is not supported together with --fold_cross_validation.")
    if args.analyze:
        raise ValueError("--analyze is not supported together with --fold_cross_validation.")
    if args.check_alignment:
        raise ValueError("--check_alignment is not supported together with --fold_cross_validation.")

    fold_labels = resolve_fold_labels(rows)
    ensure_directory(output_dir, overwrite=args.overwrite_output_dir)

    for left_out_fold in fold_labels:
        run_args = clone_args_namespace(args)
        fold_output_dir = output_dir / f"fold_{left_out_fold}"
        ensure_directory(fold_output_dir, overwrite=run_args.overwrite_output_dir)

        if run_args.wandb_run_name:
            run_args.wandb_run_name = f"{run_args.wandb_run_name}_fold_{left_out_fold}"

        print(
            f"Starting fold-CV run for fold {left_out_fold} "
            f"(eval fold {fold_labels[(fold_labels.index(left_out_fold) - 1) % len(fold_labels)]})..."
        )
        train_rows, eval_rows, train_folds, eval_fold = resolve_fold_cross_validation_assignment(
            rows=rows,
            fold_labels=fold_labels,
            left_out_fold=left_out_fold,
        )
        execute_training_run(
            args=run_args,
            manifest_path=manifest_path,
            output_dir=fold_output_dir,
            manifest_fieldnames=manifest_fieldnames,
            train_rows=train_rows,
            eval_rows=eval_rows,
            resolved_train_splits=train_folds,
            resolved_eval_split=eval_fold,
            fold_metadata={
                "fold_cross_validation": True,
                "fold_labels": list(fold_labels),
                "num_folds": len(fold_labels),
                "current_fold": left_out_fold,
                "left_out_fold": left_out_fold,
                "eval_fold": eval_fold,
                "train_folds": list(train_folds),
            },
            export_bestvalloss=True,
        )


def main() -> None:

    print('Getting args...')

    args = parse_args()
    args.augmentation_probability = validate_augmentation_probability(args.augmentation_probability)
    if args.train_hop_seconds is None:
        args.train_hop_seconds = args.max_audio_seconds
    args.train_hop_seconds = validate_train_hop_seconds(args.train_hop_seconds)
    args.eval_hop_seconds = validate_eval_hop_seconds(args.eval_hop_seconds)
    args.audio_augmentations = validate_audio_augmentation_selection(args.audio_augmentations)
    set_global_seed(args.seed)

    manifest_path = Path(args.manifest_csv).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()

    rows = read_manifest_csv(manifest_path)
    manifest_fieldnames = list(rows[0].keys())
    if args.fold_cross_validation:
        run_fold_cross_validation(
            args=args,
            manifest_path=manifest_path,
            output_dir=output_dir,
            rows=rows,
            manifest_fieldnames=manifest_fieldnames,
        )
    else:
        ensure_directory(output_dir, overwrite=args.overwrite_output_dir)
        run_standard_training(
            args=args,
            manifest_path=manifest_path,
            output_dir=output_dir,
            rows=rows,
            manifest_fieldnames=manifest_fieldnames,
        )


if __name__ == "__main__":
    main()
