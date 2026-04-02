import argparse
import csv
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from infer import lazy_import_inference_modules, resolve_device
from train import (
    compute_audio_shift_seconds,
    compute_token_accuracy,
    compute_word_error_rate,
    DadaGPChunkDataset,
    configure_custom_tokenizer_generation,
    decode_predictions,
    extract_initial_tempo,
    extract_tempo_change_value,
    extract_valid_token_set,
    is_note_token,
    is_tempo_change_token,
    load_audio_chunk,
    maybe_limit_rows_for_dev,
    parse_note_token,
    progress_iterable,
    read_manifest_csv,
    sample_chunk,
    ticks_per_second,
)


DEFAULT_TEST_SPLIT = "test"
DEFAULT_TARGET_SAMPLE_RATE = 16000
DEFAULT_GENERATION_MAX_LENGTH = 448
DEFAULT_MAX_AUDIO_SECONDS = 15.0
DEFAULT_MAX_LABEL_LENGTH = 448
DEFAULT_SEED = 1234
DEFAULT_PER_DEVICE_EVAL_BATCH_SIZE = 32
DEFAULT_DATALOADER_NUM_WORKERS = 4
DEFAULT_NOTE_TIME_TOLERANCE_MS = 50.0
DEFAULT_NOTE_TICK_TOLERANCE = 96
DEFAULT_MANIFEST_PASSES = 1
STANDARD_GUITAR_STRING_PITCHS = {
    1: 64,
    2: 59,
    3: 55,
    4: 50,
    5: 45,
    6: 40,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate one or more Audio2Tab checkpoints on one or more test manifests."
    )
    parser.add_argument(
        "--manifest_csvs",
        nargs="+",
        required=True,
        help="One or more manifest CSV files using the same format as train.py.",
    )
    parser.add_argument(
        "--checkpoint_paths",
        nargs="+",
        required=True,
        help="One or more checkpoint/model directories to evaluate.",
    )
    parser.add_argument(
        "--manifest_names",
        nargs="*",
        default=None,
        help="Optional manifest identifiers aligned positionally with --manifest_csvs.",
    )
    parser.add_argument(
        "--checkpoint_names",
        nargs="*",
        default=None,
        help="Optional checkpoint identifiers aligned positionally with --checkpoint_paths.",
    )
    parser.add_argument(
        "--manifest_passes",
        nargs="*",
        default=None,
        help="Optional per-manifest evaluation pass counts aligned positionally with --manifest_csvs.",
    )
    parser.add_argument(
        "--output_csv",
        type=str,
        required=True,
        help="Aggregate results CSV to write. One row per checkpoint x manifest pair.",
    )
    parser.add_argument(
        "--test_split",
        type=str,
        default=DEFAULT_TEST_SPLIT,
        help="Manifest split label to use for evaluation rows.",
    )
    parser.add_argument(
        "--tokenizer_dirs",
        nargs="*",
        default=None,
        help="Optional tokenizer directory overrides, aligned positionally with --checkpoint_paths.",
    )
    parser.add_argument(
        "--feature_extractor_dirs",
        nargs="*",
        default=None,
        help="Optional feature extractor directory overrides, aligned positionally with --checkpoint_paths.",
    )
    parser.add_argument(
        "--target_sample_rate",
        type=int,
        default=DEFAULT_TARGET_SAMPLE_RATE,
        help="Target sample rate used for evaluation audio.",
    )
    parser.add_argument(
        "--generation_max_length",
        type=int,
        default=DEFAULT_GENERATION_MAX_LENGTH,
        help="Maximum generation length for model.generate().",
    )
    parser.add_argument(
        "--max_audio_seconds",
        type=float,
        default=DEFAULT_MAX_AUDIO_SECONDS,
        help="Minimum chunk duration to use when constructing evaluation chunks, matching train.py behavior.",
    )
    parser.add_argument(
        "--max_label_length",
        type=int,
        default=DEFAULT_MAX_LABEL_LENGTH,
        help="Maximum label length used when building the evaluation dataset.",
    )
    parser.add_argument(
        "--per_device_eval_batch_size",
        type=int,
        default=DEFAULT_PER_DEVICE_EVAL_BATCH_SIZE,
        help="Batch size to use for evaluation generation.",
    )
    parser.add_argument(
        "--dataloader_num_workers",
        type=int,
        default=DEFAULT_DATALOADER_NUM_WORKERS,
        help="Number of DataLoader workers to use for batched evaluation.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Device for inference: auto, cpu, cuda, cuda:0, etc.",
    )
    parser.add_argument(
        "--note_time_tolerance_ms",
        type=float,
        default=DEFAULT_NOTE_TIME_TOLERANCE_MS,
        help="Maximum onset difference in milliseconds for time-based note matching.",
    )
    parser.add_argument(
        "--note_tick_tolerance",
        type=int,
        default=DEFAULT_NOTE_TICK_TOLERANCE,
        help="Maximum onset difference in cumulative wait ticks for tick-based note matching.",
    )
    parser.add_argument(
        "--dev",
        action="store_true",
        help="Limit each evaluated test split to a small subset for faster iteration.",
    )
    parser.add_argument(
        "--dev_max_files",
        type=int,
        default=200,
        help="Maximum number of files to keep from each manifest when --dev is enabled.",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Print warnings for files skipped during dataset preparation.",
    )
    return parser.parse_args()


def validate_optional_overrides(
    values: Optional[Sequence[str]],
    checkpoints: Sequence[Path],
    argument_name: str,
) -> List[Optional[Path]]:
    if not values:
        return [None] * len(checkpoints)
    if len(values) != len(checkpoints):
        raise ValueError(
            f"{argument_name} must provide exactly one value per checkpoint path when specified: "
            f"got {len(values)} values for {len(checkpoints)} checkpoints."
        )
    return [Path(value).expanduser().resolve() for value in values]


def validate_optional_names(
    values: Optional[Sequence[str]],
    items: Sequence[Path],
    argument_name: str,
) -> List[Optional[str]]:
    if not values:
        return [None] * len(items)
    if len(values) != len(items):
        raise ValueError(
            f"{argument_name} must provide exactly one value per target when specified: "
            f"got {len(values)} values for {len(items)} targets."
        )
    return [str(value) if value is not None else None for value in values]


def validate_manifest_passes(values: Optional[Sequence[str]], manifests: Sequence[Path]) -> List[int]:
    if not values:
        return [DEFAULT_MANIFEST_PASSES] * len(manifests)
    if len(values) != len(manifests):
        raise ValueError(
            f"--manifest_passes must provide exactly one value per manifest when specified: "
            f"got {len(values)} values for {len(manifests)} manifests."
        )
    resolved: List[int] = []
    for value in values:
        try:
            parsed = int(value)
        except ValueError as exc:
            raise ValueError(f"--manifest_passes values must be integers, got '{value}'.") from exc
        if parsed <= 0:
            raise ValueError(f"--manifest_passes values must be positive integers, got {parsed}.")
        resolved.append(parsed)
    return resolved


def resolve_checkpoint_resources(
    checkpoint_paths: Sequence[Path],
    checkpoint_names: Sequence[Optional[str]],
    tokenizer_dirs: Sequence[Optional[Path]],
    feature_extractor_dirs: Sequence[Optional[Path]],
) -> List[Dict[str, Any]]:
    resolved: List[Dict[str, Any]] = []
    for checkpoint_path, tokenizer_dir, feature_extractor_dir in zip(
        checkpoint_paths, tokenizer_dirs, feature_extractor_dirs
    ):
        checkpoint_index = len(resolved)
        resolved.append(
            {
                "checkpoint_path": checkpoint_path,
                "checkpoint_id": checkpoint_names[checkpoint_index] or "",
                "tokenizer_dir": tokenizer_dir or (checkpoint_path / "tokenizer"),
                "feature_extractor_dir": feature_extractor_dir or (checkpoint_path / "feature_extractor"),
            }
        )
    return resolved


def resolve_manifest_resources(
    manifest_paths: Sequence[Path],
    manifest_names: Sequence[Optional[str]],
    manifest_passes: Sequence[int],
) -> List[Dict[str, Any]]:
    resolved: List[Dict[str, Any]] = []
    for manifest_path, manifest_name, manifest_pass_count in zip(manifest_paths, manifest_names, manifest_passes):
        resolved.append(
            {
                "manifest_path": manifest_path,
                "manifest_id": manifest_name or "",
                "manifest_passes": manifest_pass_count,
            }
        )
    return resolved


def build_eval_dataset(
    manifest_path: Path,
    test_split: str,
    target_sample_rate: int,
    max_audio_seconds: float,
    max_label_length: int,
    seed: int,
    verbose: bool,
    tokenizer: Any,
    dev: bool,
    dev_max_files: int,
) -> DadaGPChunkDataset:
    rows = read_manifest_csv(manifest_path)
    test_rows = [row for row in rows if row.get("split") == test_split]
    if not test_rows:
        raise ValueError(f"No rows found for test split '{test_split}' in manifest '{manifest_path}'.")
    test_rows = maybe_limit_rows_for_dev(test_rows, test_split, dev, dev_max_files)
    valid_token_set = extract_valid_token_set(tokenizer)
    return DadaGPChunkDataset(
        rows=test_rows,
        min_duration_seconds=max_audio_seconds,
        target_sample_rate=target_sample_rate,
        max_label_length=max_label_length,
        seed=seed,
        split_name=test_split,
        is_train=False,
        shift_audio=False,
        verbose=verbose,
        valid_token_set=valid_token_set,
    )


@dataclass(frozen=True)
class NoteEvent:
    onset_seconds: float
    onset_ticks: int
    string_value: int
    fret_value: int
    pitch_value: int


@dataclass(frozen=True)
class FxEvent:
    onset_seconds: float
    onset_ticks: int
    exact_token: str
    type_token: str


def compute_note_pitch(string_value: int, fret_value: int) -> int:
    if string_value not in STANDARD_GUITAR_STRING_PITCHS:
        raise ValueError(f"Unsupported string number for pitch calculation: {string_value}")
    return STANDARD_GUITAR_STRING_PITCHS[string_value] + fret_value


def extract_note_events_from_text(text: str, allow_malformed: bool) -> List[NoteEvent]:
    tokens = [token for token in str(text).split() if token]
    if not tokens:
        return []

    try:
        current_tempo = extract_initial_tempo(tokens)
        current_time = 0.0
        current_ticks = 0
        note_events: List[NoteEvent] = []

        for token in tokens:
            if is_note_token(token):
                string_value, fret_value = parse_note_token(token)
                note_events.append(
                    NoteEvent(
                        onset_seconds=current_time,
                        onset_ticks=current_ticks,
                        string_value=string_value,
                        fret_value=fret_value,
                        pitch_value=compute_note_pitch(string_value, fret_value),
                    )
                )
                continue

            if is_tempo_change_token(token):
                current_tempo = extract_tempo_change_value(token)
                continue

            if token.startswith("wait:"):
                wait_ticks = int(token.split(":", 1)[1])
                current_ticks += wait_ticks
                current_time += wait_ticks / ticks_per_second(current_tempo)
                continue

        return note_events
    except Exception:
        if allow_malformed:
            return []
        raise


def build_note_identity(event: NoteEvent, identity_mode: str) -> Any:
    if identity_mode == "pitch":
        return event.pitch_value
    if identity_mode == "string_fret":
        return (event.string_value, event.fret_value)
    raise ValueError(f"Unsupported note identity mode: {identity_mode}")


def build_note_onset_value(event: NoteEvent, onset_mode: str) -> float:
    if onset_mode == "time":
        return event.onset_seconds
    if onset_mode == "tick":
        return float(event.onset_ticks)
    raise ValueError(f"Unsupported note onset mode: {onset_mode}")


def is_fx_token(token: str) -> bool:
    return token.startswith("nfx:") or token.startswith("bfx:")


def build_fx_type_token(token: str) -> str:
    parts = token.split(":")
    if len(parts) >= 2:
        return ":".join(parts[:2])
    return token


def extract_fx_events_from_text(text: str, allow_malformed: bool) -> List[FxEvent]:
    tokens = [token for token in str(text).split() if token]
    if not tokens:
        return []

    try:
        current_tempo = extract_initial_tempo(tokens)
        current_time = 0.0
        current_ticks = 0
        fx_events: List[FxEvent] = []

        for token in tokens:
            if is_fx_token(token):
                fx_events.append(
                    FxEvent(
                        onset_seconds=current_time,
                        onset_ticks=current_ticks,
                        exact_token=token,
                        type_token=build_fx_type_token(token),
                    )
                )
                if is_tempo_change_token(token):
                    current_tempo = extract_tempo_change_value(token)
                continue

            if is_tempo_change_token(token):
                current_tempo = extract_tempo_change_value(token)
                continue

            if token.startswith("wait:"):
                wait_ticks = int(token.split(":", 1)[1])
                current_ticks += wait_ticks
                current_time += wait_ticks / ticks_per_second(current_tempo)
                continue

        return fx_events
    except Exception:
        if allow_malformed:
            return []
        raise


def build_fx_identity(event: FxEvent, identity_mode: str) -> str:
    if identity_mode == "exact":
        return event.exact_token
    if identity_mode == "type":
        return event.type_token
    raise ValueError(f"Unsupported FX identity mode: {identity_mode}")


def build_fx_onset_value(event: FxEvent, onset_mode: str) -> float:
    if onset_mode == "time":
        return event.onset_seconds
    if onset_mode == "tick":
        return float(event.onset_ticks)
    raise ValueError(f"Unsupported FX onset mode: {onset_mode}")


def greedy_match_note_events(
    reference_events: Sequence[NoteEvent],
    prediction_events: Sequence[NoteEvent],
    onset_mode: str,
    identity_mode: str,
    tolerance: float,
) -> Tuple[int, int, int]:
    candidate_pairs: List[Tuple[float, int, int]] = []
    for reference_index, reference_event in enumerate(reference_events):
        reference_identity = build_note_identity(reference_event, identity_mode)
        reference_onset = build_note_onset_value(reference_event, onset_mode)
        for prediction_index, prediction_event in enumerate(prediction_events):
            if build_note_identity(prediction_event, identity_mode) != reference_identity:
                continue
            prediction_onset = build_note_onset_value(prediction_event, onset_mode)
            onset_diff = abs(reference_onset - prediction_onset)
            if onset_diff <= tolerance:
                candidate_pairs.append((onset_diff, reference_index, prediction_index))

    candidate_pairs.sort(key=lambda item: (item[0], item[1], item[2]))
    matched_reference_indices = set()
    matched_prediction_indices = set()

    for _, reference_index, prediction_index in candidate_pairs:
        if reference_index in matched_reference_indices or prediction_index in matched_prediction_indices:
            continue
        matched_reference_indices.add(reference_index)
        matched_prediction_indices.add(prediction_index)

    true_positives = len(matched_reference_indices)
    false_positives = len(prediction_events) - true_positives
    false_negatives = len(reference_events) - true_positives
    return true_positives, false_positives, false_negatives


def compute_precision_recall_f1(true_positives: int, false_positives: int, false_negatives: int) -> Tuple[float, float, float]:
    precision_denominator = true_positives + false_positives
    recall_denominator = true_positives + false_negatives
    precision = 0.0 if precision_denominator == 0 else true_positives / precision_denominator
    recall = 0.0 if recall_denominator == 0 else true_positives / recall_denominator
    f1_denominator = precision + recall
    f1 = 0.0 if f1_denominator == 0.0 else (2.0 * precision * recall) / f1_denominator
    return precision, recall, f1


def compute_note_detection_metrics(
    references: Sequence[str],
    predictions: Sequence[str],
    note_time_tolerance_ms: float,
    note_tick_tolerance: int,
) -> Dict[str, float]:
    counts_by_metric: Dict[str, Dict[str, int]] = {
        "time_pitch": {"tp": 0, "fp": 0, "fn": 0},
        "time_string_fret": {"tp": 0, "fp": 0, "fn": 0},
        "tick_pitch": {"tp": 0, "fp": 0, "fn": 0},
        "tick_string_fret": {"tp": 0, "fp": 0, "fn": 0},
    }
    time_tolerance_seconds = float(note_time_tolerance_ms) / 1000.0

    for reference_text, prediction_text in zip(references, predictions):
        reference_events = extract_note_events_from_text(reference_text, allow_malformed=False)
        prediction_events = extract_note_events_from_text(prediction_text, allow_malformed=True)

        metric_configs = (
            ("time_pitch", "time", "pitch", time_tolerance_seconds),
            ("time_string_fret", "time", "string_fret", time_tolerance_seconds),
            ("tick_pitch", "tick", "pitch", float(note_tick_tolerance)),
            ("tick_string_fret", "tick", "string_fret", float(note_tick_tolerance)),
        )
        for metric_prefix, onset_mode, identity_mode, tolerance in metric_configs:
            tp, fp, fn = greedy_match_note_events(
                reference_events=reference_events,
                prediction_events=prediction_events,
                onset_mode=onset_mode,
                identity_mode=identity_mode,
                tolerance=tolerance,
            )
            counts_by_metric[metric_prefix]["tp"] += tp
            counts_by_metric[metric_prefix]["fp"] += fp
            counts_by_metric[metric_prefix]["fn"] += fn

    metrics: Dict[str, float] = {}
    for metric_prefix, counts in counts_by_metric.items():
        precision, recall, f1 = compute_precision_recall_f1(
            true_positives=counts["tp"],
            false_positives=counts["fp"],
            false_negatives=counts["fn"],
        )
        metrics[f"{metric_prefix}_precision"] = precision
        metrics[f"{metric_prefix}_recall"] = recall
        metrics[f"{metric_prefix}_f1"] = f1
    return metrics


def greedy_match_fx_events(
    reference_events: Sequence[FxEvent],
    prediction_events: Sequence[FxEvent],
    onset_mode: str,
    identity_mode: str,
    tolerance: float,
) -> Tuple[int, int, int]:
    candidate_pairs: List[Tuple[float, int, int]] = []
    for reference_index, reference_event in enumerate(reference_events):
        reference_identity = build_fx_identity(reference_event, identity_mode)
        reference_onset = build_fx_onset_value(reference_event, onset_mode)
        for prediction_index, prediction_event in enumerate(prediction_events):
            if build_fx_identity(prediction_event, identity_mode) != reference_identity:
                continue
            prediction_onset = build_fx_onset_value(prediction_event, onset_mode)
            onset_diff = abs(reference_onset - prediction_onset)
            if onset_diff <= tolerance:
                candidate_pairs.append((onset_diff, reference_index, prediction_index))

    candidate_pairs.sort(key=lambda item: (item[0], item[1], item[2]))
    matched_reference_indices = set()
    matched_prediction_indices = set()

    for _, reference_index, prediction_index in candidate_pairs:
        if reference_index in matched_reference_indices or prediction_index in matched_prediction_indices:
            continue
        matched_reference_indices.add(reference_index)
        matched_prediction_indices.add(prediction_index)

    true_positives = len(matched_reference_indices)
    false_positives = len(prediction_events) - true_positives
    false_negatives = len(reference_events) - true_positives
    return true_positives, false_positives, false_negatives


def compute_fx_detection_metrics(
    references: Sequence[str],
    predictions: Sequence[str],
    note_time_tolerance_ms: float,
    note_tick_tolerance: int,
) -> Dict[str, float]:
    counts_by_metric: Dict[str, Dict[str, int]] = {
        "time_fx_exact": {"tp": 0, "fp": 0, "fn": 0},
        "time_fx_type": {"tp": 0, "fp": 0, "fn": 0},
        "tick_fx_exact": {"tp": 0, "fp": 0, "fn": 0},
        "tick_fx_type": {"tp": 0, "fp": 0, "fn": 0},
    }
    time_tolerance_seconds = float(note_time_tolerance_ms) / 1000.0

    for reference_text, prediction_text in zip(references, predictions):
        reference_events = extract_fx_events_from_text(reference_text, allow_malformed=False)
        prediction_events = extract_fx_events_from_text(prediction_text, allow_malformed=True)

        metric_configs = (
            ("time_fx_exact", "time", "exact", time_tolerance_seconds),
            ("time_fx_type", "time", "type", time_tolerance_seconds),
            ("tick_fx_exact", "tick", "exact", float(note_tick_tolerance)),
            ("tick_fx_type", "tick", "type", float(note_tick_tolerance)),
        )
        for metric_prefix, onset_mode, identity_mode, tolerance in metric_configs:
            tp, fp, fn = greedy_match_fx_events(
                reference_events=reference_events,
                prediction_events=prediction_events,
                onset_mode=onset_mode,
                identity_mode=identity_mode,
                tolerance=tolerance,
            )
            counts_by_metric[metric_prefix]["tp"] += tp
            counts_by_metric[metric_prefix]["fp"] += fp
            counts_by_metric[metric_prefix]["fn"] += fn

    metrics: Dict[str, float] = {}
    for metric_prefix, counts in counts_by_metric.items():
        precision, recall, f1 = compute_precision_recall_f1(
            true_positives=counts["tp"],
            false_positives=counts["fp"],
            false_negatives=counts["fn"],
        )
        metrics[f"{metric_prefix}_precision"] = precision
        metrics[f"{metric_prefix}_recall"] = recall
        metrics[f"{metric_prefix}_f1"] = f1
    return metrics


def build_eval_metrics(references: Sequence[str], predictions: Sequence[str]) -> Dict[str, float]:
    metrics = {
        "token_accuracy": compute_token_accuracy(references, predictions),
        "wer": compute_word_error_rate(references, predictions),
    }
    return metrics


@dataclass
class EvalDataCollator:
    processor_feature_extractor: Any
    target_sample_rate: int

    def __call__(self, features: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
        audio_arrays = [feature["audio_array"] for feature in features]
        batch = self.processor_feature_extractor(
            audio_arrays,
            sampling_rate=self.target_sample_rate,
            return_attention_mask=False,
            return_tensors="pt",
        )
        batch["texts"] = [feature["text"] for feature in features]
        batch["sample_ids"] = [feature["sample_id"] for feature in features]
        return batch


class MultiPassEvalDataset:
    def __init__(self, base_dataset: DadaGPChunkDataset, num_passes: int) -> None:
        if num_passes <= 0:
            raise ValueError(f"num_passes must be positive, got {num_passes}.")
        self.base_dataset = base_dataset
        self.num_passes = num_passes
        self.base_length = len(base_dataset)
        self.split_name = base_dataset.split_name

    def __len__(self) -> int:
        return self.base_length * self.num_passes

    def _build_item_for_virtual_index(self, base_index: int, virtual_index: int) -> Dict[str, Any]:
        song = self.base_dataset.songs[base_index]
        if self.base_dataset.is_train:
            raise ValueError("MultiPassEvalDataset only supports evaluation datasets.")

        eval_rng = random.Random(virtual_index)
        chunk = sample_chunk(
            song,
            self.base_dataset.min_duration_seconds,
            eval_rng,
            deterministic_index=virtual_index,
        )

        audio_shift_seconds = (
            compute_audio_shift_seconds(song.initial_tempo) if self.base_dataset.shift_audio else 0.0
        )
        audio_start_time = chunk["start_time"] + audio_shift_seconds
        audio_end_time = chunk["end_time"] + audio_shift_seconds
        audio_array = load_audio_chunk(
            record=self.base_dataset.rows[base_index],
            start_time=audio_start_time,
            end_time=audio_end_time,
            target_sample_rate=self.base_dataset.target_sample_rate,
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
            "is_train": False,
        }

    def __getitem__(self, index: int) -> Dict[str, Any]:
        if index < 0 or index >= len(self):
            raise IndexError(index)

        base_index = index % self.base_length
        pass_index = index // self.base_length
        for attempt in range(8):
            candidate_base_index = (base_index + attempt) % self.base_length
            candidate_virtual_index = candidate_base_index + (pass_index * self.base_length)
            try:
                return self._build_item_for_virtual_index(candidate_base_index, candidate_virtual_index)
            except RuntimeError:
                continue

        raise RuntimeError(
            f"Failed to load a valid audio chunk after 8 attempts in split '{self.base_dataset.split_name}'."
        )


def load_eval_model_bundle(
    checkpoint_path: Path,
    tokenizer_dir: Path,
    feature_extractor_dir: Path,
    generation_max_length: int,
    device_arg: str,
) -> Tuple[Any, Any, Any, Any, str]:
    inference_imports = lazy_import_inference_modules()
    tokenizer = inference_imports["PreTrainedTokenizerFast"].from_pretrained(str(tokenizer_dir))
    feature_extractor = inference_imports["WhisperFeatureExtractor"].from_pretrained(str(feature_extractor_dir))
    model = inference_imports["WhisperForConditionalGeneration"].from_pretrained(str(checkpoint_path))
    if model.get_input_embeddings().num_embeddings != len(tokenizer):
        model.resize_token_embeddings(len(tokenizer))
    configure_custom_tokenizer_generation(model, tokenizer, generation_max_length)
    device = resolve_device(device_arg, inference_imports["torch"])
    model = model.to(device)
    model.eval()
    return inference_imports, tokenizer, feature_extractor, model, device


def evaluate_checkpoint_on_dataset(
    checkpoint_path: Path,
    tokenizer_dir: Path,
    feature_extractor_dir: Path,
    dataset: DadaGPChunkDataset,
    target_sample_rate: int,
    generation_max_length: int,
    device_arg: str,
    per_device_eval_batch_size: int,
    dataloader_num_workers: int,
    note_time_tolerance_ms: float,
    note_tick_tolerance: int,
) -> Dict[str, Any]:
    inference_imports, tokenizer, feature_extractor, model, device = load_eval_model_bundle(
        checkpoint_path=checkpoint_path,
        tokenizer_dir=tokenizer_dir,
        feature_extractor_dir=feature_extractor_dir,
        generation_max_length=generation_max_length,
        device_arg=device_arg,
    )
    torch_module = inference_imports["torch"]
    data_loader = torch_module.utils.data.DataLoader(
        dataset,
        batch_size=per_device_eval_batch_size,
        shuffle=False,
        num_workers=dataloader_num_workers,
        collate_fn=EvalDataCollator(
            processor_feature_extractor=feature_extractor,
            target_sample_rate=target_sample_rate,
        ),
    )

    decoded_predictions: List[str] = []
    decoded_references: List[str] = []
    started_at = time.time()

    for batch in progress_iterable(
        data_loader,
        description=f"Evaluating {checkpoint_path.name} on {dataset.split_name}",
        total=len(data_loader),
    ):
        input_features = batch["input_features"].to(device)
        with torch_module.no_grad():
            generated_ids = model.generate(input_features=input_features, max_length=generation_max_length)
        prediction_texts = [text.strip() for text in decode_predictions(generated_ids.cpu().tolist(), tokenizer)]
        decoded_predictions.extend(prediction_texts)
        decoded_references.extend(batch["texts"])

    elapsed_seconds = time.time() - started_at
    metrics = build_eval_metrics(decoded_references, decoded_predictions)
    metrics.update(
        compute_note_detection_metrics(
            references=decoded_references,
            predictions=decoded_predictions,
            note_time_tolerance_ms=note_time_tolerance_ms,
            note_tick_tolerance=note_tick_tolerance,
        )
    )
    metrics.update(
        compute_fx_detection_metrics(
            references=decoded_references,
            predictions=decoded_predictions,
            note_time_tolerance_ms=note_time_tolerance_ms,
            note_tick_tolerance=note_tick_tolerance,
        )
    )
    return {
        "device": device,
        "num_examples": len(dataset),
        "elapsed_seconds": elapsed_seconds,
        "metrics": metrics,
    }


def build_result_row(
    manifest_resources: Dict[str, Any],
    checkpoint_resources: Dict[str, Any],
    test_split: str,
    generation_max_length: int,
    result: Dict[str, Any],
) -> Dict[str, Any]:
    manifest_path = manifest_resources["manifest_path"]
    row = {
        "manifest_csv": str(manifest_path),
        "manifest_name": manifest_path.name,
        "manifest_id": manifest_resources["manifest_id"],
        "manifest_passes": manifest_resources["manifest_passes"],
        "checkpoint_path": str(checkpoint_resources["checkpoint_path"]),
        "checkpoint_name": checkpoint_resources["checkpoint_path"].name,
        "checkpoint_id": checkpoint_resources["checkpoint_id"],
        "tokenizer_dir": str(checkpoint_resources["tokenizer_dir"]),
        "feature_extractor_dir": str(checkpoint_resources["feature_extractor_dir"]),
        "test_split": test_split,
        "num_examples": result["num_examples"],
        "device": result["device"],
        "generation_max_length": generation_max_length,
        "elapsed_seconds": round(float(result["elapsed_seconds"]), 4),
    }
    for metric_name, metric_value in result["metrics"].items():
        row[metric_name] = "" if metric_value is None else metric_value
    return row


def write_results_csv(path: Path, rows: Sequence[Dict[str, Any]]) -> None:
    if not rows:
        raise ValueError("No evaluation rows were produced; refusing to write an empty results CSV.")
    fieldnames = list(rows[0].keys())
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def main() -> None:

    print('Getting args')
    args = parse_args()
    
    print('Initializing modules')
    inference_imports = lazy_import_inference_modules()

    print('Validating paths and resolving checkpoint resources')
    manifest_paths = [Path(path).expanduser().resolve() for path in args.manifest_csvs]
    checkpoint_paths = [Path(path).expanduser().resolve() for path in args.checkpoint_paths]
    manifest_names = validate_optional_names(args.manifest_names, manifest_paths, "--manifest_names")
    manifest_passes = validate_manifest_passes(args.manifest_passes, manifest_paths)
    checkpoint_names = validate_optional_names(args.checkpoint_names, checkpoint_paths, "--checkpoint_names")
    tokenizer_dirs = validate_optional_overrides(args.tokenizer_dirs, checkpoint_paths, "--tokenizer_dirs")
    feature_extractor_dirs = validate_optional_overrides(
        args.feature_extractor_dirs, checkpoint_paths, "--feature_extractor_dirs"
    )
    manifest_resources = resolve_manifest_resources(
        manifest_paths=manifest_paths,
        manifest_names=manifest_names,
        manifest_passes=manifest_passes,
    )
    checkpoint_resources = resolve_checkpoint_resources(
        checkpoint_paths=checkpoint_paths,
        checkpoint_names=checkpoint_names,
        tokenizer_dirs=tokenizer_dirs,
        feature_extractor_dirs=feature_extractor_dirs,
    )

    output_csv = Path(args.output_csv).expanduser().resolve()
    aggregate_rows: List[Dict[str, Any]] = []

    for checkpoint_resource in checkpoint_resources:
        tokenizer = inference_imports["PreTrainedTokenizerFast"].from_pretrained(str(checkpoint_resource["tokenizer_dir"]))
        for manifest_resource in manifest_resources:
            manifest_path = manifest_resource["manifest_path"]
            print(
                f"Evaluating checkpoint '{checkpoint_resource['checkpoint_path']}' "
                f"on manifest '{manifest_path}' split '{args.test_split}'"
            )
            dataset = build_eval_dataset(
                manifest_path=manifest_path,
                test_split=args.test_split,
                target_sample_rate=args.target_sample_rate,
                max_audio_seconds=args.max_audio_seconds,
                max_label_length=args.max_label_length,
                seed=DEFAULT_SEED,
                verbose=args.verbose,
                tokenizer=tokenizer,
                dev=args.dev,
                dev_max_files=args.dev_max_files,
            )
            dataset = MultiPassEvalDataset(dataset, manifest_resource["manifest_passes"])
            result = evaluate_checkpoint_on_dataset(
                checkpoint_path=checkpoint_resource["checkpoint_path"],
                tokenizer_dir=checkpoint_resource["tokenizer_dir"],
                feature_extractor_dir=checkpoint_resource["feature_extractor_dir"],
                dataset=dataset,
                target_sample_rate=args.target_sample_rate,
                generation_max_length=args.generation_max_length,
                device_arg=args.device,
                per_device_eval_batch_size=args.per_device_eval_batch_size,
                dataloader_num_workers=args.dataloader_num_workers,
                note_time_tolerance_ms=args.note_time_tolerance_ms,
                note_tick_tolerance=args.note_tick_tolerance,
            )
            aggregate_rows.append(
                build_result_row(
                    manifest_resources=manifest_resource,
                    checkpoint_resources=checkpoint_resource,
                    test_split=args.test_split,
                    generation_max_length=args.generation_max_length,
                    result=result,
                )
            )

    write_results_csv(output_csv, aggregate_rows)
    print(f"Wrote evaluation results to {output_csv}")


if __name__ == "__main__":
    main()
