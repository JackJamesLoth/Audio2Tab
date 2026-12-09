import argparse
import csv
import json
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from infer import (
    build_decode_ready_chunk_text,
    lazy_import_inference_modules,
    resolve_device,
    sanitize_filename_component,
    try_decode_chunk_to_gp5,
)
from full_song import (
    FullSongWindowDataset,
    estimate_song_tempo,
    full_song_reference,
    cut_to_ticks,
    flatten_plans,
    parse_tempo_guess,
    plan_full_songs,
    stitch_naive,
    vocabulary_tempos,
)
from measure_tokens import score_stream
from train import (
    compute_token_accuracy,
    compute_word_error_rate,
    DadaGPChunkDataset,
    configure_custom_tokenizer_generation,
    decode_predictions,
    extract_initial_tempo,
    extract_tempo_change_value,
    extract_valid_token_set,
    filter_training_only_tokens,
    is_note_token,
    is_tempo_change_token,
    load_token_list_json,
    maybe_limit_rows_for_dev,
    parse_note_token,
    progress_iterable,
    read_manifest_csv,
    ticks_per_second,
    write_wave_file,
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
DEFAULT_ALIGNED_NOTE_DURATION_TICK_TOLERANCE = 96
DEFAULT_ALIGNED_NOTE_MATCHER = "dual_dtw"
DEFAULT_ALIGNED_FAILURE_POLICY = "fallback"
TICKS_PER_QUARTER_NOTE = 960.0
FULL_SONG_METHODS = ("naive", "naive_pred")
METHODS = ("chunks", *FULL_SONG_METHODS)
CHUNKING_POLICIES = {
    "chunks": "full_song_note_aligned",
    "naive": "full_song_naive_fixed_window",
    "naive_pred": "full_song_naive_pred_tempo",
}
DEFAULT_FX_IGNORE_TOKEN_LIST_PATH = Path("/data/home/acw644/Audio2Tab/notebooks/synthtab_token_filter.json")
STANDARD_GUITAR_STRING_PITCHS = {
    1: 64,
    2: 59,
    3: 55,
    4: 50,
    5: 45,
    6: 40,
}
_DUAL_DTW_NOTE_MATCHER: Any = None
_THEGLUENOTE_NOTE_MATCHER: Any = None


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
        "--output_csv",
        type=str,
        required=True,
        help="Aggregate results CSV to write. One row per checkpoint x manifest pair.",
    )
    parser.add_argument(
        "--export_examples_dir",
        type=str,
        default=None,
        help=(
            "Optional root directory for exporting evaluated examples as WAV chunks plus predicted GP5 files. "
            "Artifacts are grouped by checkpoint, manifest, sample_id, and chunk index."
        ),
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
        "--methods",
        nargs="+",
        choices=METHODS,
        default=["chunks"],
        help=(
            "Evaluation methods, each contributing one row per checkpoint x manifest pair. "
            "chunks: per-chunk evaluation on note-aligned chunks. "
            "naive: full-song transcription from consecutive non-overlapping windows conditioned on the "
            "annotated tempo, scored once per song (GTT's naive). "
            "naive_pred: as naive, but conditioned on a per-song tempo the model predicts from the audio "
            "(the counterpart of GTT's naive_bt)."
        ),
    )
    parser.add_argument(
        "--full_song_window_seconds",
        type=float,
        default=None,
        help="Window length for the full-song methods. Defaults to --max_audio_seconds.",
    )
    parser.add_argument(
        "--disable_aligned_metrics",
        action="store_true",
        help="Skip the parangonar aligned-note metrics entirely (GTT's metrics.disable_aligned_metrics).",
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
        "--aligned_note_duration_tick_tolerance",
        type=int,
        default=DEFAULT_ALIGNED_NOTE_DURATION_TICK_TOLERANCE,
        help="Maximum duration difference in cumulative wait ticks for duration-aware aligned note matching.",
    )
    parser.add_argument(
        "--aligned_note_matcher",
        type=str,
        choices=("dual_dtw", "thegluenote"),
        default=DEFAULT_ALIGNED_NOTE_MATCHER,
        help="Aligned-note matcher to use for aligned note metrics.",
    )
    parser.add_argument(
        "--aligned_failure_policy",
        type=str,
        choices=("fallback", "skip"),
        default=DEFAULT_ALIGNED_FAILURE_POLICY,
        help="How to handle aligned-note matcher failures: fall back to trivial alignment or skip aligned metrics.",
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
    parser.add_argument(
        "--fx_ignore_token_list_path",
        type=str,
        default=str(DEFAULT_FX_IGNORE_TOKEN_LIST_PATH),
        help="JSON file containing exact FX tokens to ignore during FX metric computation.",
    )
    parser.add_argument(
        "--fx_filter_manifest_names",
        nargs="*",
        default=None,
        help=(
            "Optional manifest selectors that should use FX ignore filtering. "
            "Matches manifest_id first, then manifest filename, then full manifest path."
        ),
    )
    parser.add_argument(
        "--shift_audio_manifest_names",
        nargs="*",
        default=None,
        help=(
            "Optional manifest selectors that should use shifted audio during evaluation. "
            "Matches manifest_id first, then manifest filename, then full manifest path."
        ),
    )
    parser.add_argument(
        "--fret_prior_json",
        type=str,
        default=None,
        help=(
            "Optional fret-prior JSON from scripts/calculate_fret_prior.py. "
            "When provided, predicted note tokens are rewritten to the argmax prior token for their pitch "
            "before note F1 metrics are computed."
        ),
    )
    parser.add_argument(
        "--fallback_fret_prior_json",
        type=str,
        default=None,
        help=(
            "Optional fallback fret-prior JSON used only when --fret_prior_json does not contain a note pitch."
        ),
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
) -> List[Dict[str, Any]]:
    resolved: List[Dict[str, Any]] = []
    for manifest_path, manifest_name in zip(manifest_paths, manifest_names):
        resolved.append(
            {
                "manifest_path": manifest_path,
                "manifest_id": manifest_name or "",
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
    eval_hop_seconds: float,
    shift_audio: bool,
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
        eval_hop_seconds=eval_hop_seconds,
        eval_schedule_mode="full_coverage",
        shift_audio=shift_audio,
        verbose=verbose,
        valid_token_set=valid_token_set,
    )


@dataclass(frozen=True)
class NoteEvent:
    onset_seconds: float
    onset_ticks: int
    duration_seconds: float
    duration_ticks: int
    string_value: int
    fret_value: int
    pitch_value: int
    has_dead_fx: bool
    nfx_tokens: Tuple[str, ...]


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


def load_fret_prior_argmax(path: Path) -> Dict[int, str]:
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)

    argmax_prior = payload.get("argmax_prior")
    if not isinstance(argmax_prior, dict):
        raise ValueError(f"Fret prior JSON '{path}' must contain an object field named 'argmax_prior'.")

    prior_by_pitch: Dict[int, str] = {}
    for raw_pitch, token in argmax_prior.items():
        try:
            pitch_value = int(raw_pitch)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Malformed pitch key in fret prior '{path}': {raw_pitch!r}") from exc
        if not isinstance(token, str) or not is_note_token(token):
            raise ValueError(f"Fret prior pitch {pitch_value} in '{path}' must map to a note token, got {token!r}.")
        string_value, fret_value = parse_note_token(token)
        token_pitch = compute_note_pitch(string_value, fret_value)
        if token_pitch != pitch_value:
            raise ValueError(
                f"Fret prior pitch {pitch_value} in '{path}' maps to token '{token}' with pitch {token_pitch}."
            )
        prior_by_pitch[pitch_value] = token

    return prior_by_pitch


def rewrite_notes_with_fret_prior(
    text: str,
    fret_prior: Dict[int, str],
    fallback_fret_prior: Optional[Dict[int, str]] = None,
) -> str:
    tokens = [token for token in str(text).split() if token]
    rewritten_tokens: List[str] = []
    fallback_fret_prior = fallback_fret_prior or {}

    for token in tokens:
        if not is_note_token(token):
            rewritten_tokens.append(token)
            continue
        try:
            string_value, fret_value = parse_note_token(token)
            pitch_value = compute_note_pitch(string_value, fret_value)
        except Exception:
            rewritten_tokens.append(token)
            continue
        rewritten_tokens.append(fret_prior.get(pitch_value, fallback_fret_prior.get(pitch_value, token)))

    return " ".join(rewritten_tokens)


def rewrite_predictions_with_fret_prior(
    predictions: Sequence[str],
    fret_prior: Optional[Dict[int, str]],
    fallback_fret_prior: Optional[Dict[int, str]] = None,
) -> List[str]:
    if fret_prior is None:
        return list(predictions)
    return [
        rewrite_notes_with_fret_prior(
            text=prediction,
            fret_prior=fret_prior,
            fallback_fret_prior=fallback_fret_prior,
        )
        for prediction in predictions
    ]


def extract_note_events_from_text(text: str, allow_malformed: bool) -> List[NoteEvent]:
    tokens = [token for token in str(text).split() if token]
    if not tokens:
        return []

    try:
        current_tempo = extract_initial_tempo(tokens)
        current_time = 0.0
        current_ticks = 0
        note_events: List[NoteEvent] = []
        current_note_index: Optional[int] = None

        for token in tokens:
            if is_note_token(token):
                string_value, fret_value = parse_note_token(token)
                note_events.append(
                    NoteEvent(
                        onset_seconds=current_time,
                        onset_ticks=current_ticks,
                        duration_seconds=0.0,
                        duration_ticks=0,
                        string_value=string_value,
                        fret_value=fret_value,
                        pitch_value=compute_note_pitch(string_value, fret_value),
                        has_dead_fx=False,
                        nfx_tokens=(),
                    )
                )
                current_note_index = len(note_events) - 1
                continue

            if token.startswith("nfx:"):
                if current_note_index is not None:
                    current_event = note_events[current_note_index]
                    note_events[current_note_index] = NoteEvent(
                        onset_seconds=current_event.onset_seconds,
                        onset_ticks=current_event.onset_ticks,
                        duration_seconds=current_event.duration_seconds,
                        duration_ticks=current_event.duration_ticks,
                        string_value=current_event.string_value,
                        fret_value=current_event.fret_value,
                        pitch_value=current_event.pitch_value,
                        has_dead_fx=current_event.has_dead_fx or token == "nfx:dead",
                        nfx_tokens=current_event.nfx_tokens + (token,),
                    )
                continue

            if is_tempo_change_token(token):
                current_tempo = extract_tempo_change_value(token)
                continue

            if token.startswith("wait:"):
                wait_ticks = int(token.split(":", 1)[1])
                current_ticks += wait_ticks
                current_time += wait_ticks / ticks_per_second(current_tempo)
                current_note_index = None
                continue

            if token in {"new_measure", "end"}:
                current_note_index = None

        return derive_note_event_durations(note_events)
    except Exception:
        if allow_malformed:
            return []
        raise


def derive_note_event_durations(note_events: Sequence[NoteEvent]) -> List[NoteEvent]:
    if not note_events:
        return []

    derived_events: List[NoteEvent] = []
    for index, event in enumerate(note_events):
        if index + 1 < len(note_events):
            next_event = note_events[index + 1]
            duration_ticks = max(0, next_event.onset_ticks - event.onset_ticks)
            duration_seconds = max(0.0, next_event.onset_seconds - event.onset_seconds)
        else:
            duration_ticks = 0
            duration_seconds = 0.0
        derived_events.append(
            NoteEvent(
                onset_seconds=event.onset_seconds,
                onset_ticks=event.onset_ticks,
                duration_seconds=duration_seconds,
                duration_ticks=duration_ticks,
                string_value=event.string_value,
                fret_value=event.fret_value,
                pitch_value=event.pitch_value,
                has_dead_fx=event.has_dead_fx,
                nfx_tokens=event.nfx_tokens,
            )
        )
    return derived_events


def build_note_identity(event: NoteEvent, identity_mode: str) -> Any:
    if identity_mode == "pitch":
        if event.has_dead_fx:
            return ("dead", True)
        return event.pitch_value
    if identity_mode == "string_fret":
        return (event.string_value, event.fret_value, event.has_dead_fx)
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


def filter_fx_text_tokens(text: str, ignored_fx_tokens: Optional[Sequence[str]]) -> str:
    if not ignored_fx_tokens:
        return str(text)
    tokens = [token for token in str(text).split() if token]
    return " ".join(filter_training_only_tokens(tokens, ignored_fx_tokens))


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
    if identity_mode == "bend":
        return "nfx:bend" if event.exact_token.startswith("nfx:bend:") else ""
    if identity_mode == "slide":
        return "nfx:slide" if event.exact_token.startswith("nfx:slide:") else ""
    if identity_mode == "hammer":
        return "nfx:hammer" if event.exact_token == "nfx:hammer" else ""
    if identity_mode == "palm_mute":
        return "nfx:palm_mute" if event.exact_token == "nfx:palm_mute" else ""
    if identity_mode == "dead":
        return "nfx:dead" if event.exact_token == "nfx:dead" else ""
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


def build_aligned_note_metric_template() -> Dict[str, float]:
    metrics = {
        "aligned_examples_skipped": 0.0,
        "aligned_pitch_precision": 0.0,
        "aligned_pitch_recall": 0.0,
        "aligned_pitch_f1": 0.0,
        "aligned_pitch_rhythm": 0.0,
        "aligned_pitch_duration_precision": 0.0,
        "aligned_pitch_duration_recall": 0.0,
        "aligned_pitch_duration_f1": 0.0,
        "aligned_string_fret_precision": 0.0,
        "aligned_string_fret_recall": 0.0,
        "aligned_string_fret_f1": 0.0,
        "aligned_string_fret_rhythm": 0.0,
        "aligned_string_fret_duration_precision": 0.0,
        "aligned_string_fret_duration_recall": 0.0,
        "aligned_string_fret_duration_f1": 0.0,
    }
    for metric_prefix in (
        "aligned_nfx_exact",
        "aligned_nfx_type",
        "aligned_nfx_bend",
        "aligned_nfx_hammer",
        "aligned_nfx_slide",
        "aligned_nfx_palm_mute",
        "aligned_nfx_dead",
    ):
        metrics[f"{metric_prefix}_precision"] = 0.0
        metrics[f"{metric_prefix}_recall"] = 0.0
        metrics[f"{metric_prefix}_f1"] = 0.0
    return metrics


def build_note_nfx_identity(token: str, identity_mode: str) -> str:
    if not token.startswith("nfx:"):
        return ""
    if identity_mode == "exact":
        return token
    if identity_mode == "type":
        return build_fx_type_token(token)
    if identity_mode == "bend":
        return "nfx:bend" if token.startswith("nfx:bend:") else ""
    if identity_mode == "slide":
        return "nfx:slide" if token.startswith("nfx:slide:") else ""
    if identity_mode == "hammer":
        return "nfx:hammer" if token == "nfx:hammer" else ""
    if identity_mode == "palm_mute":
        return "nfx:palm_mute" if token == "nfx:palm_mute" else ""
    if identity_mode == "dead":
        return "nfx:dead" if token == "nfx:dead" else ""
    raise ValueError(f"Unsupported note nfx identity mode: {identity_mode}")


def build_note_nfx_counter(event: Optional[NoteEvent], identity_mode: str) -> Counter[str]:
    if event is None:
        return Counter()
    identities = [
        identity
        for identity in (build_note_nfx_identity(token, identity_mode) for token in event.nfx_tokens)
        if identity
    ]
    return Counter(identities)


def count_counter_overlap(reference_counter: Counter[str], prediction_counter: Counter[str]) -> Tuple[int, int, int]:
    true_positives = sum(min(reference_counter[key], prediction_counter[key]) for key in set(reference_counter) | set(prediction_counter))
    false_positives = sum(prediction_counter.values()) - true_positives
    false_negatives = sum(reference_counter.values()) - true_positives
    return true_positives, false_positives, false_negatives


def compute_aligned_nfx_counts(
    alignment: Sequence[Dict[str, Any]],
    reference_id_to_event: Dict[str, NoteEvent],
    prediction_id_to_event: Dict[str, NoteEvent],
    identity_mode: str,
) -> Tuple[int, int, int]:
    true_positives = 0
    false_positives = 0
    false_negatives = 0

    for entry in alignment:
        label = entry.get("label")
        if label == "match":
            reference_event = reference_id_to_event.get(str(entry["score_id"]))
            prediction_event = prediction_id_to_event.get(str(entry["performance_id"]))
        elif label == "deletion":
            reference_event = reference_id_to_event.get(str(entry["score_id"]))
            prediction_event = None
        elif label == "insertion":
            reference_event = None
            prediction_event = prediction_id_to_event.get(str(entry["performance_id"]))
        else:
            continue

        reference_counter = build_note_nfx_counter(reference_event, identity_mode)
        prediction_counter = build_note_nfx_counter(prediction_event, identity_mode)
        tp, fp, fn = count_counter_overlap(reference_counter, prediction_counter)
        true_positives += tp
        false_positives += fp
        false_negatives += fn

    return true_positives, false_positives, false_negatives


def get_dual_dtw_note_matcher() -> Any:
    global _DUAL_DTW_NOTE_MATCHER
    if _DUAL_DTW_NOTE_MATCHER is None:
        try:
            from parangonar.match import DualDTWNoteMatcher
        except ImportError as exc:
            raise RuntimeError(
                "Aligned note metrics require parangonar to be installed in the evaluation environment."
            ) from exc
        _DUAL_DTW_NOTE_MATCHER = DualDTWNoteMatcher()
    return _DUAL_DTW_NOTE_MATCHER


def get_thegluenote_note_matcher() -> Any:
    global _THEGLUENOTE_NOTE_MATCHER
    if _THEGLUENOTE_NOTE_MATCHER is None:
        try:
            from parangonar.match import TheGlueNoteMatcher
        except ImportError as exc:
            raise RuntimeError(
                "Aligned note metrics with TheGlueNote require parangonar to be installed in the evaluation environment."
            ) from exc
        try:
            _THEGLUENOTE_NOTE_MATCHER = TheGlueNoteMatcher()
        except Exception as exc:
            raise RuntimeError(f"Failed to initialize TheGlueNoteMatcher: {exc}") from exc
    return _THEGLUENOTE_NOTE_MATCHER


def get_aligned_note_matcher(aligned_note_matcher: str) -> Any:
    if aligned_note_matcher == "dual_dtw":
        return get_dual_dtw_note_matcher()
    if aligned_note_matcher == "thegluenote":
        return get_thegluenote_note_matcher()
    raise ValueError(f"Unsupported aligned note matcher: {aligned_note_matcher}")


def build_score_note_array(note_events: Sequence[NoteEvent]) -> np.ndarray:
    fields = [
        ("id", "U64"),
        ("pitch", "i4"),
        ("onset_beat", "f4"),
        ("duration_beat", "f4"),
        ("onset_quarter", "f4"),
        ("duration_quarter", "f4"),
        ("is_grace", "?"),
    ]
    return np.array(
        [
            (
                f"ref_{index}",
                event.pitch_value,
                float(event.onset_ticks) / TICKS_PER_QUARTER_NOTE,
                float(event.duration_ticks) / TICKS_PER_QUARTER_NOTE,
                float(event.onset_ticks) / TICKS_PER_QUARTER_NOTE,
                float(event.duration_ticks) / TICKS_PER_QUARTER_NOTE,
                False,
            )
            for index, event in enumerate(note_events)
        ],
        dtype=fields,
    )


def build_performance_note_array(note_events: Sequence[NoteEvent]) -> np.ndarray:
    fields = [
        ("id", "U64"),
        ("pitch", "i4"),
        ("onset_sec", "f4"),
        ("duration_sec", "f4"),
    ]
    return np.array(
        [
            (
                f"pred_{index}",
                event.pitch_value,
                float(event.onset_seconds),
                float(event.duration_seconds),
            )
            for index, event in enumerate(note_events)
        ],
        dtype=fields,
    )


def build_trivial_alignment(
    score_note_array: np.ndarray,
    performance_note_array: np.ndarray,
) -> List[Dict[str, str]]:
    alignment: List[Dict[str, str]] = []
    shared_count = min(len(score_note_array), len(performance_note_array))

    for index in range(shared_count):
        alignment.append(
            {
                "label": "match",
                "score_id": str(score_note_array["id"][index]),
                "performance_id": str(performance_note_array["id"][index]),
            }
        )
    for index in range(shared_count, len(score_note_array)):
        alignment.append({"label": "deletion", "score_id": str(score_note_array["id"][index])})
    for index in range(shared_count, len(performance_note_array)):
        alignment.append({"label": "insertion", "performance_id": str(performance_note_array["id"][index])})
    return alignment


def compute_aligned_identity_counts(
    alignment: Sequence[Dict[str, Any]],
    reference_id_to_event: Dict[str, NoteEvent],
    prediction_id_to_event: Dict[str, NoteEvent],
    identity_mode: str,
    duration_tick_tolerance: Optional[int] = None,
) -> Tuple[int, int, int]:
    true_positives = 0
    false_positives = 0
    false_negatives = 0

    for entry in alignment:
        label = entry.get("label")
        if label == "match":
            reference_event = reference_id_to_event.get(str(entry["score_id"]))
            prediction_event = prediction_id_to_event.get(str(entry["performance_id"]))
            if reference_event is None or prediction_event is None:
                false_positives += prediction_event is not None
                false_negatives += reference_event is not None
                continue
            identities_match = build_note_identity(reference_event, identity_mode) == build_note_identity(
                prediction_event, identity_mode
            )
            duration_matches = True
            if duration_tick_tolerance is not None:
                duration_matches = abs(reference_event.duration_ticks - prediction_event.duration_ticks) <= int(
                    duration_tick_tolerance
                )
            if identities_match and duration_matches:
                true_positives += 1
            else:
                false_positives += 1
                false_negatives += 1
        elif label == "deletion":
            false_negatives += 1
        elif label == "insertion":
            false_positives += 1

    return true_positives, false_positives, false_negatives


def compute_pair_rhythm_score(reference_event: NoteEvent, prediction_event: NoteEvent) -> float:
    reference_duration_ms = float(reference_event.duration_seconds) * 1000.0
    prediction_duration_ms = float(prediction_event.duration_seconds) * 1000.0
    duration_difference_ms = abs(reference_duration_ms - prediction_duration_ms)
    if duration_difference_ms <= 100.0:
        return 1.0
    if reference_duration_ms <= 0.0:
        return 0.0
    return max(0.0, 1.0 - (duration_difference_ms / reference_duration_ms))


def compute_aligned_rhythm_score(
    alignment: Sequence[Dict[str, Any]],
    reference_id_to_event: Dict[str, NoteEvent],
    prediction_id_to_event: Dict[str, NoteEvent],
    identity_mode: str,
) -> float:
    scores: List[float] = []
    for entry in alignment:
        if entry.get("label") != "match":
            continue
        reference_event = reference_id_to_event.get(str(entry["score_id"]))
        prediction_event = prediction_id_to_event.get(str(entry["performance_id"]))
        if reference_event is None or prediction_event is None:
            continue
        if build_note_identity(reference_event, identity_mode) != build_note_identity(prediction_event, identity_mode):
            continue
        scores.append(compute_pair_rhythm_score(reference_event, prediction_event))

    if not scores:
        return 0.0
    return sum(scores) / len(scores)


def compute_aligned_note_detection_metrics(
    references: Sequence[str],
    predictions: Sequence[str],
    aligned_note_duration_tick_tolerance: int,
    aligned_note_matcher: str = DEFAULT_ALIGNED_NOTE_MATCHER,
    aligned_failure_policy: str = DEFAULT_ALIGNED_FAILURE_POLICY,
) -> Dict[str, float]:
    counts_by_metric: Dict[str, Dict[str, int]] = {
        "aligned_pitch": {"tp": 0, "fp": 0, "fn": 0},
        "aligned_pitch_duration": {"tp": 0, "fp": 0, "fn": 0},
        "aligned_string_fret": {"tp": 0, "fp": 0, "fn": 0},
        "aligned_string_fret_duration": {"tp": 0, "fp": 0, "fn": 0},
        "aligned_nfx_exact": {"tp": 0, "fp": 0, "fn": 0},
        "aligned_nfx_type": {"tp": 0, "fp": 0, "fn": 0},
        "aligned_nfx_bend": {"tp": 0, "fp": 0, "fn": 0},
        "aligned_nfx_hammer": {"tp": 0, "fp": 0, "fn": 0},
        "aligned_nfx_slide": {"tp": 0, "fp": 0, "fn": 0},
        "aligned_nfx_palm_mute": {"tp": 0, "fp": 0, "fn": 0},
        "aligned_nfx_dead": {"tp": 0, "fp": 0, "fn": 0},
    }
    rhythm_scores = {
        "aligned_pitch_rhythm": [],
        "aligned_string_fret_rhythm": [],
    }

    matcher = get_aligned_note_matcher(aligned_note_matcher)
    aligned_nfx_metric_prefixes = (
        "aligned_nfx_exact",
        "aligned_nfx_type",
        "aligned_nfx_bend",
        "aligned_nfx_hammer",
        "aligned_nfx_slide",
        "aligned_nfx_palm_mute",
        "aligned_nfx_dead",
    )
    aligned_nfx_metric_modes = (
        ("aligned_nfx_exact", "exact"),
        ("aligned_nfx_type", "type"),
        ("aligned_nfx_bend", "bend"),
        ("aligned_nfx_hammer", "hammer"),
        ("aligned_nfx_slide", "slide"),
        ("aligned_nfx_palm_mute", "palm_mute"),
        ("aligned_nfx_dead", "dead"),
    )
    aligned_note_metric_prefixes = tuple(
        metric_prefix for metric_prefix in counts_by_metric if metric_prefix not in aligned_nfx_metric_prefixes
    )
    skipped_examples = 0

    for example_index, (reference_text, prediction_text) in enumerate(zip(references, predictions)):
        reference_events = extract_note_events_from_text(reference_text, allow_malformed=False)
        prediction_events = extract_note_events_from_text(prediction_text, allow_malformed=True)

        if not reference_events and not prediction_events:
            continue
        if not reference_events:
            for metric_prefix in aligned_note_metric_prefixes:
                counts_by_metric[metric_prefix]["fp"] += len(prediction_events)
            for metric_prefix, identity_mode in aligned_nfx_metric_modes:
                counts_by_metric[metric_prefix]["fp"] += sum(
                    sum(build_note_nfx_counter(event, identity_mode).values()) for event in prediction_events
                )
            continue
        if not prediction_events:
            for metric_prefix in aligned_note_metric_prefixes:
                counts_by_metric[metric_prefix]["fn"] += len(reference_events)
            for metric_prefix, identity_mode in aligned_nfx_metric_modes:
                counts_by_metric[metric_prefix]["fn"] += sum(
                    sum(build_note_nfx_counter(event, identity_mode).values()) for event in reference_events
                )
            continue

        score_note_array = build_score_note_array(reference_events)
        performance_note_array = build_performance_note_array(prediction_events)
        if min(len(reference_events), len(prediction_events)) <= 1:
            alignment = build_trivial_alignment(score_note_array, performance_note_array)
        else:
            try:
                alignment = matcher(score_note_array, performance_note_array)
            except Exception as exc:
                if aligned_failure_policy == "skip":
                    skipped_examples += 1
                    print(
                        "Warning: skipping aligned metrics for example "
                        f"{example_index} (ref_notes={len(reference_events)}, pred_notes={len(prediction_events)}) "
                        f"because {type(exc).__name__}: {exc}"
                    )
                    continue
                print(
                    "Warning: falling back to trivial alignment for example "
                    f"{example_index} (ref_notes={len(reference_events)}, pred_notes={len(prediction_events)}) "
                    f"because {type(exc).__name__}: {exc}"
                )
                alignment = build_trivial_alignment(score_note_array, performance_note_array)

        reference_id_to_event = {f"ref_{index}": event for index, event in enumerate(reference_events)}
        prediction_id_to_event = {f"pred_{index}": event for index, event in enumerate(prediction_events)}

        rhythm_scores["aligned_pitch_rhythm"].append(
            compute_aligned_rhythm_score(
                alignment=alignment,
                reference_id_to_event=reference_id_to_event,
                prediction_id_to_event=prediction_id_to_event,
                identity_mode="pitch",
            )
        )
        rhythm_scores["aligned_string_fret_rhythm"].append(
            compute_aligned_rhythm_score(
                alignment=alignment,
                reference_id_to_event=reference_id_to_event,
                prediction_id_to_event=prediction_id_to_event,
                identity_mode="string_fret",
            )
        )

        for metric_prefix, identity_mode in (
            ("aligned_pitch", "pitch"),
            ("aligned_pitch_duration", "pitch"),
            ("aligned_string_fret", "string_fret"),
            ("aligned_string_fret_duration", "string_fret"),
        ):
            tp, fp, fn = compute_aligned_identity_counts(
                alignment=alignment,
                reference_id_to_event=reference_id_to_event,
                prediction_id_to_event=prediction_id_to_event,
                identity_mode=identity_mode,
                duration_tick_tolerance=(
                    aligned_note_duration_tick_tolerance if metric_prefix.endswith("_duration") else None
                ),
            )
            counts_by_metric[metric_prefix]["tp"] += tp
            counts_by_metric[metric_prefix]["fp"] += fp
            counts_by_metric[metric_prefix]["fn"] += fn

        for metric_prefix, identity_mode in aligned_nfx_metric_modes:
            tp, fp, fn = compute_aligned_nfx_counts(
                alignment=alignment,
                reference_id_to_event=reference_id_to_event,
                prediction_id_to_event=prediction_id_to_event,
                identity_mode=identity_mode,
            )
            counts_by_metric[metric_prefix]["tp"] += tp
            counts_by_metric[metric_prefix]["fp"] += fp
            counts_by_metric[metric_prefix]["fn"] += fn

    metrics = build_aligned_note_metric_template()
    metrics["aligned_examples_skipped"] = float(skipped_examples)
    for metric_prefix, counts in counts_by_metric.items():
        precision, recall, f1 = compute_precision_recall_f1(
            true_positives=counts["tp"],
            false_positives=counts["fp"],
            false_negatives=counts["fn"],
        )
        metrics[f"{metric_prefix}_precision"] = precision
        metrics[f"{metric_prefix}_recall"] = recall
        metrics[f"{metric_prefix}_f1"] = f1
    for metric_name, values in rhythm_scores.items():
        metrics[metric_name] = 0.0 if not values else sum(values) / len(values)
    return metrics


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
        if not reference_identity:
            continue
        reference_onset = build_fx_onset_value(reference_event, onset_mode)
        for prediction_index, prediction_event in enumerate(prediction_events):
            prediction_identity = build_fx_identity(prediction_event, identity_mode)
            if not prediction_identity or prediction_identity != reference_identity:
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

    relevant_reference_count = sum(1 for event in reference_events if build_fx_identity(event, identity_mode))
    relevant_prediction_count = sum(1 for event in prediction_events if build_fx_identity(event, identity_mode))
    true_positives = len(matched_reference_indices)
    false_positives = relevant_prediction_count - true_positives
    false_negatives = relevant_reference_count - true_positives
    return true_positives, false_positives, false_negatives


def compute_fx_detection_metrics(
    references: Sequence[str],
    predictions: Sequence[str],
    note_time_tolerance_ms: float,
    note_tick_tolerance: int,
    ignored_fx_tokens: Optional[Sequence[str]] = None,
) -> Dict[str, float]:
    effect_metric_configs = (
        ("bend", "bend"),
        ("hammer", "hammer"),
        ("slide", "slide"),
        ("palm_mute", "palm_mute"),
        ("dead", "dead"),
    )
    counts_by_metric: Dict[str, Dict[str, int]] = {
        "time_fx_exact": {"tp": 0, "fp": 0, "fn": 0},
        "time_fx_type": {"tp": 0, "fp": 0, "fn": 0},
        "tick_fx_exact": {"tp": 0, "fp": 0, "fn": 0},
        "tick_fx_type": {"tp": 0, "fp": 0, "fn": 0},
    }
    for onset_prefix in ("time", "tick"):
        for metric_suffix, _ in effect_metric_configs:
            counts_by_metric[f"{onset_prefix}_fx_{metric_suffix}"] = {"tp": 0, "fp": 0, "fn": 0}
    time_tolerance_seconds = float(note_time_tolerance_ms) / 1000.0

    for reference_text, prediction_text in zip(references, predictions):
        filtered_reference_text = filter_fx_text_tokens(reference_text, ignored_fx_tokens)
        filtered_prediction_text = filter_fx_text_tokens(prediction_text, ignored_fx_tokens)
        reference_events = extract_fx_events_from_text(filtered_reference_text, allow_malformed=False)
        prediction_events = extract_fx_events_from_text(filtered_prediction_text, allow_malformed=True)

        metric_configs = [
            ("time_fx_exact", "time", "exact", time_tolerance_seconds),
            ("time_fx_type", "time", "type", time_tolerance_seconds),
            ("tick_fx_exact", "tick", "exact", float(note_tick_tolerance)),
            ("tick_fx_type", "tick", "type", float(note_tick_tolerance)),
        ]
        for metric_suffix, identity_mode in effect_metric_configs:
            metric_configs.append((f"time_fx_{metric_suffix}", "time", identity_mode, time_tolerance_seconds))
            metric_configs.append((f"tick_fx_{metric_suffix}", "tick", identity_mode, float(note_tick_tolerance)))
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


def load_ignored_fx_tokens(ignore_token_list_path: Optional[Path]) -> List[str]:
    if ignore_token_list_path is None:
        return []

    ignored_tokens: List[str] = []
    seen = set()
    for token in load_token_list_json(ignore_token_list_path):
        if token not in seen:
            seen.add(token)
            ignored_tokens.append(token)
    return ignored_tokens


def manifest_matches_selectors(manifest_resource: Dict[str, Any], selectors: Sequence[str]) -> bool:
    if not selectors:
        return False

    manifest_path = manifest_resource["manifest_path"]
    manifest_id = manifest_resource["manifest_id"]
    selector_lookup = {selector for selector in selectors if selector}

    if manifest_id and manifest_id in selector_lookup:
        return True
    if manifest_path.name in selector_lookup:
        return True
    if str(manifest_path) in selector_lookup:
        return True
    return False


def extract_chunk_tempo_bpm(text: str, allow_missing: bool) -> Optional[float]:
    tokens = [token for token in str(text).split() if token]
    for token in tokens:
        if token.startswith("tempo:"):
            tempo_value = token.split(":", 1)[1]
            try:
                bpm = float(tempo_value)
            except ValueError as exc:
                raise ValueError(f"Malformed tempo token '{token}' in chunk text.") from exc
            if bpm <= 0.0:
                raise ValueError(f"Tempo BPM must be positive, got {bpm} from token '{token}'.")
            return bpm
    if allow_missing:
        return None
    raise ValueError("Missing required tempo token in chunk text.")


def reference_chunk_contains_tempo_change(text: str) -> bool:
    tokens = [token for token in str(text).split() if token]
    return any(is_tempo_change_token(token) for token in tokens)


def is_tempo_within_relative_tolerance(reference_bpm: float, candidate_bpm: float, tolerance: float = 0.04) -> bool:
    return abs(candidate_bpm - reference_bpm) / reference_bpm <= tolerance


def compute_tempo_accuracy_metrics(references: Sequence[str], predictions: Sequence[str]) -> Dict[str, float]:
    if len(references) != len(predictions):
        raise ValueError(
            f"Tempo metrics require aligned references/predictions, got {len(references)} and {len(predictions)}."
        )

    acc1_hits = 0
    acc2_hits = 0

    for example_index, (reference_text, prediction_text) in enumerate(zip(references, predictions)):
        if reference_chunk_contains_tempo_change(reference_text):
            raise ValueError(
                "Tempo accuracy metrics do not support tempo-change material. "
                f"Found a tempo-change token in evaluated reference chunk index {example_index}."
            )

        reference_bpm = extract_chunk_tempo_bpm(reference_text, allow_missing=False)
        prediction_bpm = extract_chunk_tempo_bpm(prediction_text, allow_missing=True)
        if prediction_bpm is None:
            continue

        if is_tempo_within_relative_tolerance(reference_bpm, prediction_bpm):
            acc1_hits += 1

        acc2_candidates = (
            prediction_bpm,
            prediction_bpm * 2.0,
            prediction_bpm * 3.0,
            prediction_bpm / 2.0,
            prediction_bpm / 3.0,
        )
        if any(is_tempo_within_relative_tolerance(reference_bpm, candidate_bpm) for candidate_bpm in acc2_candidates):
            acc2_hits += 1

    total_examples = len(references)
    if total_examples == 0:
        return {"tempo_acc1": 0.0, "tempo_acc2": 0.0}

    return {
        "tempo_acc1": acc1_hits / total_examples,
        "tempo_acc2": acc2_hits / total_examples,
    }


def build_eval_metrics(references: Sequence[str], predictions: Sequence[str]) -> Dict[str, float]:
    metrics = {
        "token_accuracy": compute_token_accuracy(references, predictions),
        "wer": compute_word_error_rate(references, predictions),
    }
    return metrics


def compute_eval_metrics(
    references: Sequence[str],
    predictions: Sequence[str],
    note_time_tolerance_ms: float,
    note_tick_tolerance: int,
    aligned_note_duration_tick_tolerance: int,
    aligned_note_matcher: str,
    aligned_failure_policy: str,
    disable_aligned_metrics: bool = False,
    ignored_fx_tokens: Optional[Sequence[str]] = None,
    fret_prior: Optional[Dict[int, str]] = None,
    fallback_fret_prior: Optional[Dict[int, str]] = None,
) -> Dict[str, float]:
    # Scored on GTT's footing: no measure layer, and a note tied across a barline counts once.
    references = [score_stream(text) for text in references]
    predictions = [score_stream(text) for text in predictions]
    note_metric_predictions = rewrite_predictions_with_fret_prior(
        predictions=predictions,
        fret_prior=fret_prior,
        fallback_fret_prior=fallback_fret_prior,
    )

    metrics = build_eval_metrics(references, predictions)
    metrics.update(
        compute_note_detection_metrics(
            references=references,
            predictions=note_metric_predictions,
            note_time_tolerance_ms=note_time_tolerance_ms,
            note_tick_tolerance=note_tick_tolerance,
        )
    )
    if not disable_aligned_metrics:
        metrics.update(
            compute_aligned_note_detection_metrics(
                references=references,
                predictions=note_metric_predictions,
                aligned_note_duration_tick_tolerance=aligned_note_duration_tick_tolerance,
                aligned_note_matcher=aligned_note_matcher,
                aligned_failure_policy=aligned_failure_policy,
            )
        )
    metrics.update(
        compute_fx_detection_metrics(
            references=references,
            predictions=predictions,
            note_time_tolerance_ms=note_time_tolerance_ms,
            note_tick_tolerance=note_tick_tolerance,
            ignored_fx_tokens=ignored_fx_tokens,
        )
    )
    metrics.update(
        compute_tempo_accuracy_metrics(
            references=references,
            predictions=predictions,
        )
    )
    return metrics


@dataclass
class EvalDataCollator:
    processor_feature_extractor: Any
    target_sample_rate: int
    include_example_metadata: bool = False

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
        if self.include_example_metadata:
            batch["example_metadata"] = [
                {
                    "text": feature["text"],
                    "tokens": list(feature["tokens"]),
                    "audio_array": feature["audio_array"],
                    "sample_id": feature["sample_id"],
                    "dataset_name": feature["dataset_name"],
                    "audio_path": feature["audio_path"],
                    "tab_path": feature["tab_path"],
                    "start_time": feature["start_time"],
                    "end_time": feature["end_time"],
                    "audio_start_time": feature["audio_start_time"],
                    "audio_end_time": feature["audio_end_time"],
                }
                for feature in features
            ]
        return batch


def resolve_export_directory_name(primary_value: str, fallback_value: str) -> str:
    return sanitize_filename_component(primary_value or fallback_value)


def format_chunk_directory_name(example_index: int, metadata: Dict[str, Any]) -> str:
    start_time = float(metadata["audio_start_time"])
    end_time = float(metadata["audio_end_time"])
    return sanitize_filename_component(f"{example_index:06d}_{start_time:.3f}-{end_time:.3f}")


def make_json_serializable(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): make_json_serializable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [make_json_serializable(item) for item in value]
    return value


def export_evaluation_example(
    example_dir: Path,
    example_index: int,
    metadata: Dict[str, Any],
    prediction_text: str,
    checkpoint_resources: Dict[str, Any],
    manifest_resources: Dict[str, Any],
    target_sample_rate: int,
    generation_max_length: int,
) -> Dict[str, Any]:
    example_dir.mkdir(parents=True, exist_ok=True)

    audio_output_path = example_dir / "audio.wav"
    gp5_output_path = example_dir / "prediction.gp5"
    metadata_output_path = example_dir / "metadata.json"

    write_wave_file(audio_output_path, metadata["audio_array"], target_sample_rate)

    prediction_tokens = [token for token in prediction_text.split() if token]
    gp5_decode_error = None
    gp5_file = None
    try:
        decode_text = build_decode_ready_chunk_text(prediction_tokens)
        gp5_decode_error = try_decode_chunk_to_gp5(decode_text, gp5_output_path)
        if gp5_decode_error is None:
            gp5_file = str(gp5_output_path)
    except Exception as exc:
        gp5_decode_error = str(exc)

    manifest_path = manifest_resources["manifest_path"]
    checkpoint_path = checkpoint_resources["checkpoint_path"]
    exported_metadata = {
        "index": example_index,
        "sample_id": metadata["sample_id"],
        "dataset_name": metadata["dataset_name"],
        "manifest_csv": str(manifest_path),
        "manifest_name": manifest_path.name,
        "manifest_id": manifest_resources["manifest_id"],
        "checkpoint_path": str(checkpoint_path),
        "checkpoint_name": checkpoint_path.name,
        "checkpoint_id": checkpoint_resources["checkpoint_id"],
        "tokenizer_dir": str(checkpoint_resources["tokenizer_dir"]),
        "feature_extractor_dir": str(checkpoint_resources["feature_extractor_dir"]),
        "target_sample_rate": target_sample_rate,
        "generation_max_length": generation_max_length,
        "tab_path": metadata["tab_path"],
        "audio_path": metadata["audio_path"],
        "start_time": metadata["start_time"],
        "end_time": metadata["end_time"],
        "audio_start_time": metadata["audio_start_time"],
        "audio_end_time": metadata["audio_end_time"],
        "reference_text": metadata["text"],
        "reference_tokens": metadata["tokens"],
        "predicted_text": prediction_text,
        "predicted_tokens": prediction_tokens,
        "audio_file": str(audio_output_path),
        "gp5_file": gp5_file,
        "gp5_decode_error": gp5_decode_error,
    }
    exported_metadata = make_json_serializable(exported_metadata)
    metadata_output_path.write_text(json.dumps(exported_metadata, indent=2), encoding="utf-8")
    return exported_metadata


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
    checkpoint_resources: Dict[str, Any],
    manifest_resources: Dict[str, Any],
    dataset: DadaGPChunkDataset,
    model_bundle: Tuple[Any, Any, Any, Any, str],
    target_sample_rate: int,
    generation_max_length: int,
    per_device_eval_batch_size: int,
    dataloader_num_workers: int,
    metric_kwargs: Dict[str, Any],
    export_examples_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    checkpoint_path = checkpoint_resources["checkpoint_path"]
    inference_imports, tokenizer, feature_extractor, model, device = model_bundle
    torch_module = inference_imports["torch"]
    data_loader = torch_module.utils.data.DataLoader(
        dataset,
        batch_size=per_device_eval_batch_size,
        shuffle=False,
        num_workers=dataloader_num_workers,
        collate_fn=EvalDataCollator(
            processor_feature_extractor=feature_extractor,
            target_sample_rate=target_sample_rate,
            include_example_metadata=export_examples_dir is not None,
        ),
    )

    decoded_predictions: List[str] = []
    decoded_references: List[str] = []
    exported_examples: List[Dict[str, Any]] = []
    manifest_export_dir = None
    if export_examples_dir is not None:
        checkpoint_dir_name = resolve_export_directory_name(
            checkpoint_resources["checkpoint_id"], checkpoint_path.name
        )
        manifest_path = manifest_resources["manifest_path"]
        manifest_dir_name = resolve_export_directory_name(manifest_resources["manifest_id"], manifest_path.stem)
        manifest_export_dir = export_examples_dir / checkpoint_dir_name / manifest_dir_name
        manifest_export_dir.mkdir(parents=True, exist_ok=True)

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
        batch_start_index = len(decoded_predictions)
        if manifest_export_dir is not None:
            for batch_offset, (prediction_text, metadata) in enumerate(
                zip(prediction_texts, batch["example_metadata"])
            ):
                example_index = batch_start_index + batch_offset
                sample_dir_name = sanitize_filename_component(str(metadata["sample_id"]))
                chunk_dir_name = format_chunk_directory_name(example_index, metadata)
                example_dir = manifest_export_dir / sample_dir_name / chunk_dir_name
                exported_examples.append(
                    export_evaluation_example(
                        example_dir=example_dir,
                        example_index=example_index,
                        metadata=metadata,
                        prediction_text=prediction_text,
                        checkpoint_resources=checkpoint_resources,
                        manifest_resources=manifest_resources,
                        target_sample_rate=target_sample_rate,
                        generation_max_length=generation_max_length,
                    )
                )
        decoded_predictions.extend(prediction_texts)
        decoded_references.extend(batch["texts"])

    elapsed_seconds = time.time() - started_at

    if manifest_export_dir is not None:
        summary_path = manifest_export_dir / "summary.json"
        summary_path.write_text(json.dumps(exported_examples, indent=2), encoding="utf-8")

    metrics = compute_eval_metrics(decoded_references, decoded_predictions, **metric_kwargs)
    return {
        "device": device,
        "num_examples": len(dataset),
        "elapsed_seconds": elapsed_seconds,
        "metrics": metrics,
    }


def special_token_id(tokenizer: Any, token: str) -> int:
    token_id = tokenizer.convert_tokens_to_ids(token)
    if token_id is None or (token_id == tokenizer.unk_token_id and token != tokenizer.unk_token):
        raise ValueError(f"Token '{token}' is not in the tokenizer vocabulary, so it cannot be forced as a prefix.")
    return int(token_id)


def decoder_bos_prefix(bos_id: int) -> List[int]:
    # Training labels keep the tokenizer's leading <|bos|> and Whisper shifts them right with <|bos|> as the
    # decoder start token, so every training decode opened <|bos|> <|bos|> tempo:X start.
    return [bos_id, bos_id]


def build_window_data_loader(
    torch_module: Any,
    dataset: FullSongWindowDataset,
    feature_extractor: Any,
    target_sample_rate: int,
    per_device_eval_batch_size: int,
    dataloader_num_workers: int,
) -> Any:
    return torch_module.utils.data.DataLoader(
        dataset,
        batch_size=per_device_eval_batch_size,
        shuffle=False,
        num_workers=dataloader_num_workers,
        collate_fn=EvalDataCollator(
            processor_feature_extractor=feature_extractor,
            target_sample_rate=target_sample_rate,
        ),
    )


def predict_window_tempos(
    model_bundle: Tuple[Any, Any, Any, Any, str],
    window_dataset: FullSongWindowDataset,
    target_sample_rate: int,
    per_device_eval_batch_size: int,
    dataloader_num_workers: int,
) -> List[Optional[float]]:
    """Return the model's own tempo guess for every window: one greedy decoder step after the BOS prefix."""
    inference_imports, tokenizer, feature_extractor, model, device = model_bundle
    torch_module = inference_imports["torch"]
    bos_id = int(tokenizer.bos_token_id)
    data_loader = build_window_data_loader(
        torch_module,
        window_dataset,
        feature_extractor,
        target_sample_rate,
        per_device_eval_batch_size,
        dataloader_num_workers,
    )

    guesses: List[Optional[float]] = []
    for batch in progress_iterable(data_loader, description="Predicting window tempos", total=len(data_loader)):
        input_features = batch["input_features"].to(device)
        decoder_input_ids = torch_module.tensor(
            [decoder_bos_prefix(bos_id)] * input_features.shape[0], dtype=torch_module.long, device=device
        )
        with torch_module.no_grad():
            logits = model(input_features=input_features, decoder_input_ids=decoder_input_ids).logits[:, -1]
        first_tokens = tokenizer.convert_ids_to_tokens(logits.argmax(dim=-1).cpu().tolist())
        guesses.extend(parse_tempo_guess(token) for token in first_tokens)
    return guesses


def evaluate_checkpoint_full_song(
    method: str,
    dataset: DadaGPChunkDataset,
    model_bundle: Tuple[Any, Any, Any, Any, str],
    target_sample_rate: int,
    generation_max_length: int,
    per_device_eval_batch_size: int,
    dataloader_num_workers: int,
    window_seconds: float,
    shift_audio: bool,
    metric_kwargs: Dict[str, Any],
) -> Dict[str, Any]:
    """Transcribe every song from consecutive non-overlapping windows and score one pair per song.

    `naive` forces each song's annotated tempo on every window. `naive_pred` first asks the model for a tempo
    guess per window, takes the median per song (snapped to the vocabulary) and forces that instead, without
    the count-in shift, which is read off the annotation (GTT's tracked grid applies none either).
    """
    if method not in FULL_SONG_METHODS:
        raise ValueError(f"Unsupported full-song method: {method}")
    inference_imports, tokenizer, feature_extractor, model, device = model_bundle
    torch_module = inference_imports["torch"]
    songs = dataset.songs
    rows = dataset.rows
    started_at = time.time()

    if method == "naive":
        plans = plan_full_songs(songs, window_seconds, shift_audio, lambda _, song: song.initial_tempo)
    else:
        guess_plans = plan_full_songs(songs, window_seconds, False, lambda _, song: song.initial_tempo)
        guesses = predict_window_tempos(
            model_bundle,
            FullSongWindowDataset(rows, guess_plans, target_sample_rate),
            target_sample_rate,
            per_device_eval_batch_size,
            dataloader_num_workers,
        )
        guesses_by_song: Dict[int, List[Optional[float]]] = {}
        for (plan_index, _), guess in zip(flatten_plans(guess_plans), guesses):
            guesses_by_song.setdefault(plan_index, []).append(guess)

        tempos = vocabulary_tempos(extract_valid_token_set(tokenizer))
        song_tempos: Dict[int, int] = {}
        for song_index, song in enumerate(songs):
            bpm, used_fallback = estimate_song_tempo(guesses_by_song.get(song_index, []), tempos)
            song_tempos[song_index] = bpm
            if used_fallback:
                print(
                    f"Warning: no usable tempo guess for '{song.audio_path}'; "
                    f"falling back to {bpm} bpm."
                )
            elif abs(bpm - song.initial_tempo) / float(song.initial_tempo) > 0.04:
                print(
                    f"Predicted tempo for '{song.audio_path}' disagrees with the annotation: "
                    f"{bpm} bpm predicted against {song.initial_tempo} bpm annotated."
                )
        plans = plan_full_songs(songs, window_seconds, False, lambda index, _: song_tempos[index])

    window_dataset = FullSongWindowDataset(rows, plans, target_sample_rate)
    data_loader = build_window_data_loader(
        torch_module,
        window_dataset,
        feature_extractor,
        target_sample_rate,
        per_device_eval_batch_size,
        dataloader_num_workers,
    )
    bos_id = int(tokenizer.bos_token_id)
    start_id = special_token_id(tokenizer, "start")
    tempo_ids = {plan.bpm: special_token_id(tokenizer, f"tempo:{plan.bpm}") for plan in plans if plan.windows}
    window_index = flatten_plans(plans)
    print(f"{method}: decoding {len(window_dataset)} window(s) across {len(plans)} song(s).")

    decoded_windows: List[str] = []
    for batch in progress_iterable(data_loader, description=f"Decoding {method} windows", total=len(data_loader)):
        input_features = batch["input_features"].to(device)
        batch_plans = [
            plans[plan_index]
            for plan_index, _ in window_index[len(decoded_windows) : len(decoded_windows) + input_features.shape[0]]
        ]
        decoder_input_ids = torch_module.tensor(
            [[*decoder_bos_prefix(bos_id), tempo_ids[plan.bpm], start_id] for plan in batch_plans],
            dtype=torch_module.long,
            device=device,
        )
        with torch_module.no_grad():
            generated_ids = model.generate(
                input_features=input_features,
                decoder_input_ids=decoder_input_ids,
                max_length=generation_max_length,
            )
        decoded_windows.extend(text.strip() for text in decode_predictions(generated_ids.cpu().tolist(), tokenizer))

    pieces_by_plan: List[List[List[str]]] = [[] for _ in plans]
    for (plan_index, plan_window_index), text in zip(window_index, decoded_windows):
        window = plans[plan_index].windows[plan_window_index]
        pieces_by_plan[plan_index].append(cut_to_ticks(text.split(), window.window_ticks))

    predictions = [stitch_naive(pieces, plan.bpm) for plan, pieces in zip(plans, pieces_by_plan)]
    references = [full_song_reference(songs[plan.song_index]) for plan in plans]
    elapsed_seconds = time.time() - started_at

    metrics = compute_eval_metrics(references, predictions, **metric_kwargs)
    return {
        "device": device,
        "num_examples": len(plans),
        "num_windows": len(window_dataset),
        "elapsed_seconds": elapsed_seconds,
        "metrics": metrics,
    }


def build_result_row(
    manifest_resources: Dict[str, Any],
    checkpoint_resources: Dict[str, Any],
    test_split: str,
    generation_max_length: int,
    aligned_note_matcher: str,
    shift_audio: bool,
    fret_prior_path: Optional[Path],
    fallback_fret_prior_path: Optional[Path],
    result: Dict[str, Any],
    method: str = "chunks",
    full_song_window_seconds: Optional[float] = None,
    aligned_metrics_enabled: bool = True,
) -> Dict[str, Any]:
    manifest_path = manifest_resources["manifest_path"]
    row = {
        "method": method,
        "manifest_csv": str(manifest_path),
        "manifest_name": manifest_path.name,
        "manifest_id": manifest_resources["manifest_id"],
        "checkpoint_path": str(checkpoint_resources["checkpoint_path"]),
        "checkpoint_name": checkpoint_resources["checkpoint_path"].name,
        "checkpoint_id": checkpoint_resources["checkpoint_id"],
        "tokenizer_dir": str(checkpoint_resources["tokenizer_dir"]),
        "feature_extractor_dir": str(checkpoint_resources["feature_extractor_dir"]),
        "test_split": test_split,
        "num_examples": result["num_examples"],
        "num_windows": result.get("num_windows", ""),
        "device": result["device"],
        "generation_max_length": generation_max_length,
        "alignment_method": aligned_note_matcher if aligned_metrics_enabled else "",
        "aligned_metrics_enabled": aligned_metrics_enabled,
        # The count-in shift is read off the annotation, so `naive_pred` never applies it.
        "shift_audio": shift_audio and method != "naive_pred",
        "fret_prior_json": "" if fret_prior_path is None else str(fret_prior_path),
        "fallback_fret_prior_json": "" if fallback_fret_prior_path is None else str(fallback_fret_prior_path),
        "note_metrics_use_fret_prior": fret_prior_path is not None,
        "chunking_policy": CHUNKING_POLICIES[method],
        "full_song_window_seconds": "" if method == "chunks" else full_song_window_seconds,
        "scoring": "measure_stripped",
        "elapsed_seconds": round(float(result["elapsed_seconds"]), 4),
    }
    for metric_name, metric_value in result["metrics"].items():
        row[metric_name] = "" if metric_value is None else metric_value
    return row


def write_results_csv(path: Path, rows: Sequence[Dict[str, Any]]) -> None:
    if not rows:
        raise ValueError("No evaluation rows were produced; refusing to write an empty results CSV.")
    fieldnames = list(dict.fromkeys(key for row in rows for key in row))
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, restval="")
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
    checkpoint_names = validate_optional_names(args.checkpoint_names, checkpoint_paths, "--checkpoint_names")
    tokenizer_dirs = validate_optional_overrides(args.tokenizer_dirs, checkpoint_paths, "--tokenizer_dirs")
    feature_extractor_dirs = validate_optional_overrides(
        args.feature_extractor_dirs, checkpoint_paths, "--feature_extractor_dirs"
    )
    manifest_resources = resolve_manifest_resources(
        manifest_paths=manifest_paths,
        manifest_names=manifest_names,
    )
    checkpoint_resources = resolve_checkpoint_resources(
        checkpoint_paths=checkpoint_paths,
        checkpoint_names=checkpoint_names,
        tokenizer_dirs=tokenizer_dirs,
        feature_extractor_dirs=feature_extractor_dirs,
    )
    fx_filter_manifest_names = list(args.fx_filter_manifest_names or [])
    shift_audio_manifest_names = list(args.shift_audio_manifest_names or [])
    fx_ignore_token_list_path = (
        Path(args.fx_ignore_token_list_path).expanduser().resolve() if args.fx_ignore_token_list_path else None
    )
    ignored_fx_tokens = load_ignored_fx_tokens(fx_ignore_token_list_path) if fx_filter_manifest_names else []
    fret_prior_path = Path(args.fret_prior_json).expanduser().resolve() if args.fret_prior_json else None
    fallback_fret_prior_path = (
        Path(args.fallback_fret_prior_json).expanduser().resolve() if args.fallback_fret_prior_json else None
    )
    if fallback_fret_prior_path is not None and fret_prior_path is None:
        raise ValueError("--fallback_fret_prior_json requires --fret_prior_json.")
    fret_prior = load_fret_prior_argmax(fret_prior_path) if fret_prior_path is not None else None
    fallback_fret_prior = (
        load_fret_prior_argmax(fallback_fret_prior_path) if fallback_fret_prior_path is not None else None
    )

    output_csv = Path(args.output_csv).expanduser().resolve()
    export_examples_dir = Path(args.export_examples_dir).expanduser().resolve() if args.export_examples_dir else None
    aggregate_rows: List[Dict[str, Any]] = []

    methods = list(dict.fromkeys(args.methods))
    full_song_window_seconds = (
        float(args.full_song_window_seconds) if args.full_song_window_seconds else float(args.max_audio_seconds)
    )

    for checkpoint_resource in checkpoint_resources:
        model_bundle = load_eval_model_bundle(
            checkpoint_path=checkpoint_resource["checkpoint_path"],
            tokenizer_dir=checkpoint_resource["tokenizer_dir"],
            feature_extractor_dir=checkpoint_resource["feature_extractor_dir"],
            generation_max_length=args.generation_max_length,
            device_arg=args.device,
        )
        tokenizer = model_bundle[1]
        for manifest_resource in manifest_resources:
            manifest_path = manifest_resource["manifest_path"]
            manifest_uses_fx_filter = manifest_matches_selectors(manifest_resource, fx_filter_manifest_names)
            manifest_uses_shift_audio = manifest_matches_selectors(manifest_resource, shift_audio_manifest_names)
            print(
                f"Evaluating checkpoint '{checkpoint_resource['checkpoint_path']}' "
                f"on manifest '{manifest_path}' split '{args.test_split}' "
                f"(shift_audio={manifest_uses_shift_audio})"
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
                eval_hop_seconds=args.max_audio_seconds,
                shift_audio=manifest_uses_shift_audio,
            )
            metric_kwargs = {
                "note_time_tolerance_ms": args.note_time_tolerance_ms,
                "note_tick_tolerance": args.note_tick_tolerance,
                "aligned_note_duration_tick_tolerance": args.aligned_note_duration_tick_tolerance,
                "aligned_note_matcher": args.aligned_note_matcher,
                "aligned_failure_policy": args.aligned_failure_policy,
                "disable_aligned_metrics": args.disable_aligned_metrics,
                "ignored_fx_tokens": ignored_fx_tokens if manifest_uses_fx_filter else None,
                "fret_prior": fret_prior,
                "fallback_fret_prior": fallback_fret_prior,
            }
            for method in methods:
                print(f"Running method '{method}'")
                if method == "chunks":
                    result = evaluate_checkpoint_on_dataset(
                        checkpoint_resources=checkpoint_resource,
                        manifest_resources=manifest_resource,
                        dataset=dataset,
                        model_bundle=model_bundle,
                        target_sample_rate=args.target_sample_rate,
                        generation_max_length=args.generation_max_length,
                        per_device_eval_batch_size=args.per_device_eval_batch_size,
                        dataloader_num_workers=args.dataloader_num_workers,
                        metric_kwargs=metric_kwargs,
                        export_examples_dir=export_examples_dir,
                    )
                else:
                    result = evaluate_checkpoint_full_song(
                        method=method,
                        dataset=dataset,
                        model_bundle=model_bundle,
                        target_sample_rate=args.target_sample_rate,
                        generation_max_length=args.generation_max_length,
                        per_device_eval_batch_size=args.per_device_eval_batch_size,
                        dataloader_num_workers=args.dataloader_num_workers,
                        window_seconds=full_song_window_seconds,
                        shift_audio=manifest_uses_shift_audio,
                        metric_kwargs=metric_kwargs,
                    )
                aggregate_rows.append(
                    build_result_row(
                        manifest_resources=manifest_resource,
                        checkpoint_resources=checkpoint_resource,
                        test_split=args.test_split,
                        generation_max_length=args.generation_max_length,
                        aligned_note_matcher=args.aligned_note_matcher,
                        shift_audio=manifest_uses_shift_audio,
                        fret_prior_path=fret_prior_path,
                        fallback_fret_prior_path=fallback_fret_prior_path,
                        result=result,
                        method=method,
                        full_song_window_seconds=full_song_window_seconds,
                        aligned_metrics_enabled=not args.disable_aligned_metrics,
                    )
                )

    write_results_csv(output_csv, aggregate_rows)
    print(f"Wrote evaluation results to {output_csv}")


if __name__ == "__main__":
    main()
