#!/usr/bin/env python3

import argparse
import csv
import hashlib
import importlib
import math
import sys
import wave
from collections import Counter
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple


DEFAULT_INPUT_MANIFEST = Path("/data/home/acw644/Audio2Tab/goat_manifest.csv")
DEFAULT_OUTPUT_MANIFEST = Path("/data/home/acw644/Audio2Tab/goat_manifest_withval.csv")
DADAGP_PACKAGE_ROOT = Path("/data/home/acw644/dadaGP-tools/package/src")
SPLIT_ORDER = ("train", "validation", "test")
LENGTH_WEIGHT = 100.0
TOKEN_WEIGHT = 5.0
COUNT_WEIGHT = 1.0
EPSILON = 1e-12


@dataclass
class ItemRecord:
    item_id: str
    sample_id: str
    dataset_name: str
    audio_path: Path
    tab_path: str
    duration_seconds: float
    token_counts: Counter = field(default_factory=Counter)
    has_token_stats: bool = False
    token_total: int = 0
    original_row: Dict[str, str] = field(default_factory=dict)


@dataclass
class SplitState:
    name: str
    target_count: int
    target_duration: float
    items: List[ItemRecord] = field(default_factory=list)
    duration_seconds: float = 0.0
    token_counts: Counter = field(default_factory=Counter)
    token_total: int = 0

    def add(self, item: ItemRecord) -> None:
        self.items.append(item)
        self.duration_seconds += item.duration_seconds
        if item.has_token_stats:
            self.token_counts.update(item.token_counts)
            self.token_total += item.token_total

    @property
    def remaining_capacity(self) -> int:
        return self.target_count - len(self.items)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create deterministic GOAT train/validation/test splits."
    )
    parser.add_argument("--input-manifest", type=Path, default=DEFAULT_INPUT_MANIFEST)
    parser.add_argument("--output-manifest", type=Path, default=DEFAULT_OUTPUT_MANIFEST)
    parser.add_argument("--train-ratio", type=float, default=0.9)
    parser.add_argument("--val-ratio", type=float, default=0.05)
    parser.add_argument("--test-ratio", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--token-report-path", type=Path, default=None)
    return parser.parse_args()


def validate_ratios(train_ratio: float, val_ratio: float, test_ratio: float) -> Tuple[float, float, float]:
    ratios = (train_ratio, val_ratio, test_ratio)
    if any(r < 0 for r in ratios):
        raise ValueError("Split ratios must be non-negative.")
    total = sum(ratios)
    if total <= 0:
        raise ValueError("At least one split ratio must be positive.")
    return tuple(r / total for r in ratios)


def read_duration_seconds(audio_path: Path) -> float:
    try:
        with wave.open(str(audio_path), "rb") as wav_file:
            frame_rate = wav_file.getframerate()
            if frame_rate <= 0:
                raise ValueError(f"Invalid frame rate in {audio_path}")
            return wav_file.getnframes() / frame_rate
    except wave.Error as exc:
        raise ValueError(f"Failed to read WAV header from {audio_path}: {exc}") from exc


def read_token_counts(txt_path: Path) -> Tuple[Counter, bool]:
    if not txt_path.exists():
        return Counter(), False

    counts: Counter = Counter()
    with txt_path.open("r", encoding="utf-8", errors="ignore") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if line.startswith("nfx:") or line.startswith("bfx:"):
                counts[line] += 1
    return counts, True


def count_effect_tokens(tokens: Iterable[str]) -> Counter:
    counts: Counter = Counter()
    for token in tokens:
        if token.startswith("nfx:") or token.startswith("bfx:"):
            counts[token] += 1
    return counts


@lru_cache(maxsize=1)
def load_dadagp_module():
    if str(DADAGP_PACKAGE_ROOT) not in sys.path:
        sys.path.insert(0, str(DADAGP_PACKAGE_ROOT))
    return importlib.import_module("dadaGP")


def read_token_counts_from_gp(tab_path: Path, sample_id: str, txt_path: Path) -> Tuple[Counter, bool]:
    if not tab_path.exists():
        raise FileNotFoundError(
            f"Token fallback failed for sample {sample_id}: missing token file {txt_path} "
            f"and missing GP file {tab_path}"
        )

    try:
        dada_gp = load_dadagp_module()
    except ModuleNotFoundError as exc:
        if exc.name == "guitarpro":
            raise RuntimeError(
                f"Token fallback failed for sample {sample_id}: missing token file {txt_path} "
                f"and dadaGP-tools could not import its 'guitarpro' dependency while loading {tab_path}. "
                "Install the PyGuitarPro package required by dadaGP-tools."
            ) from exc
        raise RuntimeError(
            f"Token fallback failed for sample {sample_id}: missing token file {txt_path} "
            f"and could not import dadaGP-tools for {tab_path}: {exc}"
        ) from exc
    except Exception as exc:
        raise RuntimeError(
            f"Token fallback failed for sample {sample_id}: missing token file {txt_path} "
            f"and could not initialize dadaGP-tools for {tab_path}: {exc}"
        ) from exc

    try:
        song = dada_gp.gp.parse(str(tab_path))
        tokens = dada_gp.guitarpro2tokens(song, "unknown", roundTempo=True, verbose=False)
    except Exception as exc:
        raise RuntimeError(
            f"Token fallback failed for sample {sample_id}: missing token file {txt_path} "
            f"and could not parse GP file {tab_path}: {exc}"
        ) from exc

    return count_effect_tokens(tokens), True


def load_token_counts(audio_path: Path, tab_path: Path, sample_id: str) -> Tuple[Counter, bool]:
    txt_path = audio_path.with_suffix(".txt")
    token_counts, has_token_stats = read_token_counts(txt_path)
    if has_token_stats:
        return token_counts, True
    return read_token_counts_from_gp(tab_path, sample_id, txt_path)


def load_manifest_rows(manifest_path: Path) -> Tuple[List[Dict[str, str]], List[str]]:
    with manifest_path.open("r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError(f"Manifest has no header: {manifest_path}")
        rows = list(reader)
        return rows, list(reader.fieldnames)


def item_id_from_sample_id(sample_id: str) -> str:
    parts = sample_id.split("/")
    if len(parts) < 2:
        raise ValueError(f"Unexpected sample_id format: {sample_id}")
    return parts[1]


def load_items(rows: Sequence[Dict[str, str]]) -> Tuple[List[ItemRecord], int]:
    items: List[ItemRecord] = []
    missing_token_stats = 0

    for row in rows:
        audio_path = Path(row["audio_path"])
        if not audio_path.exists():
            raise FileNotFoundError(f"Missing audio file referenced by manifest: {audio_path}")

        item_id = item_id_from_sample_id(row["sample_id"])
        tab_path = Path(row["tab_path"])
        token_counts, has_token_stats = load_token_counts(audio_path, tab_path, row["sample_id"])
        if not has_token_stats:
            missing_token_stats += 1

        duration_seconds = read_duration_seconds(audio_path)
        items.append(
            ItemRecord(
                item_id=item_id,
                sample_id=row["sample_id"],
                dataset_name=row["dataset_name"],
                audio_path=audio_path,
                tab_path=str(tab_path),
                duration_seconds=duration_seconds,
                token_counts=token_counts,
                has_token_stats=has_token_stats,
                token_total=sum(token_counts.values()),
                original_row=dict(row),
            )
        )

    return items, missing_token_stats


def largest_remainder_targets(total_items: int, ratios: Sequence[float]) -> Dict[str, int]:
    raw_targets = [total_items * ratio for ratio in ratios]
    floors = [math.floor(value) for value in raw_targets]
    remainder = total_items - sum(floors)

    ranked_indices = sorted(
        range(len(raw_targets)),
        key=lambda index: (-1.0 * (raw_targets[index] - floors[index]), index),
    )
    for index in ranked_indices[:remainder]:
        floors[index] += 1

    return {split: floors[idx] for idx, split in enumerate(SPLIT_ORDER)}


def stable_seed_noise(seed: int, item_id: str, split_name: str) -> float:
    digest = hashlib.sha256(f"{seed}:{item_id}:{split_name}".encode("utf-8")).hexdigest()
    return int(digest[:12], 16) / float(16 ** 12)


def normalized_counter(counter: Counter) -> Dict[str, float]:
    total = sum(counter.values())
    if total <= 0:
        return {}
    return {key: value / total for key, value in counter.items()}


def format_duration(duration_seconds: float) -> str:
    total_seconds = int(round(duration_seconds))
    hours, remainder = divmod(total_seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


def token_distribution_distance(counter: Counter, total_count: int, target_distribution: Dict[str, float]) -> float:
    if total_count <= 0 or not target_distribution:
        return 0.0

    score = 0.0
    for token, target_prob in target_distribution.items():
        observed_prob = counter.get(token, 0) / total_count
        score += abs(observed_prob - target_prob)
    return score


def sort_items_for_assignment(items: Sequence[ItemRecord]) -> List[ItemRecord]:
    return sorted(
        items,
        key=lambda item: (-item.duration_seconds, -item.token_total, item.item_id),
    )


def choose_split(
    item: ItemRecord,
    split_states: Dict[str, SplitState],
    global_token_distribution: Dict[str, float],
    seed: int,
) -> str:
    best_split = None
    best_score = None

    for split_name in SPLIT_ORDER:
        state = split_states[split_name]
        if state.remaining_capacity <= 0:
            continue

        next_duration = state.duration_seconds + item.duration_seconds
        duration_error = abs(next_duration - state.target_duration)
        duration_score = duration_error / max(state.target_duration, EPSILON)

        next_count = len(state.items) + 1
        count_pressure = next_count / max(state.target_count, 1)

        if item.has_token_stats:
            candidate_tokens = state.token_counts + item.token_counts
            candidate_total = state.token_total + item.token_total
        else:
            candidate_tokens = state.token_counts
            candidate_total = state.token_total
        token_score = token_distribution_distance(
            candidate_tokens,
            candidate_total,
            global_token_distribution,
        )

        score = (
            LENGTH_WEIGHT * duration_score
            + TOKEN_WEIGHT * token_score
            + COUNT_WEIGHT * count_pressure
            + stable_seed_noise(seed, item.item_id, split_name) * 1e-6
        )

        candidate = (score, split_name)
        if best_score is None or candidate < best_score:
            best_score = candidate
            best_split = split_name

    if best_split is None:
        raise RuntimeError(f"No available split capacity for item {item.item_id}")
    return best_split


def split_objective(
    split_states: Dict[str, SplitState],
    target_durations: Dict[str, float],
    global_token_distribution: Dict[str, float],
) -> float:
    score = 0.0
    for split_name in SPLIT_ORDER:
        state = split_states[split_name]
        duration_score = abs(state.duration_seconds - target_durations[split_name]) / max(
            target_durations[split_name], EPSILON
        )
        token_score = token_distribution_distance(
            state.token_counts,
            state.token_total,
            global_token_distribution,
        )
        score += LENGTH_WEIGHT * duration_score + TOKEN_WEIGHT * token_score
    return score


def build_split_state(
    assignments: Dict[str, str],
    items_by_sample_id: Dict[str, ItemRecord],
    target_counts: Dict[str, int],
    target_durations: Dict[str, float],
) -> Dict[str, SplitState]:
    split_states = {
        split: SplitState(
            name=split,
            target_count=target_counts[split],
            target_duration=target_durations[split],
        )
        for split in SPLIT_ORDER
    }
    for sample_id, split_name in assignments.items():
        split_states[split_name].add(items_by_sample_id[sample_id])
    return split_states


def refine_assignments(
    assignments: Dict[str, str],
    items: Sequence[ItemRecord],
    target_counts: Dict[str, int],
    target_durations: Dict[str, float],
    global_token_distribution: Dict[str, float],
) -> Dict[str, str]:
    items_by_sample_id = {item.sample_id: item for item in items}
    split_states = build_split_state(assignments, items_by_sample_id, target_counts, target_durations)
    current_score = split_objective(split_states, target_durations, global_token_distribution)

    improved = True
    while improved:
        improved = False
        best_swap = None
        best_score = current_score

        for left_index, left_name in enumerate(SPLIT_ORDER):
            left_items = sorted(split_states[left_name].items, key=lambda item: item.item_id)
            for right_name in SPLIT_ORDER[left_index + 1 :]:
                right_items = sorted(split_states[right_name].items, key=lambda item: item.item_id)
                for left_item in left_items:
                    for right_item in right_items:
                        trial_assignments = dict(assignments)
                        trial_assignments[left_item.sample_id] = right_name
                        trial_assignments[right_item.sample_id] = left_name
                        trial_states = build_split_state(
                            trial_assignments,
                            items_by_sample_id,
                            target_counts,
                            target_durations,
                        )
                        trial_score = split_objective(
                            trial_states,
                            target_durations,
                            global_token_distribution,
                        )
                        if trial_score + 1e-9 < best_score:
                            best_score = trial_score
                            best_swap = (left_item.sample_id, right_item.sample_id, trial_assignments, trial_states)

        if best_swap is not None:
            _, _, assignments, split_states = best_swap
            current_score = best_score
            improved = True

    return assignments


def assign_items(
    items: Sequence[ItemRecord],
    ratios: Sequence[float],
    seed: int,
) -> Tuple[Dict[str, str], Dict[str, SplitState], Dict[str, int], Dict[str, float]]:
    target_counts = largest_remainder_targets(len(items), ratios)
    total_duration = sum(item.duration_seconds for item in items)
    target_durations = {
        split: ratio * total_duration for split, ratio in zip(SPLIT_ORDER, ratios)
    }
    global_token_distribution = normalized_counter(
        sum((item.token_counts for item in items if item.has_token_stats), Counter())
    )

    split_states = build_split_state({}, {}, target_counts, target_durations)

    assignments: Dict[str, str] = {}
    for item in sort_items_for_assignment(items):
        split_name = choose_split(item, split_states, global_token_distribution, seed)
        split_states[split_name].add(item)
        assignments[item.sample_id] = split_name

    assignments = refine_assignments(
        assignments=assignments,
        items=items,
        target_counts=target_counts,
        target_durations=target_durations,
        global_token_distribution=global_token_distribution,
    )
    items_by_sample_id = {item.sample_id: item for item in items}
    split_states = build_split_state(assignments, items_by_sample_id, target_counts, target_durations)

    return assignments, split_states, target_counts, target_durations


def default_token_report_path(output_manifest: Path) -> Path:
    return output_manifest.with_name(f"{output_manifest.stem}_token_report.csv")


def iter_token_rows(split_states: Dict[str, SplitState]) -> Iterable[Dict[str, str]]:
    for split_name in SPLIT_ORDER:
        state = split_states[split_name]
        split_token_total = sum(state.token_counts.values())
        type_totals = {
            "nfx": sum(count for token, count in state.token_counts.items() if token.startswith("nfx:")),
            "bfx": sum(count for token, count in state.token_counts.items() if token.startswith("bfx:")),
        }

        for token in sorted(state.token_counts):
            count = state.token_counts[token]
            token_type = token.split(":", 1)[0]
            type_total = type_totals[token_type]
            yield {
                "row_type": "token",
                "split": split_name,
                "duration_seconds": "",
                "duration_hms": "",
                "split_item_count": str(len(state.items)),
                "token_type": token_type,
                "token": token,
                "count": str(count),
                "share_within_split_token_total": f"{count / split_token_total:.10f}" if split_token_total else "0.0000000000",
                "share_within_token_type_total": f"{count / type_total:.10f}" if type_total else "0.0000000000",
            }


def write_token_report(
    split_states: Dict[str, SplitState],
    token_report_path: Path,
) -> None:
    fieldnames = [
        "row_type",
        "split",
        "duration_seconds",
        "duration_hms",
        "split_item_count",
        "token_type",
        "token",
        "count",
        "share_within_split_token_total",
        "share_within_token_type_total",
    ]
    token_report_path.parent.mkdir(parents=True, exist_ok=True)
    with token_report_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for split_name in SPLIT_ORDER:
            state = split_states[split_name]
            writer.writerow(
                {
                    "row_type": "split_summary",
                    "split": split_name,
                    "duration_seconds": f"{state.duration_seconds:.6f}",
                    "duration_hms": format_duration(state.duration_seconds),
                    "split_item_count": str(len(state.items)),
                    "token_type": "",
                    "token": "",
                    "count": str(sum(state.token_counts.values())),
                    "share_within_split_token_total": "1.0000000000" if state.token_total else "0.0000000000",
                    "share_within_token_type_total": "",
                }
            )
        for row in iter_token_rows(split_states):
            writer.writerow(row)


def summarize_top_tokens(token_counts: Counter, prefix: str, top_k: int = 5) -> str:
    filtered = [(token, count) for token, count in token_counts.items() if token.startswith(prefix)]
    filtered.sort(key=lambda entry: (-entry[1], entry[0]))
    if not filtered:
        return "none"
    type_total = sum(count for _, count in filtered)
    parts = []
    for token, count in filtered[:top_k]:
        share = count / type_total if type_total else 0.0
        parts.append(f"{token}={count} ({share:.1%})")
    return ", ".join(parts)


def write_manifest(
    rows: Sequence[Dict[str, str]],
    fieldnames: Sequence[str],
    assignments: Dict[str, str],
    output_path: Path,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            updated_row = dict(row)
            updated_row["split"] = assignments[row["sample_id"]]
            writer.writerow(updated_row)


def print_summary(
    split_states: Dict[str, SplitState],
    target_counts: Dict[str, int],
    target_durations: Dict[str, float],
    missing_token_stats: int,
    token_report_path: Path,
) -> None:
    print("Split summary:")
    for split_name in SPLIT_ORDER:
        state = split_states[split_name]
        observed_nfx = sum(count for token, count in state.token_counts.items() if token.startswith("nfx:"))
        observed_bfx = sum(count for token, count in state.token_counts.items() if token.startswith("bfx:"))
        print(
            f"  {split_name}: "
            f"items={len(state.items)}/{target_counts[split_name]}, "
            f"duration={state.duration_seconds:.2f}s ({format_duration(state.duration_seconds)})"
            f"/{target_durations[split_name]:.2f}s ({format_duration(target_durations[split_name])}), "
            f"nfx={observed_nfx}, "
            f"bfx={observed_bfx}"
        )
        print(f"    top nfx: {summarize_top_tokens(state.token_counts, 'nfx:')}")
        print(f"    top bfx: {summarize_top_tokens(state.token_counts, 'bfx:')}")

    if missing_token_stats:
        print(f"Items missing token stats: {missing_token_stats}")
    else:
        print("Items missing token stats: 0")
    print(f"Token report written to {token_report_path}")


def main() -> int:
    args = parse_args()
    ratios = validate_ratios(args.train_ratio, args.val_ratio, args.test_ratio)

    rows, fieldnames = load_manifest_rows(args.input_manifest)
    required_columns = ["sample_id", "dataset_name", "audio_path", "tab_path", "split"]
    if fieldnames != required_columns:
        raise ValueError(
            f"Manifest schema mismatch. Expected {required_columns}, found {fieldnames}"
        )

    items, missing_token_stats = load_items(rows)
    assignments, split_states, target_counts, target_durations = assign_items(
        items=items,
        ratios=ratios,
        seed=args.seed,
    )
    token_report_path = args.token_report_path or default_token_report_path(args.output_manifest)
    write_manifest(rows, fieldnames, assignments, args.output_manifest)
    write_token_report(split_states, token_report_path)
    print_summary(split_states, target_counts, target_durations, missing_token_stats, token_report_path)
    print(f"Wrote manifest to {args.output_manifest}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:  # pragma: no cover
        print(f"Error: {exc}", file=sys.stderr)
        raise
