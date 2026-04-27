#!/usr/bin/env python3
"""Calculate pitch-conditioned string/fret priors from an Audio2Tab manifest."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, DefaultDict, Dict, List, Sequence, Tuple


REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
DADAGP_PACKAGE_SRC = REPO_ROOT.parent / "dadaGP-tools" / "package" / "src"
DADAGP_TOOLS_ROOT = REPO_ROOT.parent / "dadaGP-tools"

for candidate in (SRC_DIR, DADAGP_PACKAGE_SRC, DADAGP_TOOLS_ROOT):
    candidate_str = str(candidate)
    if candidate.exists() and candidate_str not in sys.path:
        sys.path.insert(0, candidate_str)

from train import is_note_token, normalize_dadagp_song, parse_note_token, read_manifest_csv


STANDARD_GUITAR_STRING_PITCHS = {
    1: 64,
    2: 59,
    3: 55,
    4: 50,
    5: 45,
    6: 40,
}
MAX_ERROR_EXAMPLES = 20


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Build a pitch-conditioned DadaGP string/fret prior from an Audio2Tab manifest. "
            "The output JSON contains both an argmax lookup table and full token probabilities."
        )
    )
    parser.add_argument(
        "--manifest_csv",
        type=str,
        required=True,
        help="Manifest CSV with sample_id, dataset_name, split, tab_path, and audio_path columns.",
    )
    parser.add_argument(
        "--output_json",
        type=str,
        required=True,
        help="Path to write the combined argmax/probability prior JSON.",
    )
    parser.add_argument(
        "--splits",
        nargs="+",
        default=["train"],
        help="One or more manifest split labels to count. Defaults to train.",
    )
    parser.add_argument(
        "--max_files",
        type=int,
        default=None,
        help="Optional maximum number of selected manifest rows to process for quick debugging.",
    )
    parser.add_argument(
        "--skip_errors",
        action="store_true",
        help="Continue past unreadable/unsupported tabs and report them in metadata.",
    )
    return parser.parse_args()


def compute_note_pitch(string_value: int, fret_value: int) -> int:
    if string_value not in STANDARD_GUITAR_STRING_PITCHS:
        raise ValueError(f"Unsupported string number for pitch calculation: {string_value}")
    return STANDARD_GUITAR_STRING_PITCHS[string_value] + fret_value


def note_token_sort_key(token: str) -> Tuple[int, int, str]:
    string_value, fret_value = parse_note_token(token)
    return string_value, fret_value, token


def argmax_token(counter: Counter[str]) -> str:
    return sorted(counter.items(), key=lambda item: (-item[1], *note_token_sort_key(item[0])))[0][0]


def sorted_count_items(counter: Counter[str]) -> List[Tuple[str, int]]:
    return sorted(counter.items(), key=lambda item: (-item[1], *note_token_sort_key(item[0])))


def select_rows(rows: Sequence[Dict[str, str]], splits: Sequence[str], max_files: int | None) -> List[Dict[str, str]]:
    split_set = {split.strip() for split in splits if split.strip()}
    if not split_set:
        raise ValueError("--splits must contain at least one non-empty split label.")

    selected = [row for row in rows if str(row.get("split", "")).strip() in split_set]
    if max_files is not None:
        if max_files < 1:
            raise ValueError("--max_files must be >= 1 when provided.")
        selected = selected[:max_files]
    return selected


def normalize_split_args(splits: Sequence[str]) -> List[str]:
    normalized = [split.strip() for split in splits if split.strip()]
    if not normalized:
        raise ValueError("--splits must contain at least one non-empty split label.")
    return normalized


def count_notes_for_row(
    row: Dict[str, str],
    counts_by_pitch: DefaultDict[int, Counter[str]],
    unsupported_note_examples: List[Dict[str, Any]],
) -> Tuple[int, int]:
    song = normalize_dadagp_song(row)
    counted_notes = 0
    unsupported_notes = 0

    for token in song.body_tokens:
        if not is_note_token(token):
            continue

        string_value, fret_value = parse_note_token(token)
        try:
            pitch_value = compute_note_pitch(string_value, fret_value)
        except ValueError as exc:
            unsupported_notes += 1
            if len(unsupported_note_examples) < MAX_ERROR_EXAMPLES:
                unsupported_note_examples.append(
                    {
                        "sample_id": row.get("sample_id", ""),
                        "tab_path": row.get("tab_path", ""),
                        "token": token,
                        "error": str(exc),
                    }
                )
            continue

        counts_by_pitch[pitch_value][token] += 1
        counted_notes += 1

    return counted_notes, unsupported_notes


def build_prior_payload(
    manifest_path: Path,
    rows: Sequence[Dict[str, str]],
    selected_rows: Sequence[Dict[str, str]],
    splits: Sequence[str],
    counts_by_pitch: DefaultDict[int, Counter[str]],
    total_counted_notes: int,
    skipped_files: Sequence[Dict[str, str]],
    unsupported_note_examples: Sequence[Dict[str, Any]],
    unsupported_note_count: int,
) -> Dict[str, Any]:
    argmax_prior: Dict[str, str] = {}
    probability_prior: Dict[str, List[Dict[str, Any]]] = {}
    raw_counts_by_pitch: Dict[str, Dict[str, int]] = {}

    for pitch_value in sorted(counts_by_pitch):
        pitch_key = str(pitch_value)
        token_counts = counts_by_pitch[pitch_value]
        pitch_total = sum(token_counts.values())

        argmax_prior[pitch_key] = argmax_token(token_counts)
        probability_prior[pitch_key] = [
            {
                "token": token,
                "count": count,
                "probability": count / pitch_total,
            }
            for token, count in sorted_count_items(token_counts)
        ]
        raw_counts_by_pitch[pitch_key] = {
            token: count for token, count in sorted_count_items(token_counts)
        }

    return {
        "metadata": {
            "manifest_csv": str(manifest_path),
            "selected_splits": list(splits),
            "total_manifest_rows": len(rows),
            "selected_rows": len(selected_rows),
            "processed_files": len(selected_rows) - len(skipped_files),
            "skipped_files": list(skipped_files),
            "skipped_file_count": len(skipped_files),
            "total_counted_notes": total_counted_notes,
            "unsupported_note_count": unsupported_note_count,
            "unsupported_note_examples": list(unsupported_note_examples),
            "generated_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        },
        "argmax_prior": argmax_prior,
        "probability_prior": probability_prior,
        "counts_by_pitch": raw_counts_by_pitch,
    }


def main() -> None:
    args = parse_args()
    manifest_path = Path(args.manifest_csv).expanduser().resolve()
    output_path = Path(args.output_json).expanduser().resolve()
    selected_splits = normalize_split_args(args.splits)

    rows = read_manifest_csv(manifest_path)
    selected_rows = select_rows(rows, selected_splits, args.max_files)
    if not selected_rows:
        available_splits = sorted({str(row.get("split", "")).strip() for row in rows})
        raise ValueError(
            f"No manifest rows matched split(s) {selected_splits}. Available splits: {available_splits}"
        )

    counts_by_pitch: DefaultDict[int, Counter[str]] = defaultdict(Counter)
    skipped_files: List[Dict[str, str]] = []
    unsupported_note_examples: List[Dict[str, Any]] = []
    total_counted_notes = 0
    unsupported_note_count = 0

    for row_index, row in enumerate(selected_rows, start=1):
        try:
            counted_notes, unsupported_notes = count_notes_for_row(row, counts_by_pitch, unsupported_note_examples)
            total_counted_notes += counted_notes
            unsupported_note_count += unsupported_notes
        except Exception as exc:
            if not args.skip_errors:
                sample_id = row.get("sample_id", f"row_{row_index}")
                raise RuntimeError(
                    f"Failed to process manifest row {row_index} ({sample_id}, tab_path={row.get('tab_path', '')}). "
                    "Rerun with --skip_errors to continue past bad files."
                ) from exc

            skipped_files.append(
                {
                    "row_index": str(row_index),
                    "sample_id": row.get("sample_id", ""),
                    "tab_path": row.get("tab_path", ""),
                    "error": str(exc),
                }
            )

    if not counts_by_pitch:
        skipped_summary = ""
        if skipped_files:
            first_error = skipped_files[0].get("error", "")
            skipped_summary = f" Skipped {len(skipped_files)} file(s); first error: {first_error}"
        raise ValueError(
            "No convertible note tokens were counted from the selected manifest rows." + skipped_summary
        )

    payload = build_prior_payload(
        manifest_path=manifest_path,
        rows=rows,
        selected_rows=selected_rows,
        splits=selected_splits,
        counts_by_pitch=counts_by_pitch,
        total_counted_notes=total_counted_notes,
        skipped_files=skipped_files,
        unsupported_note_examples=unsupported_note_examples,
        unsupported_note_count=unsupported_note_count,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")

    print(
        f"Wrote fret prior for {len(payload['argmax_prior'])} pitches "
        f"from {total_counted_notes} notes to {output_path}"
    )


if __name__ == "__main__":
    main()
