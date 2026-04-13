import argparse
import csv
import hashlib
import json
import random
import sys
import wave
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple


REMOVED_HEADER_PREFIXES = ("artist:", "genre:")
GLOBAL_HEADER_PREFIXES = ("downtune:", "tempo:", "start")
TEMPO_CHANGE_MARKER = ":tempo_change:"
WAIT_PREFIX = "wait:"
MIN_VALID_STRING = 1
MAX_VALID_STRING = 6
MIN_VALID_FRET = -2
MAX_VALID_FRET = 24
DEFAULT_TOKEN_LIST_PATH = Path(__file__).resolve().parents[1] / "notebooks" / "all_tokens_dadagp_normalized.json"
TECHNIQUE_CATEGORIES = ("hammer", "bend", "slide", "dead", "palm_mute")
TECHNIQUE_DISPLAY_NAMES = {
    "hammer": "hammers",
    "bend": "bends",
    "slide": "slides",
    "dead": "dead notes",
    "palm_mute": "palm mutes",
}
COUNT_WEIGHT = 0.05
DURATION_WEIGHT = 100.0
MISSING_CATEGORY_WEIGHT = 20.0
RARE_CATEGORY_WEIGHT = 5.0
EPSILON = 1e-12


@dataclass
class SongStats:
    song_id: str
    tab_path: str
    row_indices: List[int] = field(default_factory=list)
    sample_ids: List[str] = field(default_factory=list)
    duration_seconds: float = 0.0
    technique_counts: Counter = field(default_factory=Counter)
    technique_presence: Dict[str, bool] = field(default_factory=dict)


@dataclass
class FoldState:
    fold_id: int
    target_duration: float
    target_count: float
    songs: List[SongStats] = field(default_factory=list)
    duration_seconds: float = 0.0
    row_count: int = 0
    technique_counts: Counter = field(default_factory=Counter)
    technique_song_counts: Counter = field(default_factory=Counter)

    def add_song(self, song: SongStats) -> None:
        self.songs.append(song)
        self.duration_seconds += song.duration_seconds
        self.row_count += len(song.row_indices)
        self.technique_counts.update(song.technique_counts)
        for category, present in song.technique_presence.items():
            if present:
                self.technique_song_counts[category] += 1

    @property
    def song_count(self) -> int:
        return len(self.songs)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create k-fold manifest assignments for Audio2Tab cross validation."
    )
    parser.add_argument("--manifest_csv", type=str, required=True, help="Input manifest CSV.")
    parser.add_argument("--k", type=int, required=True, help="Number of folds to create.")
    parser.add_argument(
        "--output_csv",
        type=str,
        default=None,
        help="Optional output CSV path. Defaults to {manifest_stem}_with{k}folds.csv.",
    )
    parser.add_argument(
        "--token_list_path",
        type=str,
        default=str(DEFAULT_TOKEN_LIST_PATH),
        help="JSON token inventory used to validate expected technique tokens.",
    )
    parser.add_argument("--seed", type=int, default=0, help="Deterministic seed used for tie-breaking.")
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Print per-song processing diagnostics while loading manifest rows.",
    )
    return parser.parse_args()


def read_manifest_csv(path: Path) -> Tuple[List[Dict[str, str]], List[str]]:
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
    return rows, list(reader.fieldnames or [])


def default_output_path(manifest_path: Path, k: int) -> Path:
    return manifest_path.with_name(f"{manifest_path.stem}_with{k}folds.csv")


def load_known_tokens(path: Path) -> List[str]:
    with path.open("r", encoding="utf-8") as handle:
        tokens = json.load(handle)
    if not isinstance(tokens, list):
        raise ValueError(f"Token list at '{path}' must be a JSON list.")
    return [token for token in tokens if isinstance(token, str)]


def validate_technique_inventory(tokens: Sequence[str]) -> None:
    token_set = set(tokens)
    expected_exact_tokens = {"nfx:hammer", "nfx:dead", "nfx:palm_mute"}
    missing_exact = sorted(token for token in expected_exact_tokens if token not in token_set)
    if missing_exact:
        raise ValueError(
            "Token list is missing expected technique tokens: " + ", ".join(missing_exact)
        )

    if not any(token.startswith("nfx:bend:") for token in token_set):
        raise ValueError("Token list does not contain any nfx:bend:* tokens.")
    if not any(token.startswith("nfx:slide:") for token in token_set):
        raise ValueError("Token list does not contain any nfx:slide:* tokens.")


def load_dadagp_class() -> Any:
    candidate_paths = [
        Path(__file__).resolve().parents[2] / "dadaGP-tools" / "package" / "src",
        Path(__file__).resolve().parents[2] / "dadaGP-tools",
    ]
    for candidate in candidate_paths:
        candidate_str = str(candidate)
        if candidate.exists() and candidate_str not in sys.path:
            sys.path.insert(0, candidate_str)

    try:
        from dadaGP import DadaGP
    except ImportError as exc:
        raise RuntimeError(
            "Could not import dadaGP-tools. Make sure the dadaGP package and its PyGuitarPro dependency are "
            "installed in the runtime environment. Expected local source near "
            f"'{candidate_paths[0]}'. Original error: {exc}"
        ) from exc
    return DadaGP


def load_dadagp_tokens_from_path(tab_path: Path, dadagp_class: Optional[Any]) -> List[str]:
    suffix = tab_path.suffix.lower()
    if suffix == ".txt":
        return load_dadagp_tokens_from_text_file(tab_path)
    return load_dadagp_tokens_from_guitar_pro(tab_path, dadagp_class)


def load_dadagp_tokens_from_text_file(tab_path: Path) -> List[str]:
    raw_text = tab_path.read_text(encoding="utf-8")
    tokens = [token.strip() for token in raw_text.replace("\r", "\n").split() if token.strip()]
    if not tokens:
        raise ValueError(f"No DadaGP tokens found in text file '{tab_path}'.")
    return tokens


def load_dadagp_tokens_from_guitar_pro(tab_path: Path, dadagp_class: Optional[Any]) -> List[str]:
    if dadagp_class is None:
        raise RuntimeError(
            "A Guitar Pro file was encountered but dadaGP is unavailable. Install dadaGP and PyGuitarPro."
        )
    return list(dadagp_class(str(tab_path)).get_text_encoding())


def remove_artist_token(tokens: Sequence[str]) -> List[str]:
    if not tokens:
        raise ValueError("DadaGP token sequence is empty.")
    return list(tokens[1:])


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


def normalize_token(token: str) -> str:
    if is_note_token(token):
        return normalize_note_token(token)
    if is_rest_token(token):
        return "rest"
    return token


def validate_and_remove_downtune_token(tokens: Sequence[str]) -> List[str]:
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
    return filtered_tokens


def parse_repeat_count(token: str) -> int:
    try:
        return int(token.split("measure:repeat_close:", 1)[1])
    except (IndexError, ValueError) as exc:
        raise ValueError(f"Invalid repeat close token: '{token}'") from exc


def is_repeat_boundary(token: str) -> bool:
    return token == "new_measure" or token == "end"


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


def is_header_token(token: str) -> bool:
    if token in {"start", "end"}:
        return token == "start"
    return token.startswith(GLOBAL_HEADER_PREFIXES) or token.startswith(REMOVED_HEADER_PREFIXES)


def split_global_header(tokens: Sequence[str]) -> Tuple[List[str], List[str]]:
    header: List[str] = []
    body_start = 0
    for index, token in enumerate(tokens):
        if is_header_token(token):
            header.append(token)
            body_start = index + 1
        else:
            break
    return header, list(tokens[body_start:])


def parse_note_token(token: str) -> Tuple[int, int]:
    try:
        _, string_token, fret_token = token.split(":")
        return int(string_token[1:]), int(fret_token[1:])
    except (ValueError, IndexError) as exc:
        raise ValueError(f"Malformed normalized note token: '{token}'") from exc


def validate_note_token_ranges(tokens: Sequence[str]) -> None:
    for token in tokens:
        if not token.startswith("note:"):
            continue
        string_value, fret_value = parse_note_token(token)
        if not (MIN_VALID_STRING <= string_value <= MAX_VALID_STRING):
            raise ValueError(f"Unsupported string number in token '{token}'")
        if not (MIN_VALID_FRET <= fret_value <= MAX_VALID_FRET):
            raise ValueError(f"Unsupported fret number in token '{token}'")


def normalize_dadagp_tokens(raw_tokens: Sequence[str]) -> List[str]:
    tokens = remove_artist_token(raw_tokens)
    tokens = [normalize_token(token) for token in tokens]
    tokens = validate_and_remove_downtune_token(tokens)
    tokens = expand_repeat_tokens(tokens)
    global_header_tokens, body_tokens = split_global_header(tokens)
    filtered_header = [
        token for token in global_header_tokens if not any(token.startswith(prefix) for prefix in REMOVED_HEADER_PREFIXES)
    ]
    filtered_body = [token for token in body_tokens if not any(token.startswith(prefix) for prefix in REMOVED_HEADER_PREFIXES)]
    validate_note_token_ranges(filtered_header + filtered_body)
    return filtered_header + filtered_body


def load_audio_duration_seconds(audio_path: Path) -> float:
    if not audio_path.exists():
        raise FileNotFoundError(f"Audio path does not exist: '{audio_path}'")
    with wave.open(str(audio_path), "rb") as handle:
        frame_rate = handle.getframerate()
        if frame_rate <= 0:
            raise ValueError(f"Invalid sample rate for audio file '{audio_path}'")
        return handle.getnframes() / float(frame_rate)


def categorize_techniques(tokens: Sequence[str]) -> Counter:
    counts: Counter = Counter()
    for token in tokens:
        if token == "nfx:hammer":
            counts["hammer"] += 1
        elif token.startswith("nfx:bend:"):
            counts["bend"] += 1
        elif token.startswith("nfx:slide:"):
            counts["slide"] += 1
        elif token == "nfx:dead":
            counts["dead"] += 1
        elif token == "nfx:palm_mute":
            counts["palm_mute"] += 1
    return counts


def build_song_groups(
    rows: Sequence[Dict[str, str]],
    dadagp_class: Optional[Any],
    verbose: bool,
) -> List[SongStats]:
    grouped_rows: Dict[str, List[Tuple[int, Dict[str, str]]]] = defaultdict(list)
    for index, row in enumerate(rows):
        tab_path = str(Path(row["tab_path"]).expanduser().resolve())
        grouped_rows[tab_path].append((index, row))

    songs: List[SongStats] = []
    for tab_path, grouped in sorted(grouped_rows.items()):
        first_row = grouped[0][1]
        song = SongStats(
            song_id=tab_path,
            tab_path=tab_path,
            row_indices=[index for index, _ in grouped],
            sample_ids=[row["sample_id"] for _, row in grouped],
        )

        normalized_tokens = normalize_dadagp_tokens(
            load_dadagp_tokens_from_path(Path(tab_path), dadagp_class)
        )
        song.technique_counts = categorize_techniques(normalized_tokens)
        song.technique_presence = {category: song.technique_counts.get(category, 0) > 0 for category in TECHNIQUE_CATEGORIES}

        for _, row in grouped:
            song.duration_seconds += load_audio_duration_seconds(Path(row["audio_path"]).expanduser().resolve())

        if verbose:
            technique_summary = ", ".join(
                f"{category}={song.technique_counts.get(category, 0)}" for category in TECHNIQUE_CATEGORIES
            )
            print(
                f"Loaded song '{first_row['sample_id']}' from '{tab_path}' "
                f"rows={len(grouped)} duration={song.duration_seconds:.2f}s {technique_summary}"
            )

        songs.append(song)
    return songs


def stable_seed_noise(seed: int, song_id: str, fold_id: int) -> float:
    digest = hashlib.sha256(f"{seed}:{song_id}:{fold_id}".encode("utf-8")).hexdigest()
    return int(digest[:12], 16) / float(16 ** 12)


def sort_songs_for_assignment(songs: Sequence[SongStats]) -> List[SongStats]:
    return sorted(
        songs,
        key=lambda song: (
            -song.duration_seconds,
            -sum(song.technique_counts.values()),
            song.tab_path,
        ),
    )


def make_empty_fold_states(k: int, target_duration: float, target_count: float) -> List[FoldState]:
    return [
        FoldState(fold_id=fold_id, target_duration=target_duration, target_count=target_count)
        for fold_id in range(k)
    ]


def technique_pressure_score(song: SongStats, fold: FoldState, all_fold_states: Sequence[FoldState]) -> float:
    score = 0.0
    for category in TECHNIQUE_CATEGORIES:
        if not song.technique_presence.get(category, False):
            continue

        if fold.technique_song_counts.get(category, 0) == 0:
            score -= MISSING_CATEGORY_WEIGHT

        min_category_count = min(state.technique_song_counts.get(category, 0) for state in all_fold_states)
        if fold.technique_song_counts.get(category, 0) == min_category_count:
            score -= RARE_CATEGORY_WEIGHT
    return score


def fold_assignment_score(song: SongStats, fold: FoldState, all_fold_states: Sequence[FoldState], seed: int) -> float:
    next_duration = fold.duration_seconds + song.duration_seconds
    duration_error = abs(next_duration - fold.target_duration) / max(fold.target_duration, EPSILON)
    count_error = abs((fold.song_count + 1) - fold.target_count) / max(fold.target_count, 1.0)
    technique_score = technique_pressure_score(song, fold, all_fold_states)
    noise = stable_seed_noise(seed, song.song_id, fold.fold_id) * 1e-6
    return DURATION_WEIGHT * duration_error + COUNT_WEIGHT * count_error + technique_score + noise


def assign_songs_to_folds(songs: Sequence[SongStats], k: int, seed: int) -> Dict[str, int]:
    total_duration = sum(song.duration_seconds for song in songs)
    target_duration = total_duration / float(k)
    target_count = len(songs) / float(k)
    folds = make_empty_fold_states(k, target_duration, target_count)

    assignments: Dict[str, int] = {}
    for song in sort_songs_for_assignment(songs):
        best_fold = min(
            folds,
            key=lambda fold: (fold_assignment_score(song, fold, folds, seed), fold.fold_id),
        )
        best_fold.add_song(song)
        assignments[song.song_id] = best_fold.fold_id
    return assignments


def score_fold_collection(folds: Sequence[FoldState]) -> float:
    score = 0.0
    for fold in folds:
        duration_error = abs(fold.duration_seconds - fold.target_duration) / max(fold.target_duration, EPSILON)
        count_error = abs(fold.song_count - fold.target_count) / max(fold.target_count, 1.0)
        score += DURATION_WEIGHT * duration_error + COUNT_WEIGHT * count_error
        for category in TECHNIQUE_CATEGORIES:
            if fold.technique_song_counts.get(category, 0) == 0:
                score += MISSING_CATEGORY_WEIGHT
    return score


def rebuild_fold_states(
    assignments: Dict[str, int],
    songs: Sequence[SongStats],
    k: int,
) -> List[FoldState]:
    total_duration = sum(song.duration_seconds for song in songs)
    target_duration = total_duration / float(k)
    target_count = len(songs) / float(k)
    folds = make_empty_fold_states(k, target_duration, target_count)
    for song in songs:
        folds[assignments[song.song_id]].add_song(song)
    return folds


def permute_fold_labels(assignments: Dict[str, int], k: int, seed: int) -> Dict[str, int]:
    original_labels = list(range(k))
    permuted_labels = list(original_labels)
    rng = random.Random(seed)
    rng.shuffle(permuted_labels)
    label_mapping = {
        original_label: permuted_label
        for original_label, permuted_label in zip(original_labels, permuted_labels)
    }
    return {
        song_id: label_mapping[fold_id]
        for song_id, fold_id in assignments.items()
    }


def refine_assignments(assignments: Dict[str, int], songs: Sequence[SongStats], k: int) -> Dict[str, int]:
    current_assignments = dict(assignments)
    current_folds = rebuild_fold_states(current_assignments, songs, k)
    current_score = score_fold_collection(current_folds)

    improved = True
    while improved:
        improved = False
        best_score = current_score
        best_assignments = current_assignments

        for left_index, left_song in enumerate(songs):
            for right_song in songs[left_index + 1 :]:
                left_fold = current_assignments[left_song.song_id]
                right_fold = current_assignments[right_song.song_id]
                if left_fold == right_fold:
                    continue

                trial_assignments = dict(current_assignments)
                trial_assignments[left_song.song_id] = right_fold
                trial_assignments[right_song.song_id] = left_fold
                trial_folds = rebuild_fold_states(trial_assignments, songs, k)
                trial_score = score_fold_collection(trial_folds)
                if trial_score + 1e-9 < best_score:
                    best_score = trial_score
                    best_assignments = trial_assignments

        if best_score + 1e-9 < current_score:
            current_assignments = best_assignments
            current_folds = rebuild_fold_states(current_assignments, songs, k)
            current_score = best_score
            improved = True

    return current_assignments


def format_duration(seconds: float) -> str:
    total_seconds = int(round(seconds))
    hours, remainder = divmod(total_seconds, 3600)
    minutes, secs = divmod(remainder, 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


def collect_missing_categories(fold: FoldState) -> List[str]:
    return [
        TECHNIQUE_DISPLAY_NAMES[category]
        for category in TECHNIQUE_CATEGORIES
        if fold.technique_counts.get(category, 0) == 0
    ]


def write_manifest_csv(
    output_path: Path,
    rows: Sequence[Dict[str, str]],
    fieldnames: Sequence[str],
    row_fold_assignments: Sequence[int],
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_fieldnames = list(fieldnames)
    if "fold" not in output_fieldnames:
        output_fieldnames.append("fold")

    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=output_fieldnames)
        writer.writeheader()
        for row, fold_id in zip(rows, row_fold_assignments):
            output_row = dict(row)
            output_row["fold"] = str(fold_id)
            writer.writerow(output_row)


def print_summary(folds: Sequence[FoldState]) -> None:
    print("Fold summary:")
    for fold in folds:
        token_counts = ", ".join(
            f"{TECHNIQUE_DISPLAY_NAMES[category]}={fold.technique_counts.get(category, 0)}"
            for category in TECHNIQUE_CATEGORIES
        )
        print(
            f"  fold {fold.fold_id}: songs={fold.song_count}, rows={fold.row_count}, "
            f"duration={fold.duration_seconds:.2f}s ({format_duration(fold.duration_seconds)})"
        )
        print(f"    token counts: {token_counts}")

    warnings = []
    for fold in folds:
        missing = collect_missing_categories(fold)
        if missing:
            warnings.append(f"fold {fold.fold_id} missing {', '.join(missing)}")

    if warnings:
        print("Warnings:")
        for warning in warnings:
            print(f"  {warning}")
    else:
        print("Warnings: none")


def validate_k(k: int, num_songs: int) -> None:
    if k < 2:
        raise ValueError(f"--k must be at least 2, got {k}.")
    if k > num_songs:
        raise ValueError(f"--k={k} exceeds the number of song groups ({num_songs}).")


def main() -> int:
    args = parse_args()
    manifest_path = Path(args.manifest_csv).expanduser().resolve()
    output_path = (
        Path(args.output_csv).expanduser().resolve()
        if args.output_csv is not None
        else default_output_path(manifest_path, args.k)
    )
    token_list_path = Path(args.token_list_path).expanduser().resolve()

    known_tokens = load_known_tokens(token_list_path)
    validate_technique_inventory(known_tokens)
    rows, fieldnames = read_manifest_csv(manifest_path)

    requires_dadagp = any(Path(row["tab_path"]).suffix.lower() != ".txt" for row in rows)
    dadagp_class = load_dadagp_class() if requires_dadagp else None
    songs = build_song_groups(rows=rows, dadagp_class=dadagp_class, verbose=args.verbose)
    validate_k(args.k, len(songs))

    assignments = assign_songs_to_folds(songs=songs, k=args.k, seed=args.seed)
    assignments = refine_assignments(assignments=assignments, songs=songs, k=args.k)
    assignments = permute_fold_labels(assignments=assignments, k=args.k, seed=args.seed)
    folds = rebuild_fold_states(assignments, songs, args.k)

    row_fold_assignments = [0] * len(rows)
    for song in songs:
        fold_id = assignments[song.song_id]
        for row_index in song.row_indices:
            row_fold_assignments[row_index] = fold_id

    write_manifest_csv(
        output_path=output_path,
        rows=rows,
        fieldnames=fieldnames,
        row_fold_assignments=row_fold_assignments,
    )
    print_summary(folds)
    print(f"Wrote manifest to {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
