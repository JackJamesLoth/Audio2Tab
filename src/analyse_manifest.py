import argparse
import csv
import json
import sys
import wave
from collections import Counter, defaultdict
from dataclasses import dataclass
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


@dataclass
class NormalizedDadaGPSong:
    sample_id: str
    dataset_name: str
    tab_path: str
    audio_path: str
    metadata: Dict[str, Any]
    split: str
    global_header_tokens: List[str]
    body_tokens: List[str]
    body_token_times: List[float]
    note_start_indices: List[int]
    total_duration_seconds: float
    initial_tempo: int
    full_tokens_for_vocab: List[str]
    downtune_value: int


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Analyse an Audio2Tab manifest and report audio duration plus DadaGP effect-token statistics."
    )
    parser.add_argument("--manifest_csv", type=str, required=True, help="Input manifest CSV.")
    parser.add_argument(
        "--output_csv",
        type=str,
        default=None,
        help="Optional split-level summary CSV path. Defaults next to the manifest.",
    )
    parser.add_argument(
        "--per_file_csv",
        type=str,
        default=None,
        help="Optional per-file detail CSV path. Defaults next to the manifest.",
    )
    parser.add_argument(
        "--token_list_path",
        type=str,
        default=str(DEFAULT_TOKEN_LIST_PATH),
        help="JSON token inventory used to define summary CSV token columns.",
    )
    parser.add_argument(
        "--print_top_k",
        type=int,
        default=10,
        help="Number of top nfx/bfx tokens to print per split.",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Print per-row errors while processing the manifest.",
    )
    parser.add_argument(
        "--debug_audio",
        action="store_true",
        help="Print audio backend availability and the first few successful duration backends.",
    )
    return parser.parse_args()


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


def default_output_path(manifest_path: Path, suffix: str) -> Path:
    return manifest_path.with_name(f"{manifest_path.stem}{suffix}.csv")


def load_known_token_groups(path: Path) -> Tuple[List[str], List[str], List[str]]:
    with path.open("r", encoding="utf-8") as handle:
        tokens = json.load(handle)
    if not isinstance(tokens, list):
        raise ValueError(f"Token list at '{path}' must be a JSON list.")

    note_tokens = sorted(token for token in tokens if isinstance(token, str) and token.startswith("note:"))
    nfx_tokens = sorted(token for token in tokens if isinstance(token, str) and token.startswith("nfx:"))
    bfx_tokens = sorted(token for token in tokens if isinstance(token, str) and token.startswith("bfx:"))
    return note_tokens, nfx_tokens, bfx_tokens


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


def normalize_dadagp_song(record: Dict[str, str], dadagp_class: Optional[Any]) -> NormalizedDadaGPSong:
    tab_path = Path(record["tab_path"]).expanduser().resolve()
    if not tab_path.exists():
        raise FileNotFoundError(f"Tab path does not exist: '{tab_path}'")

    raw_tokens = load_dadagp_tokens_from_path(tab_path, dadagp_class)
    raw_tokens = remove_artist_token(raw_tokens)
    raw_tokens = [normalize_token(token) for token in raw_tokens]
    raw_tokens, downtune_value = validate_and_remove_downtune_token(raw_tokens)
    raw_tokens = expand_repeat_tokens(raw_tokens)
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
        split=record["split"],
        global_header_tokens=filtered_header,
        body_tokens=filtered_body,
        body_token_times=body_token_times,
        note_start_indices=note_start_indices,
        total_duration_seconds=total_duration_seconds,
        initial_tempo=initial_tempo,
        full_tokens_for_vocab=full_tokens_for_vocab,
        downtune_value=downtune_value,
    )


def validate_audio_duration_values(audio_path: Path, sample_rate: int, num_frames: int) -> float:
    if sample_rate <= 0:
        raise ValueError(f"Invalid sample rate for audio file '{audio_path}'")
    if num_frames < 0:
        raise ValueError(f"Invalid frame count for audio file '{audio_path}'")
    return num_frames / float(sample_rate)


def load_flac_duration_seconds(audio_path: Path) -> float:
    with audio_path.open("rb") as handle:
        if handle.read(4) != b"fLaC":
            raise ValueError("file does not start with FLAC marker")

        while True:
            header = handle.read(4)
            if len(header) != 4:
                raise ValueError("FLAC STREAMINFO block not found")

            block_type = header[0] & 0x7F
            is_last_block = bool(header[0] & 0x80)
            block_length = int.from_bytes(header[1:4], "big")
            block_data = handle.read(block_length)
            if len(block_data) != block_length:
                raise ValueError("Unexpected end of FLAC metadata block")

            if block_type == 0:
                if block_length < 34:
                    raise ValueError(f"Invalid FLAC STREAMINFO block length: {block_length}")
                packed_streaminfo = int.from_bytes(block_data[10:18], "big")
                sample_rate = packed_streaminfo >> 44
                total_samples = packed_streaminfo & ((1 << 36) - 1)
                return validate_audio_duration_values(audio_path, sample_rate, total_samples)

            if is_last_block:
                raise ValueError("FLAC STREAMINFO block not found")


def load_wave_duration_seconds(audio_path: Path) -> float:
    with wave.open(str(audio_path), "rb") as handle:
        return validate_audio_duration_values(audio_path, handle.getframerate(), handle.getnframes())


def load_torchaudio_duration_seconds(audio_path: Path) -> float:
    import torchaudio

    info_fn = getattr(torchaudio, "info", None)
    if info_fn is None:
        raise AttributeError("module 'torchaudio' has no attribute 'info'")
    info = info_fn(str(audio_path))
    return validate_audio_duration_values(audio_path, int(info.sample_rate), int(info.num_frames))


def load_soundfile_duration_seconds(audio_path: Path) -> float:
    import soundfile

    info = soundfile.info(str(audio_path))
    return validate_audio_duration_values(audio_path, int(info.samplerate), int(info.frames))


def load_librosa_duration_seconds(audio_path: Path) -> float:
    import librosa

    get_duration = getattr(librosa, "get_duration", None)
    if get_duration is None:
        raise AttributeError("module 'librosa' has no attribute 'get_duration'")
    try:
        duration = float(get_duration(path=str(audio_path)))
    except TypeError:
        duration = float(get_duration(filename=str(audio_path)))
    if duration < 0:
        raise ValueError(f"Invalid duration for audio file '{audio_path}'")
    return duration


def load_audio_duration_seconds_with_backend(audio_path: Path) -> Tuple[float, str]:
    if not audio_path.exists():
        raise FileNotFoundError(f"Audio path does not exist: '{audio_path}'")

    suffix = audio_path.suffix.lower()
    backend_attempts = []
    if suffix == ".flac":
        backend_attempts.append(("flac_streaminfo", load_flac_duration_seconds))
    if suffix in {".wav", ".wave"}:
        backend_attempts.append(("wave", load_wave_duration_seconds))

    backend_attempts.extend(
        [
            ("torchaudio.info", load_torchaudio_duration_seconds),
            ("soundfile.info", load_soundfile_duration_seconds),
            ("librosa.get_duration", load_librosa_duration_seconds),
        ]
    )
    if suffix not in {".wav", ".wave"}:
        backend_attempts.append(("wave", load_wave_duration_seconds))
    if suffix != ".flac":
        backend_attempts.append(("flac_streaminfo", load_flac_duration_seconds))

    errors: List[str] = []
    for backend_name, backend_fn in backend_attempts:
        try:
            return backend_fn(audio_path), backend_name
        except Exception as exc:
            errors.append(f"{backend_name} error: {exc}")

    raise RuntimeError(f"Could not read audio duration for '{audio_path}'; " + "; ".join(errors))


def load_audio_duration_seconds(audio_path: Path) -> float:
    duration_seconds, _ = load_audio_duration_seconds_with_backend(audio_path)
    return duration_seconds


def count_effect_tokens(tokens: Sequence[str]) -> Counter:
    return Counter(token for token in tokens if token.startswith("nfx:") or token.startswith("bfx:"))


def count_note_tokens(tokens: Sequence[str]) -> Counter:
    return Counter(token for token in tokens if token.startswith("note:"))


def build_note_rollups(note_counts: Counter) -> Tuple[Counter, Counter]:
    string_counts: Counter = Counter()
    fret_counts: Counter = Counter()

    for token, count in note_counts.items():
        string_value, fret_value = parse_note_token(token)
        string_counts[f"string_s{string_value}"] += count
        fret_counts[f"fret_f{fret_value}"] += count

    return string_counts, fret_counts


def format_seconds(seconds: float) -> str:
    hours = seconds / 3600.0
    return f"{seconds:.2f}s ({hours:.3f}h)"


def write_csv(path: Path, rows: Sequence[Dict[str, Any]], fieldnames: Sequence[str]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fieldnames), extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fieldnames})


def build_split_summary_rows(
    split_stats: Dict[str, Dict[str, Any]],
    ordered_note_tokens: Sequence[str],
    ordered_effect_tokens: Sequence[str],
    ordered_string_columns: Sequence[str],
    ordered_fret_columns: Sequence[str],
) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for split in sorted(split_stats):
        stats = split_stats[split]
        note_counts: Counter = stats["note_counts"]
        effect_counts: Counter = stats["effect_counts"]
        string_counts, fret_counts = build_note_rollups(note_counts)
        row: Dict[str, Any] = {
            "split": split,
            "rows_total": stats["rows_total"],
            "rows_succeeded": stats["rows_succeeded"],
            "rows_failed": stats["rows_failed"],
            "audio_seconds_total": f"{stats['audio_seconds_total']:.6f}",
            "audio_hours_total": f"{stats['audio_seconds_total'] / 3600.0:.6f}",
            "symbolic_seconds_total": f"{stats['symbolic_seconds_total']:.6f}",
            "symbolic_hours_total": f"{stats['symbolic_seconds_total'] / 3600.0:.6f}",
            "note_total": sum(note_counts.values()),
            "nfx_total": sum(count for token, count in effect_counts.items() if token.startswith("nfx:")),
            "bfx_total": sum(count for token, count in effect_counts.items() if token.startswith("bfx:")),
        }
        for token in ordered_note_tokens:
            row[token] = note_counts.get(token, 0)
        for column in ordered_string_columns:
            row[column] = string_counts.get(column, 0)
        for column in ordered_fret_columns:
            row[column] = fret_counts.get(column, 0)
        for token in ordered_effect_tokens:
            row[token] = effect_counts.get(token, 0)
        rows.append(row)
    return rows


def print_summary(
    manifest_path: Path,
    total_rows: int,
    success_count: int,
    failure_count: int,
    split_stats: Dict[str, Dict[str, Any]],
    print_top_k: int,
) -> None:
    print(f"Manifest: {manifest_path}")
    print(f"Rows processed: {total_rows}")
    print(f"Rows succeeded: {success_count}")
    print(f"Rows failed: {failure_count}")
    print("")

    for split in sorted(split_stats):
        stats = split_stats[split]
        note_counts: Counter = stats["note_counts"]
        effect_counts: Counter = stats["effect_counts"]
        string_counts, fret_counts = build_note_rollups(note_counts)
        nfx_counts = Counter({token: count for token, count in effect_counts.items() if token.startswith("nfx:")})
        bfx_counts = Counter({token: count for token, count in effect_counts.items() if token.startswith("bfx:")})

        print(f"[{split}]")
        print(f"  rows_total: {stats['rows_total']}")
        print(f"  rows_succeeded: {stats['rows_succeeded']}")
        print(f"  rows_failed: {stats['rows_failed']}")
        print(f"  audio_total: {format_seconds(stats['audio_seconds_total'])}")
        print(f"  symbolic_total: {format_seconds(stats['symbolic_seconds_total'])}")
        print(f"  note_total: {sum(note_counts.values())}")
        print(f"  nfx_total: {sum(nfx_counts.values())}")
        print(f"  bfx_total: {sum(bfx_counts.values())}")
        print(f"  top_notes: {format_top_tokens(note_counts, print_top_k)}")
        print(f"  strings: {format_top_tokens(string_counts, 6)}")
        print(f"  frets: {format_top_tokens(fret_counts, max(len(fret_counts), print_top_k))}")
        print(f"  top_nfx: {format_top_tokens(nfx_counts, print_top_k)}")
        print(f"  top_bfx: {format_top_tokens(bfx_counts, print_top_k)}")
        print("")


def format_top_tokens(counter: Counter, top_k: int) -> str:
    if not counter:
        return "<none>"
    return ", ".join(f"{token}={count}" for token, count in counter.most_common(max(top_k, 0))) or "<none>"


def describe_optional_module(module_name: str, attributes: Sequence[str] = ()) -> str:
    try:
        module = __import__(module_name)
    except Exception as exc:
        return f"{module_name}: unavailable ({exc})"

    version = getattr(module, "__version__", "<unknown version>")
    attribute_flags = ", ".join(f"has_{attribute}={hasattr(module, attribute)}" for attribute in attributes)
    suffix = f", {attribute_flags}" if attribute_flags else ""
    return f"{module_name}: available version={version}{suffix}"


def print_audio_debug_info() -> None:
    print("[audio debug]")
    print(f"  python_executable: {sys.executable}")
    print(f"  torchaudio: {describe_optional_module('torchaudio', ('info', 'load'))}")
    print(f"  soundfile: {describe_optional_module('soundfile', ('info',))}")
    print(f"  librosa: {describe_optional_module('librosa', ('get_duration', 'load'))}")
    print("  builtins: flac_streaminfo=True, wave=True")
    print("")


def make_empty_split_stats() -> Dict[str, Any]:
    return {
        "rows_total": 0,
        "rows_succeeded": 0,
        "rows_failed": 0,
        "audio_seconds_total": 0.0,
        "symbolic_seconds_total": 0.0,
        "note_counts": Counter(),
        "effect_counts": Counter(),
    }


def process_manifest(
    rows: Sequence[Dict[str, str]],
    dadagp_class: Optional[Any],
    verbose: bool,
    debug_audio: bool,
) -> Tuple[List[Dict[str, Any]], Dict[str, Dict[str, Any]]]:
    per_file_rows: List[Dict[str, Any]] = []
    split_stats: Dict[str, Dict[str, Any]] = defaultdict(make_empty_split_stats)
    debug_audio_success_prints = 0

    for row in rows:
        split = row["split"]
        stats = split_stats[split]
        stats["rows_total"] += 1

        record: Dict[str, Any] = {
            "sample_id": row.get("sample_id", ""),
            "dataset_name": row.get("dataset_name", ""),
            "split": split,
            "audio_path": row.get("audio_path", ""),
            "tab_path": row.get("tab_path", ""),
            "audio_seconds": "",
            "audio_hours": "",
            "symbolic_seconds": "",
            "symbolic_hours": "",
            "note_total": 0,
            "nfx_total": 0,
            "bfx_total": 0,
            "status": "ok",
            "error_message": "",
        }

        try:
            song = normalize_dadagp_song(row, dadagp_class)
            audio_path = Path(row["audio_path"]).expanduser().resolve()
            audio_seconds, audio_backend = load_audio_duration_seconds_with_backend(audio_path)
            symbolic_seconds = song.total_duration_seconds
            note_counts = count_note_tokens(song.full_tokens_for_vocab)
            effect_counts = count_effect_tokens(song.full_tokens_for_vocab)
            note_total = sum(note_counts.values())
            nfx_total = sum(count for token, count in effect_counts.items() if token.startswith("nfx:"))
            bfx_total = sum(count for token, count in effect_counts.items() if token.startswith("bfx:"))

            record.update(
                {
                    "audio_seconds": f"{audio_seconds:.6f}",
                    "audio_hours": f"{audio_seconds / 3600.0:.6f}",
                    "symbolic_seconds": f"{symbolic_seconds:.6f}",
                    "symbolic_hours": f"{symbolic_seconds / 3600.0:.6f}",
                    "note_total": note_total,
                    "nfx_total": nfx_total,
                    "bfx_total": bfx_total,
                }
            )

            stats["rows_succeeded"] += 1
            stats["audio_seconds_total"] += audio_seconds
            stats["symbolic_seconds_total"] += symbolic_seconds
            stats["note_counts"].update(note_counts)
            stats["effect_counts"].update(effect_counts)
            if (debug_audio or verbose) and debug_audio_success_prints < 5:
                print(
                    f"Audio duration backend sample_id={row.get('sample_id', '<unknown>')}: "
                    f"{audio_backend} ({audio_seconds:.6f}s)"
                )
                debug_audio_success_prints += 1
        except Exception as exc:
            record["status"] = "error"
            record["error_message"] = str(exc)
            stats["rows_failed"] += 1
            if verbose:
                print(f"Failed sample_id={row.get('sample_id', '<unknown>')}: {exc}")

        per_file_rows.append(record)

    return per_file_rows, dict(split_stats)


def main() -> None:
    args = parse_args()
    manifest_path = Path(args.manifest_csv).expanduser().resolve()
    token_list_path = Path(args.token_list_path).expanduser().resolve()
    output_csv = Path(args.output_csv).expanduser().resolve() if args.output_csv else default_output_path(
        manifest_path, "_analysis_summary"
    )
    per_file_csv = Path(args.per_file_csv).expanduser().resolve() if args.per_file_csv else default_output_path(
        manifest_path, "_analysis_per_file"
    )

    rows = read_manifest_csv(manifest_path)
    note_tokens, nfx_tokens, bfx_tokens = load_known_token_groups(token_list_path)
    string_columns = [f"string_s{string_value}" for string_value in range(MIN_VALID_STRING, MAX_VALID_STRING + 1)]
    fret_values = sorted({parse_note_token(token)[1] for token in note_tokens})
    fret_columns = [f"fret_f{fret_value}" for fret_value in fret_values]
    ordered_effect_tokens = [*nfx_tokens, *bfx_tokens]

    needs_dadagp = any(Path(row["tab_path"]).suffix.lower() != ".txt" for row in rows)
    dadagp_class = load_dadagp_class() if needs_dadagp else None

    if args.debug_audio:
        print_audio_debug_info()

    per_file_rows, split_stats = process_manifest(
        rows=rows,
        dadagp_class=dadagp_class,
        verbose=args.verbose,
        debug_audio=args.debug_audio,
    )
    success_count = sum(1 for row in per_file_rows if row["status"] == "ok")
    failure_count = len(per_file_rows) - success_count

    summary_rows = build_split_summary_rows(
        split_stats=split_stats,
        ordered_note_tokens=note_tokens,
        ordered_effect_tokens=ordered_effect_tokens,
        ordered_string_columns=string_columns,
        ordered_fret_columns=fret_columns,
    )
    summary_fieldnames = [
        "split",
        "rows_total",
        "rows_succeeded",
        "rows_failed",
        "audio_seconds_total",
        "audio_hours_total",
        "symbolic_seconds_total",
        "symbolic_hours_total",
        "note_total",
        *note_tokens,
        *string_columns,
        *fret_columns,
        "nfx_total",
        "bfx_total",
        *ordered_effect_tokens,
    ]
    per_file_fieldnames = [
        "sample_id",
        "dataset_name",
        "split",
        "audio_path",
        "tab_path",
        "audio_seconds",
        "audio_hours",
        "symbolic_seconds",
        "symbolic_hours",
        "note_total",
        "nfx_total",
        "bfx_total",
        "status",
        "error_message",
    ]

    write_csv(output_csv, summary_rows, summary_fieldnames)
    write_csv(per_file_csv, per_file_rows, per_file_fieldnames)

    print_summary(
        manifest_path=manifest_path,
        total_rows=len(rows),
        success_count=success_count,
        failure_count=failure_count,
        split_stats=split_stats,
        print_top_k=args.print_top_k,
    )
    print(f"Summary CSV: {output_csv}")
    print(f"Per-file CSV: {per_file_csv}")


if __name__ == "__main__":
    main()
