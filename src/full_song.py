"""Full-song transcription from consecutive non-overlapping windows, mirroring GTT's `naive` method.

Windows are laid back to back from the start of the audio (plus the SynthTab count-in shift when it applies),
independent of where the annotation places its notes. Each window is decoded under a forced
`<|bos|> <|bos|> tempo:<bpm> start` prefix (the opening every training decode saw), cut to exactly its own length in ticks at that tempo, and the pieces are
stitched under one leading tempo token. `naive` forces the annotated tempo; `naive_pred` forces one tempo per
song estimated from the model's own first-token guesses, the counterpart of GTT's beat-tracked `naive_bt`.
"""

import statistics
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from measure_tokens import drop_incompatible_ties, sounding_notes, wait_ticks
from train import NormalizedDadaGPSong, compute_audio_shift_seconds, load_audio_chunk, ticks_per_second

TEMPO_PREFIX = "tempo:"
START_TOKEN = "start"
END_TOKEN = "end"
#: Shortest trailing window worth decoding (GTT's `MIN_WINDOW_SECONDS`): asked to transcribe a sliver of audio
#: the model still writes a window's worth of music.
MIN_WINDOW_SECONDS = 0.5
#: Tempo used for a `naive_pred` song the model gave no usable tempo guess for (GTT's `FALLBACK_TRACKED_BPM`).
#: Never the annotated tempo, which would leak the answer.
FALLBACK_PREDICTED_BPM = 120


@dataclass(frozen=True)
class PlannedWindow:
    start_sec: float
    audio_seconds: float
    window_ticks: int


def audio_duration_seconds(path: str) -> float:
    resolved = str(Path(path).expanduser().resolve())
    try:
        import soundfile

        info = soundfile.info(resolved)
        return float(info.frames) / float(info.samplerate)
    except Exception:
        import librosa

        return float(librosa.get_duration(path=resolved))


def last_note_seconds(song: NormalizedDadaGPSong) -> float:
    return float(song.body_token_times[song.note_start_indices[-1]])


def plan_naive_windows(
    song: NormalizedDadaGPSong,
    audio_seconds: float,
    window_seconds: float,
    shift_seconds: float,
    bpm: float,
) -> List[PlannedWindow]:
    """Lay consecutive `window_seconds` windows over one song's audio.

    Windows stop once one would open after the annotation's last note (a renderer stops there, so a window
    beyond it would only hear silence) or at the end of the audio. The last window is clamped to the audio and
    dropped if shorter than `MIN_WINDOW_SECONDS`. Each window's tick length is its own clamped duration at
    `bpm`, which is what every decode is cut to.
    """
    if window_seconds <= 0.0:
        raise ValueError(f"Full-song windows must be positive, got {window_seconds} seconds.")

    final_note = last_note_seconds(song)
    windows: List[PlannedWindow] = []
    index = 0
    while index * window_seconds <= final_note:
        start_sec = shift_seconds + index * window_seconds
        if start_sec >= audio_seconds:
            break
        duration = min(window_seconds, audio_seconds - start_sec)
        if duration < MIN_WINDOW_SECONDS:
            break
        windows.append(
            PlannedWindow(
                start_sec=start_sec,
                audio_seconds=duration,
                window_ticks=int(round(duration * ticks_per_second(bpm))),
            )
        )
        index += 1
    return windows


def cut_to_ticks(tokens: Sequence[str], n_ticks: int) -> List[str]:
    """Cut a window's decode to exactly `n_ticks`, so consecutive windows tile the song.

    Drops the per-window `tempo:`/`start`/`end` tokens, everything at or after `n_ticks`, shortens a wait that
    crosses the boundary, and pads a decode that stopped short with one wait.
    """
    body = [
        token
        for token in tokens
        if token and not token.startswith(TEMPO_PREFIX) and token not in {START_TOKEN, END_TOKEN}
    ]
    piece: List[str] = []
    clock = 0
    for token in body:
        if clock >= n_ticks:
            break
        ticks = wait_ticks(token)
        if ticks is None:
            piece.append(token)
            continue
        if clock + ticks > n_ticks:
            piece.append(f"wait:{n_ticks - clock}")
            clock = n_ticks
            break
        piece.append(token)
        clock += ticks
    if clock < n_ticks:
        piece.append(f"wait:{n_ticks - clock}")
    return piece


def stitch_naive(pieces: Sequence[Sequence[str]], bpm: int) -> str:
    """Join a song's cut window pieces under one tempo, dropping ties that continue nothing at the joins."""
    body: List[str] = []
    held: Dict[int, str] = {}
    for index, piece in enumerate(pieces):
        tokens = list(piece)
        if index > 0:
            tokens = drop_incompatible_ties(tokens, held)
        held = sounding_notes(tokens, initial=held)
        body.extend(tokens)
    return " ".join([f"{TEMPO_PREFIX}{int(bpm)}", START_TOKEN, *body, END_TOKEN])


def full_song_reference(song: NormalizedDadaGPSong) -> str:
    return " ".join(song.global_header_tokens + song.body_tokens)


def parse_tempo_guess(text: str) -> Optional[float]:
    tokens = [token for token in str(text).split() if token]
    if not tokens or not tokens[0].startswith(TEMPO_PREFIX):
        return None
    try:
        bpm = float(tokens[0][len(TEMPO_PREFIX) :])
    except ValueError:
        return None
    return bpm if bpm > 0.0 else None


def vocabulary_tempos(tokens: Sequence[str]) -> List[int]:
    tempos = []
    for token in tokens:
        if not token.startswith(TEMPO_PREFIX):
            continue
        try:
            tempos.append(int(token[len(TEMPO_PREFIX) :]))
        except ValueError:
            continue
    return sorted(set(tempos))


def snap_to_vocabulary_tempo(bpm: float, tempos: Sequence[int]) -> int:
    if not tempos:
        return int(round(bpm))
    return min(tempos, key=lambda tempo: (abs(tempo - bpm), tempo))


def estimate_song_tempo(
    guesses: Sequence[Optional[float]],
    tempos: Sequence[int],
    fallback_bpm: int = FALLBACK_PREDICTED_BPM,
) -> Tuple[int, bool]:
    """Return a song's tempo as the median of its windows' guesses, snapped to the vocabulary.

    :return: ``(bpm, used_fallback)``.
    """
    valid = [float(guess) for guess in guesses if guess is not None]
    if not valid:
        return snap_to_vocabulary_tempo(float(fallback_bpm), tempos), True
    return snap_to_vocabulary_tempo(statistics.median(valid), tempos), False


@dataclass
class SongWindowPlan:
    song_index: int
    bpm: int
    windows: List[PlannedWindow]


def plan_full_songs(
    songs: Sequence[NormalizedDadaGPSong],
    window_seconds: float,
    shift_audio: bool,
    bpm_for: Any,
    verbose: bool = False,
) -> List[SongWindowPlan]:
    """Plan every song's windows at the tempo `bpm_for(song_index, song)` gives it.

    The SynthTab count-in shift is read off the annotated tempo, as the chunk path does, and applied only when
    `shift_audio` is set. A song whose audio cannot be read is planned no windows and so scores as an empty
    prediction.
    """
    plans: List[SongWindowPlan] = []
    for song_index, song in enumerate(songs):
        bpm = int(bpm_for(song_index, song))
        shift_seconds = compute_audio_shift_seconds(song.initial_tempo) if shift_audio else 0.0
        try:
            duration = audio_duration_seconds(song.audio_path)
        except Exception as exc:
            print(
                f"Warning: could not read the duration of '{song.audio_path}' ({type(exc).__name__}: {exc}); "
                "the song is scored with an empty prediction."
            )
            plans.append(SongWindowPlan(song_index=song_index, bpm=bpm, windows=[]))
            continue
        windows = plan_naive_windows(song, duration, window_seconds, shift_seconds, bpm)
        if not windows and verbose:
            print(f"Warning: no full-song windows planned for '{song.audio_path}'.")
        plans.append(SongWindowPlan(song_index=song_index, bpm=bpm, windows=windows))
    return plans


def flatten_plans(plans: Sequence[SongWindowPlan]) -> List[Tuple[int, int]]:
    """Return ``(plan index, window index)`` for every window, in song order."""
    return [(plan_index, window_index) for plan_index, plan in enumerate(plans) for window_index in range(len(plan.windows))]


class FullSongWindowDataset:
    """The audio of every planned window, in the order `flatten_plans` lists them.

    Items carry the keys `EvalDataCollator` reads. A window whose audio fails to load is replaced by silence
    rather than skipped, so predictions stay aligned with the plan.
    """

    def __init__(
        self,
        rows: Sequence[Dict[str, str]],
        plans: Sequence[SongWindowPlan],
        target_sample_rate: int,
    ) -> None:
        self.rows = list(rows)
        self.plans = list(plans)
        self.target_sample_rate = target_sample_rate
        self.index = flatten_plans(self.plans)

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, index: int) -> Dict[str, Any]:
        plan_index, window_index = self.index[index]
        plan = self.plans[plan_index]
        window = plan.windows[window_index]
        row = self.rows[plan.song_index]
        try:
            audio_array = load_audio_chunk(
                record=row,
                start_time=window.start_sec,
                end_time=window.start_sec + window.audio_seconds,
                target_sample_rate=self.target_sample_rate,
            )
        except Exception as exc:
            print(
                f"Warning: failed to load window {window_index} of '{row.get('audio_path')}' "
                f"({type(exc).__name__}: {exc}); decoding silence in its place."
            )
            audio_array = np.zeros(max(1, int(window.audio_seconds * self.target_sample_rate)), dtype=np.float32)
        return {
            "audio_array": audio_array,
            "text": f"{TEMPO_PREFIX}{plan.bpm} {START_TOKEN}",
            "sample_id": row.get("sample_id", ""),
        }
