import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from eval import compute_eval_metrics, compute_note_detection_metrics
from full_song import (
    FALLBACK_PREDICTED_BPM,
    cut_to_ticks,
    estimate_song_tempo,
    full_song_reference,
    parse_tempo_guess,
    plan_naive_windows,
    snap_to_vocabulary_tempo,
    stitch_naive,
)
from measure_tokens import drop_incompatible_ties, score_stream, strip_measure_tokens
from train import NormalizedDadaGPSong, build_body_timeline


METRIC_KWARGS = {
    "note_time_tolerance_ms": 50.0,
    "note_tick_tolerance": 96,
    "aligned_note_duration_tick_tolerance": 96,
    "aligned_note_matcher": "dual_dtw",
    "aligned_failure_policy": "fallback",
    "disable_aligned_metrics": True,
}


def make_song(body_tokens, tempo=120):
    times, note_indices, total = build_body_timeline(body_tokens, tempo)
    return NormalizedDadaGPSong(
        sample_id="song",
        dataset_name="test",
        tab_path="song.gp5",
        audio_path="song.wav",
        metadata={},
        global_header_tokens=[f"tempo:{tempo}", "start"],
        body_tokens=list(body_tokens),
        body_token_times=times,
        note_start_indices=note_indices,
        total_duration_seconds=total,
        initial_tempo=tempo,
        full_tokens_for_vocab=[f"tempo:{tempo}", "start", *body_tokens],
        downtune_value=0,
    )


# At 120 bpm one second is 1920 ticks.


def test_cut_drops_everything_at_or_after_the_window_end():
    tokens = ["tempo:120", "start", "note:s1:f0", "wait:1920", "note:s2:f3", "wait:960", "end"]
    assert cut_to_ticks(tokens, 1920) == ["note:s1:f0", "wait:1920"]


def test_cut_splits_a_wait_that_crosses_the_window_end():
    tokens = ["note:s1:f0", "wait:3840", "note:s2:f3"]
    assert cut_to_ticks(tokens, 1000) == ["note:s1:f0", "wait:1000"]


def test_cut_pads_a_decode_that_stops_short():
    tokens = ["tempo:120", "start", "note:s1:f0", "wait:480", "end"]
    assert cut_to_ticks(tokens, 1920) == ["note:s1:f0", "wait:480", "wait:1440"]


def test_cut_of_an_empty_decode_is_one_wait():
    assert cut_to_ticks([], 1920) == ["wait:1920"]


def test_windows_tile_from_the_start_and_stop_after_the_last_note():
    # Notes at 0s and 2.5s; the score continues with rests to 10s.
    song = make_song(["note:s1:f0", "wait:4800", "note:s2:f3", "wait:1920", "rest", "wait:12480", "end"])
    windows = plan_naive_windows(song, audio_seconds=10.0, window_seconds=1.0, shift_seconds=0.0, bpm=120)
    assert [window.start_sec for window in windows] == [0.0, 1.0, 2.0]
    assert all(window.window_ticks == 1920 for window in windows)


def test_last_window_is_clamped_to_the_audio_and_sets_its_tick_length():
    song = make_song(["note:s1:f0", "wait:1920", "note:s2:f3", "wait:1920", "end"])
    windows = plan_naive_windows(song, audio_seconds=1.75, window_seconds=1.0, shift_seconds=0.0, bpm=120)
    assert [window.start_sec for window in windows] == [0.0, 1.0]
    assert windows[-1].audio_seconds == 0.75
    assert windows[-1].window_ticks == 1440


def test_sliver_windows_are_dropped_and_the_shift_offsets_every_window():
    song = make_song(["note:s1:f0", "wait:1920", "note:s2:f3", "wait:1920", "end"])
    windows = plan_naive_windows(song, audio_seconds=1.8, window_seconds=1.0, shift_seconds=0.5, bpm=120)
    # The second window would only hold 0.3s of audio.
    assert [window.start_sec for window in windows] == [0.5]


def test_window_ticks_follow_the_forced_tempo():
    song = make_song(["note:s1:f0", "wait:1920", "end"])
    windows = plan_naive_windows(song, audio_seconds=5.0, window_seconds=1.0, shift_seconds=0.0, bpm=60)
    assert windows[0].window_ticks == 960


def test_song_tempo_is_the_median_guess_snapped_to_the_vocabulary():
    bpm, used_fallback = estimate_song_tempo([118.0, 121.0, None, 240.0], tempos=[100, 120, 125])
    assert (bpm, used_fallback) == (120, False)


def test_song_tempo_falls_back_when_no_window_gave_a_tempo():
    bpm, used_fallback = estimate_song_tempo([None, None], tempos=[100, 120, 125])
    assert (bpm, used_fallback) == (FALLBACK_PREDICTED_BPM, True)


def test_tempo_guess_ignores_non_tempo_first_tokens():
    assert parse_tempo_guess("tempo:96") == 96.0
    assert parse_tempo_guess("note:s1:f0") is None
    assert parse_tempo_guess("") is None
    assert snap_to_vocabulary_tempo(97.4, [90, 96, 100]) == 96


def test_stitch_drops_an_orphaned_tie_but_keeps_one_that_continues_a_held_note():
    first = ["note:s1:f5", "wait:1920"]
    held = ["note:s1:f5", "nfx:tie", "wait:1920"]
    orphan = ["note:s2:f7", "nfx:tie", "wait:1920"]
    assert stitch_naive([first, held], 120) == "tempo:120 start note:s1:f5 wait:1920 note:s1:f5 nfx:tie wait:1920 end"
    assert "nfx:tie" not in stitch_naive([first, orphan], 120)


def test_perfect_window_decodes_stitch_to_a_perfect_full_song_score():
    body = ["new_measure", "note:s1:f0", "wait:960", "note:s2:f1", "wait:960", "note:s3:f2", "wait:1920", "end"]
    song = make_song(body)
    reference = full_song_reference(song)
    # Two one-second windows, each decoded perfectly under the forced prefix.
    decodes = [
        "tempo:120 start new_measure note:s1:f0 wait:960 note:s2:f1 wait:960",
        "tempo:120 start note:s3:f2 wait:1920 end",
    ]
    prediction = stitch_naive([cut_to_ticks(text.split(), 1920) for text in decodes], 120)

    metrics = compute_note_detection_metrics(
        references=[score_stream(reference)],
        predictions=[score_stream(prediction)],
        note_time_tolerance_ms=50.0,
        note_tick_tolerance=96,
    )
    assert metrics["time_pitch_f1"] == 1.0
    assert metrics["tick_string_fret_f1"] == 1.0

    full = compute_eval_metrics([reference], [prediction], **METRIC_KWARGS)
    assert full["time_string_fret_f1"] == 1.0
    assert full["tempo_acc1"] == 1.0
    assert not any(name.startswith("aligned_") for name in full)


# Cases ported from guitar-tablature-transcription/tests/test_data_pipeline.py so both implementations are held to
# the same expectations (GTT runs them with a wait vocabulary; scoring here never merges waits).


def test_strip_merges_a_tie_that_only_exists_because_of_the_barline():
    tokens = ["new_measure", "note:s3:f5", "wait:3840", "new_measure", "note:s3:f5", "nfx:tie", "wait:1920"]
    assert strip_measure_tokens(tokens) == ["note:s3:f5", "wait:3840", "wait:1920"]


def test_strip_keeps_a_tie_when_other_notes_are_struck_on_the_downbeat():
    tokens = [
        "new_measure",
        "note:s3:f5",
        "wait:3840",
        "new_measure",
        "note:s3:f5",
        "nfx:tie",
        "note:s1:f0",
        "wait:3840",
    ]
    assert strip_measure_tokens(tokens) == [
        "note:s3:f5",
        "wait:3840",
        "note:s3:f5",
        "nfx:tie",
        "note:s1:f0",
        "wait:3840",
    ]


def test_strip_keeps_a_tie_in_the_middle_of_a_measure():
    tokens = ["new_measure", "note:s3:f5", "wait:480", "note:s3:f5", "nfx:tie", "wait:480"]
    assert strip_measure_tokens(tokens) == ["note:s3:f5", "wait:480", "note:s3:f5", "nfx:tie", "wait:480"]


def test_strip_survives_malformed_generations():
    stripped = strip_measure_tokens(["nfx:tie", "new_measure", "wait:oops", "note:sX:fY", "measure:triplet_feel:1"])
    assert "new_measure" not in stripped
    assert "measure:triplet_feel:1" not in stripped


def test_drop_incompatible_ties_removes_only_the_tie():
    assert drop_incompatible_ties(["note:s1:f7", "nfx:tie", "wait:960"], {1: "note:s1:f5"}) == ["note:s1:f7", "wait:960"]
    tokens = ["note:s1:f5", "nfx:tie", "wait:960"]
    assert drop_incompatible_ties(tokens, {1: "note:s1:f5"}) == tokens


def test_a_note_held_across_a_barline_counts_once():
    reference = "tempo:120 start new_measure note:s3:f5 wait:3840 new_measure note:s3:f5 nfx:tie wait:1920 end"
    prediction = "tempo:120 start note:s3:f5 wait:5760 end"
    metrics = compute_eval_metrics([reference], [prediction], **METRIC_KWARGS)
    assert metrics["time_pitch_precision"] == 1.0
    assert metrics["time_pitch_recall"] == 1.0
