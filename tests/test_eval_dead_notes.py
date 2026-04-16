import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from eval import compute_note_detection_metrics, extract_note_events_from_text


def test_extract_note_events_attaches_dead_fx_to_current_note_only():
    events = extract_note_events_from_text(
        "measure:4/4 note:s1:f3 nfx:dead wait:480 note:s2:f5 new_measure note:s3:f7 nfx:palm_mute end",
        allow_malformed=False,
    )

    assert len(events) == 3
    assert events[0].has_dead_fx is True
    assert events[0].nfx_tokens == ("nfx:dead",)
    assert events[1].has_dead_fx is False
    assert events[1].nfx_tokens == ()
    assert events[2].has_dead_fx is False
    assert events[2].nfx_tokens == ("nfx:palm_mute",)


def test_dead_note_pitch_matches_even_when_pitch_differs():
    metrics = compute_note_detection_metrics(
        references=["measure:4/4 note:s1:f3 nfx:dead end"],
        predictions=["measure:4/4 note:s6:f10 nfx:dead end"],
        note_time_tolerance_ms=50.0,
        note_tick_tolerance=96,
    )

    assert metrics["time_pitch_f1"] == 1.0
    assert metrics["tick_pitch_f1"] == 1.0
    assert metrics["time_string_fret_f1"] == 0.0
    assert metrics["tick_string_fret_f1"] == 0.0


def test_dead_note_string_fret_still_requires_same_position():
    metrics = compute_note_detection_metrics(
        references=["measure:4/4 note:s1:f3 nfx:dead end"],
        predictions=["measure:4/4 note:s1:f3 nfx:dead end"],
        note_time_tolerance_ms=50.0,
        note_tick_tolerance=96,
    )

    assert metrics["time_string_fret_f1"] == 1.0
    assert metrics["tick_string_fret_f1"] == 1.0


def test_dead_note_mismatch_vs_normal_note_is_incorrect():
    dead_reference = compute_note_detection_metrics(
        references=["measure:4/4 note:s1:f3 nfx:dead end"],
        predictions=["measure:4/4 note:s1:f3 end"],
        note_time_tolerance_ms=50.0,
        note_tick_tolerance=96,
    )
    dead_prediction = compute_note_detection_metrics(
        references=["measure:4/4 note:s1:f3 end"],
        predictions=["measure:4/4 note:s1:f3 nfx:dead end"],
        note_time_tolerance_ms=50.0,
        note_tick_tolerance=96,
    )

    for metrics in (dead_reference, dead_prediction):
        assert metrics["time_pitch_f1"] == 0.0
        assert metrics["tick_pitch_f1"] == 0.0
        assert metrics["time_string_fret_f1"] == 0.0
        assert metrics["tick_string_fret_f1"] == 0.0


def test_normal_note_matching_behavior_is_preserved():
    metrics = compute_note_detection_metrics(
        references=["measure:4/4 note:s1:f3 end"],
        predictions=["measure:4/4 note:s1:f3 end"],
        note_time_tolerance_ms=50.0,
        note_tick_tolerance=96,
    )

    assert metrics["time_pitch_f1"] == 1.0
    assert metrics["tick_pitch_f1"] == 1.0
    assert metrics["time_string_fret_f1"] == 1.0
    assert metrics["tick_string_fret_f1"] == 1.0


def test_malformed_prediction_still_returns_zero_matches():
    metrics = compute_note_detection_metrics(
        references=["measure:4/4 note:s1:f3 nfx:dead end"],
        predictions=["measure:4/4 note:s1:f3 wait:not_an_int end"],
        note_time_tolerance_ms=50.0,
        note_tick_tolerance=96,
    )

    assert metrics["time_pitch_f1"] == 0.0
    assert metrics["tick_pitch_f1"] == 0.0
    assert metrics["time_string_fret_f1"] == 0.0
    assert metrics["tick_string_fret_f1"] == 0.0
