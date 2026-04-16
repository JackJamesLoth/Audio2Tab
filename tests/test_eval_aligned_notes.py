import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import eval as eval_module
from eval import compute_aligned_note_detection_metrics, compute_note_detection_metrics


def test_aligned_metrics_perfect_match_is_one():
    metrics = compute_aligned_note_detection_metrics(
        references=["tempo:120 note:s1:f3 wait:480 note:s2:f5 end"],
        predictions=["tempo:120 note:s1:f3 wait:480 note:s2:f5 end"],
        aligned_note_duration_tick_tolerance=96,
    )

    assert metrics["aligned_pitch_f1"] == 1.0
    assert metrics["aligned_string_fret_f1"] == 1.0
    assert metrics["aligned_pitch_rhythm"] == 1.0
    assert metrics["aligned_string_fret_rhythm"] == 1.0
    assert metrics["aligned_pitch_duration_f1"] == 1.0
    assert metrics["aligned_string_fret_duration_f1"] == 1.0


def test_aligned_metrics_extra_prediction_reduces_precision_only():
    metrics = compute_aligned_note_detection_metrics(
        references=["tempo:120 note:s1:f3 end"],
        predictions=["tempo:120 note:s1:f3 wait:480 note:s2:f5 end"],
        aligned_note_duration_tick_tolerance=96,
    )

    assert metrics["aligned_pitch_precision"] == 0.5
    assert metrics["aligned_pitch_recall"] == 1.0
    assert metrics["aligned_pitch_f1"] == 2.0 / 3.0
    assert metrics["aligned_pitch_duration_precision"] == 0.0
    assert metrics["aligned_pitch_duration_recall"] == 0.0
    assert metrics["aligned_pitch_duration_f1"] == 0.0


def test_aligned_metrics_missing_prediction_reduces_recall_only():
    metrics = compute_aligned_note_detection_metrics(
        references=["tempo:120 note:s1:f3 wait:480 note:s2:f5 end"],
        predictions=["tempo:120 note:s1:f3 end"],
        aligned_note_duration_tick_tolerance=96,
    )

    assert metrics["aligned_pitch_precision"] == 1.0
    assert metrics["aligned_pitch_recall"] == 0.5
    assert metrics["aligned_pitch_f1"] == 2.0 / 3.0
    assert metrics["aligned_pitch_duration_precision"] == 0.0
    assert metrics["aligned_pitch_duration_recall"] == 0.0
    assert metrics["aligned_pitch_duration_f1"] == 0.0


def test_aligned_pitch_can_match_when_string_fret_differs():
    metrics = compute_aligned_note_detection_metrics(
        references=["tempo:120 note:s1:f5 end"],
        predictions=["tempo:120 note:s2:f10 end"],
        aligned_note_duration_tick_tolerance=96,
    )

    assert metrics["aligned_pitch_f1"] == 1.0
    assert metrics["aligned_string_fret_f1"] == 0.0
    assert metrics["aligned_pitch_rhythm"] == 1.0
    assert metrics["aligned_string_fret_rhythm"] == 0.0
    assert metrics["aligned_pitch_duration_f1"] == 1.0
    assert metrics["aligned_string_fret_duration_f1"] == 0.0


def test_duration_variants_drop_when_durations_do_not_match():
    metrics = compute_aligned_note_detection_metrics(
        references=["tempo:120 note:s1:f3 wait:480 note:s2:f5 end"],
        predictions=["tempo:120 note:s1:f3 wait:240 note:s2:f5 end"],
        aligned_note_duration_tick_tolerance=96,
    )

    assert metrics["aligned_pitch_f1"] == 1.0
    assert metrics["aligned_string_fret_f1"] == 1.0
    assert metrics["aligned_pitch_rhythm"] == 0.75
    assert metrics["aligned_string_fret_rhythm"] == 0.75
    assert metrics["aligned_pitch_duration_f1"] == 0.5
    assert metrics["aligned_string_fret_duration_f1"] == 0.5


def test_rhythm_scores_allow_duration_difference_within_100ms():
    metrics = compute_aligned_note_detection_metrics(
        references=["tempo:120 note:s1:f3 wait:480 note:s2:f5 end"],
        predictions=["tempo:120 note:s1:f3 wait:420 note:s2:f5 end"],
        aligned_note_duration_tick_tolerance=96,
    )

    assert metrics["aligned_pitch_rhythm"] == 1.0
    assert metrics["aligned_string_fret_rhythm"] == 1.0


def test_rhythm_scores_decay_above_100ms_window():
    metrics = compute_aligned_note_detection_metrics(
        references=["tempo:120 note:s1:f3 wait:480 note:s2:f5 end"],
        predictions=["tempo:120 note:s1:f3 wait:240 note:s2:f5 end"],
        aligned_note_duration_tick_tolerance=96,
    )

    assert metrics["aligned_pitch_rhythm"] == 0.75
    assert metrics["aligned_string_fret_rhythm"] == 0.75


def test_aligned_dead_note_semantics_match_existing_identity_rules():
    metrics = compute_aligned_note_detection_metrics(
        references=["tempo:120 note:s1:f3 nfx:dead end"],
        predictions=["tempo:120 note:s6:f10 nfx:dead end"],
        aligned_note_duration_tick_tolerance=96,
    )

    assert metrics["aligned_pitch_f1"] == 1.0
    assert metrics["aligned_string_fret_f1"] == 0.0
    assert metrics["aligned_pitch_rhythm"] == 1.0
    assert metrics["aligned_string_fret_rhythm"] == 0.0
    assert metrics["aligned_pitch_duration_f1"] == 1.0
    assert metrics["aligned_string_fret_duration_f1"] == 0.0


def test_aligned_metrics_ignore_non_note_goat_tokens():
    metrics = compute_aligned_note_detection_metrics(
        references=[
            "downtune:-12 tempo:120 start new_measure measure:repeat_open "
            "note:s3:f2 nfx:slide:1 bfx:vibrato wait:480 note:s5:f3 end"
        ],
        predictions=[
            "downtune:-12 tempo:120 start new_measure measure:repeat_open "
            "note:s3:f2 nfx:slide:1 bfx:vibrato wait:480 note:s5:f3 end"
        ],
        aligned_note_duration_tick_tolerance=96,
    )

    assert metrics["aligned_pitch_f1"] == 1.0
    assert metrics["aligned_string_fret_f1"] == 1.0
    assert metrics["aligned_pitch_rhythm"] == 1.0
    assert metrics["aligned_string_fret_rhythm"] == 1.0
    assert metrics["aligned_pitch_duration_f1"] == 1.0
    assert metrics["aligned_string_fret_duration_f1"] == 1.0


def test_aligned_malformed_prediction_returns_zero_matches():
    metrics = compute_aligned_note_detection_metrics(
        references=["tempo:120 note:s1:f3 nfx:dead end"],
        predictions=["tempo:120 note:s1:f3 wait:not_an_int end"],
        aligned_note_duration_tick_tolerance=96,
    )

    assert metrics["aligned_pitch_f1"] == 0.0
    assert metrics["aligned_string_fret_f1"] == 0.0
    assert metrics["aligned_pitch_rhythm"] == 0.0
    assert metrics["aligned_string_fret_rhythm"] == 0.0
    assert metrics["aligned_pitch_duration_f1"] == 0.0
    assert metrics["aligned_string_fret_duration_f1"] == 0.0


def test_aligned_empty_sequence_edge_cases_are_stable():
    empty_empty = compute_aligned_note_detection_metrics(
        references=[""],
        predictions=[""],
        aligned_note_duration_tick_tolerance=96,
    )
    empty_prediction = compute_aligned_note_detection_metrics(
        references=["tempo:120 note:s1:f3 end"],
        predictions=[""],
        aligned_note_duration_tick_tolerance=96,
    )

    assert empty_empty["aligned_pitch_f1"] == 0.0
    assert empty_empty["aligned_string_fret_f1"] == 0.0
    assert empty_empty["aligned_pitch_rhythm"] == 0.0
    assert empty_empty["aligned_string_fret_rhythm"] == 0.0
    assert empty_empty["aligned_pitch_duration_f1"] == 0.0
    assert empty_empty["aligned_string_fret_duration_f1"] == 0.0
    assert empty_prediction["aligned_pitch_f1"] == 0.0
    assert empty_prediction["aligned_string_fret_f1"] == 0.0
    assert empty_prediction["aligned_pitch_rhythm"] == 0.0
    assert empty_prediction["aligned_string_fret_rhythm"] == 0.0
    assert empty_prediction["aligned_pitch_duration_f1"] == 0.0
    assert empty_prediction["aligned_string_fret_duration_f1"] == 0.0


def test_aligned_metrics_fallback_to_trivial_alignment_when_matcher_fails():
    class FailingMatcher:
        def __call__(self, score_note_array, performance_note_array):
            raise IndexError("synthetic parangonar failure")

    original_getter = eval_module.get_dual_dtw_note_matcher
    eval_module.get_dual_dtw_note_matcher = lambda: FailingMatcher()
    try:
        metrics = compute_aligned_note_detection_metrics(
            references=["tempo:120 note:s1:f3 wait:480 note:s2:f5 end"],
            predictions=["tempo:120 note:s1:f3 wait:240 note:s2:f5 end"],
            aligned_note_duration_tick_tolerance=96,
        )
    finally:
        eval_module.get_dual_dtw_note_matcher = original_getter

    assert metrics["aligned_pitch_f1"] == 1.0
    assert metrics["aligned_string_fret_f1"] == 1.0
    assert metrics["aligned_pitch_rhythm"] == 0.75
    assert metrics["aligned_string_fret_rhythm"] == 0.75
    assert metrics["aligned_pitch_duration_f1"] == 0.5
    assert metrics["aligned_string_fret_duration_f1"] == 0.5


def test_existing_greedy_metrics_remain_unchanged():
    metrics = compute_note_detection_metrics(
        references=["tempo:120 note:s1:f3 nfx:dead end"],
        predictions=["tempo:120 note:s6:f10 nfx:dead end"],
        note_time_tolerance_ms=50.0,
        note_tick_tolerance=96,
    )

    assert metrics["time_pitch_f1"] == 1.0
    assert metrics["tick_pitch_f1"] == 1.0
    assert metrics["time_string_fret_f1"] == 0.0
    assert metrics["tick_string_fret_f1"] == 0.0
