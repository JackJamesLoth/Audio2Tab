import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from eval import (
    compute_note_detection_metrics,
    rewrite_notes_with_fret_prior,
    rewrite_predictions_with_fret_prior,
)


def test_fret_prior_rewrites_note_tokens_by_main_pitch():
    rewritten = rewrite_notes_with_fret_prior(
        "tempo:120 note:s2:f6 nfx:hammer wait:480 note:s1:f0 end",
        fret_prior={64: "note:s3:f9"},
    )

    assert rewritten == "tempo:120 note:s2:f6 nfx:hammer wait:480 note:s3:f9 end"


def test_fret_prior_uses_fallback_when_main_pitch_is_missing():
    rewritten = rewrite_notes_with_fret_prior(
        "tempo:120 note:s2:f10 wait:480 note:s1:f0 end",
        fret_prior={64: "note:s3:f9"},
        fallback_fret_prior={64: "note:s1:f0", 69: "note:s2:f10"},
    )

    assert rewritten == "tempo:120 note:s2:f10 wait:480 note:s3:f9 end"


def test_fret_prior_leaves_missing_pitch_and_malformed_note_unchanged():
    rewritten = rewrite_notes_with_fret_prior(
        "tempo:120 note:s2:f6 wait:480 note:sx:bad nfx:dead end",
        fret_prior={64: "note:s3:f9"},
    )

    assert rewritten == "tempo:120 note:s2:f6 wait:480 note:sx:bad nfx:dead end"


def test_missing_fret_prior_returns_predictions_unchanged():
    predictions = ["tempo:120 note:s1:f0 end"]

    assert rewrite_predictions_with_fret_prior(predictions, None) == predictions


def test_predictions_only_rewrite_changes_string_fret_metrics_not_references():
    reference = "tempo:120 note:s1:f0 end"
    prediction = "tempo:120 note:s2:f5 end"

    baseline = compute_note_detection_metrics(
        references=[reference],
        predictions=[prediction],
        note_time_tolerance_ms=50.0,
        note_tick_tolerance=96,
    )
    rewritten_prediction = rewrite_notes_with_fret_prior(prediction, fret_prior={64: "note:s1:f0"})
    rewritten = compute_note_detection_metrics(
        references=[reference],
        predictions=[rewritten_prediction],
        note_time_tolerance_ms=50.0,
        note_tick_tolerance=96,
    )

    assert baseline["time_pitch_f1"] == 1.0
    assert baseline["time_string_fret_f1"] == 0.0
    assert rewritten["time_pitch_f1"] == 1.0
    assert rewritten["time_string_fret_f1"] == 1.0
