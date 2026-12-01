"""Unit tests for rse_looper.grader (parsing, math equivalence, repetition, paired stats)."""

import pytest

from rse_looper.grader import (
    answers_match,
    compare_paired_runs,
    detect_repetition,
    grade_math_output,
    paired_permutation_test,
)


def test_grades_nested_boxed_values_only_in_the_final_answer():
    thinking = r"<|message_model|><|content_thinking|>Tentative answer \boxed{99}."
    complete = thinking + r"<|content_text|>The answer is \boxed{\dfrac{1}{2}}.<|message_end|>"
    assert grade_math_output(complete, "0.5") == {
        "completed": True,
        "thinking_closed": True,
        "has_eos": True,
        "correct": True,
        "pred": r"\dfrac{1}{2}",
        "repetition": False,
    }
    assert grade_math_output(thinking, "99") == {
        "completed": False,
        "thinking_closed": False,
        "has_eos": False,
        "correct": False,
        "pred": None,
        "repetition": False,
    }


def test_math_equivalence_handles_latex_delimiters_and_distinct_values():
    assert answers_match("  \\left( 42 \\right)  ", "(42)")
    assert not answers_match("41", "42")


def test_repetition_detector_respects_the_fifth_occurrence_boundary():
    phrase = "wait let me double check this step again"
    assert detect_repetition(" ".join([phrase] * 5)) is True
    distinct = "now evaluate an independent input and write conclusion"
    assert detect_repetition(" ".join([phrase] * 4 + [distinct])) is False


def test_paired_stats_join_only_matching_ids_and_count_both_outcomes():
    base = [0] * 40 + [1] * 24
    edit = [1] * 20 + [0] * 20 + [1] * 22 + [0] * 2
    assert paired_permutation_test(base, base) == 1.0

    base_rows = [{"id": f"q{i}", "correct": bool(value)} for i, value in enumerate(base)]
    edit_rows = [{"id": f"q{i}", "correct": bool(value)} for i, value in enumerate(edit)]
    base_rows.insert(0, {"id": "base-only", "correct": True})
    edit_rows.append({"id": "edit-only", "correct": True})
    result = compare_paired_runs(base_rows, edit_rows[::-1])
    assert (result["n"], result["fixed"], result["broken"]) == (64, 20, 2)
    assert result["delta_pp"] == pytest.approx(28.125, abs=0.01)
    lower, upper = result["ci_95_pp"]
    assert 0.0 < lower <= result["delta_pp"] <= upper
    assert result["p_value"] < 0.001
