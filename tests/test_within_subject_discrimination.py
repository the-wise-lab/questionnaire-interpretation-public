"""
Tests for the Study 1 within-subject discrimination analysis, using
hand-worked tie cases.
"""

import pandas as pd
import pytest

from analysis.analyse import (
    CONTRAST_QUESTIONNAIRES,
    study1_within_subject_discrimination,
    study1_within_subject_scores,
)

# (high_worry, problem_solving, low_worry) scores for each participant.
PARTICIPANT_SCORES = {
    "clean": (30, 20, 10),  # correct order
    "hw_equals_lw": (20, 30, 20),  # High Worry ties Low Worry, Problem Solving highest
    "hw_equals_ps": (30, 30, 10),  # High Worry ties Problem Solving, both above Low Worry
    "three_way_tie": (10, 10, 10),
}


def make_data(scores: dict) -> pd.DataFrame:
    """Build Study 1 data in which all four questionnaires share the same scores."""
    rows = []
    for pid, (hw, ps, lw) in scores.items():
        for vignette, score in zip(
            ["high_worry", "problem_solving", "low_worry"], (hw, ps, lw)
        ):
            row = {"participant_id": pid, "vignette_type": vignette}
            row.update({q: score for q in CONTRAST_QUESTIONNAIRES})
            rows.append(row)
    return pd.DataFrame(rows)


def test_tie_rules_and_rank_table(tmp_path):
    scores = study1_within_subject_scores(make_data(PARTICIPANT_SCORES))
    by_pid = scores[scores["questionnaire"] == "pswq_total"].set_index("participant_id")

    # Expected values worked out by hand, in the order of PARTICIPANT_SCORES:
    # HW vs LW, HW vs PS, PS vs LW, HW highest, PS middle, LW lowest, full order.
    expected = {
        "clean": [1, 1, 1, 1, 1, 1, 1],
        "hw_equals_lw": [0.5, 0, 1, 0, 0, 0.5, 0],
        "hw_equals_ps": [1, 0.5, 1, 0.5, 0.5, 1, 0],
        "three_way_tie": [0.5, 0.5, 0.5, 1 / 3, 1 / 3, 1 / 3, 0],
    }
    metric_cols = list(by_pid.columns[1:8])
    for pid, values in expected.items():
        assert by_pid.loc[pid, metric_cols].tolist() == pytest.approx(values), pid

    # Every participant's rank weights sum to 1 across ranks for each vignette.
    for vignette in ["high_worry", "problem_solving", "low_worry"]:
        rank_cols = [f"weight_{vignette}_rank_{r}" for r in (1, 2, 3)]
        assert by_pid[rank_cols].sum(axis=1).tolist() == pytest.approx([1] * 4)

    # Mean High Worry row of the rank table: (clean, tie with LW, tie with PS, 3-way tie).
    study1_within_subject_discrimination(make_data(PARTICIPANT_SCORES), tmp_path)
    table = pd.read_csv(tmp_path / "study1_within_subject_rank_confusion.csv")
    hw_row = table[
        (table["questionnaire"] == "pswq_total") & (table["vignette_type"] == "high_worry")
    ].iloc[0]
    assert hw_row[["share_rank_1", "share_rank_2", "share_rank_3"]].tolist() == pytest.approx(
        [1.8333333 / 4, 1.3333333 / 4, 0.8333333 / 4]
    )
    assert hw_row["specificity"] == pytest.approx((1 + hw_row["sensitivity"]) / 2)


def test_incomplete_participant_raises():
    data = make_data(PARTICIPANT_SCORES)
    data = data[~((data["participant_id"] == "clean") & (data["vignette_type"] == "low_worry"))]
    with pytest.raises(ValueError, match="clean"):
        study1_within_subject_scores(data)
