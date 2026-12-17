"""
Tests for the Study 1 questionnaire pairwise discrimination analysis.
"""

import pandas as pd

from analysis.analyse import (
    CONTRAST_QUESTIONNAIRES,
    QUESTIONNAIRE_RANGES,
    study1_questionnaire_pairwise_scores,
)

# ── Synthetic test data ──────────────────────────────────
# 2 participants with complete data across 3 vignettes.
SYNTHETIC_DATA = pd.DataFrame(
    {
        "participant_id": [
            "p1",
            "p1",
            "p1",
            "p2",
            "p2",
            "p2",
        ],
        "vignette_type": [
            "high_worry",
            "low_worry",
            "problem_solving",
            "high_worry",
            "low_worry",
            "problem_solving",
        ],
        "sticsa_cognitive": [35, 20, 22, 15, 14, 13],
        "pswq_total": [75, 45, 50, 30, 28, 25],
        "ptq_total": [70, 40, 42, 20, 18, 19],
        "rrs_total": [55, 35, 32, 18, 16, 15],
    }
)


class TestStudy1QuestionnairePairwiseScores:
    def test_returns_dataframe(self):
        """Should return a DataFrame."""
        result = study1_questionnaire_pairwise_scores(SYNTHETIC_DATA)
        assert isinstance(result, pd.DataFrame)

    def test_has_expected_columns(self):
        """Should contain all required columns."""
        result = study1_questionnaire_pairwise_scores(SYNTHETIC_DATA)
        required = {
            "participant_id",
            "questionnaire",
            "comparison_type",
            "target_score",
            "comparison_score",
            "raw_difference",
            "normalised_difference",
            "high_gt_comparison",
        }
        assert required.issubset(set(result.columns))

    def test_includes_only_contrast_questionnaires(self):
        """Should only include questionnaires listed in CONTRAST_QUESTIONNAIRES."""
        result = study1_questionnaire_pairwise_scores(SYNTHETIC_DATA)
        observed = set(result["questionnaire"].unique())
        assert observed == set(CONTRAST_QUESTIONNAIRES)

    def test_excludes_sticsa_total_and_somatic(self):
        """sticsa_total and sticsa_somatic should NOT appear."""
        result = study1_questionnaire_pairwise_scores(SYNTHETIC_DATA)
        observed = set(result["questionnaire"].unique())
        assert "sticsa_total" not in observed
        assert "sticsa_somatic" not in observed

    def test_long_format(self):
        """Should have one row per participant per questionnaire per comparison type."""
        result = study1_questionnaire_pairwise_scores(SYNTHETIC_DATA)
        n_participants = SYNTHETIC_DATA["participant_id"].nunique()
        n_qs = len(CONTRAST_QUESTIONNAIRES)
        n_comparisons = 2  # high_vs_low, high_vs_problem_solving
        assert len(result) == n_participants * n_qs * n_comparisons

    def test_comparison_type_values(self):
        """comparison_type should only contain the two expected values."""
        result = study1_questionnaire_pairwise_scores(SYNTHETIC_DATA)
        observed = set(result["comparison_type"].unique())
        assert observed == {"high_vs_low", "high_vs_problem_solving"}

    def test_correct_raw_difference_high_vs_low(self):
        """high_vs_low raw_difference should be high_worry - low_worry."""
        result = study1_questionnaire_pairwise_scores(SYNTHETIC_DATA)
        # p1, pswq_total => 75 - 45 = 30
        row = result[
            (result["participant_id"] == "p1")
            & (result["questionnaire"] == "pswq_total")
            & (result["comparison_type"] == "high_vs_low")
        ].iloc[0]
        assert row["target_score"] == 75.0
        assert row["comparison_score"] == 45.0
        assert abs(row["raw_difference"] - 30.0) < 1e-4

    def test_correct_raw_difference_high_vs_problem(self):
        """high_vs_problem_solving raw_difference should be high_worry - problem_solving."""
        result = study1_questionnaire_pairwise_scores(SYNTHETIC_DATA)
        # p1, pswq_total => 75 - 50 = 25
        row = result[
            (result["participant_id"] == "p1")
            & (result["questionnaire"] == "pswq_total")
            & (result["comparison_type"] == "high_vs_problem_solving")
        ].iloc[0]
        assert row["target_score"] == 75.0
        assert row["comparison_score"] == 50.0
        assert abs(row["raw_difference"] - 25.0) < 1e-4

    def test_normalised_difference_uses_theoretical_range(self):
        """Normalised difference should use the theoretical range."""
        result = study1_questionnaire_pairwise_scores(SYNTHETIC_DATA)
        # p1, pswq_total, high_vs_low => 30 / 64
        row = result[
            (result["participant_id"] == "p1")
            & (result["questionnaire"] == "pswq_total")
            & (result["comparison_type"] == "high_vs_low")
        ].iloc[0]
        expected_norm = 30.0 / QUESTIONNAIRE_RANGES["pswq_total"]
        assert abs(row["normalised_difference"] - expected_norm) < 1e-4

    def test_high_gt_comparison_true(self):
        """high_gt_comparison should be True when high_worry > comparison_score."""
        result = study1_questionnaire_pairwise_scores(SYNTHETIC_DATA)
        row = result[
            (result["participant_id"] == "p1")
            & (result["questionnaire"] == "pswq_total")
            & (result["comparison_type"] == "high_vs_low")
        ].iloc[0]
        assert row["high_gt_comparison"] == True  # noqa: E712

    def test_high_gt_comparison_false(self):
        """high_gt_comparison should be False when high_worry <= comparison_score."""
        # Make a case where comparison >= high_worry for p2, sticsa_cognitive
        data = SYNTHETIC_DATA.copy()
        # p2 sticsa_cognitive high_worry = 15, low_worry = 14, problem_solving = 13
        # Make low_worry > high_worry for p2 sticsa_cognitive
        data.loc[
            (data["participant_id"] == "p2")
            & (data["vignette_type"] == "low_worry")
            & (data["vignette_type"].notna()),
            "sticsa_cognitive",
        ] = 20
        result = study1_questionnaire_pairwise_scores(data)
        # Now p2 sticsa_cognitive high_worry (15) < low_worry (20) => False
        row = result[
            (result["participant_id"] == "p2")
            & (result["questionnaire"] == "sticsa_cognitive")
            & (result["comparison_type"] == "high_vs_low")
        ].iloc[0]
        assert row["high_gt_comparison"] == False  # noqa: E712

    def test_drops_missing_vignettes(self):
        """Rows with missing high_worry data should be excluded per questionnaire."""
        data = SYNTHETIC_DATA.copy()
        # Drop the high_worry row for p1
        data = data[
            ~(
                (data["participant_id"] == "p1")
                & (data["vignette_type"] == "high_worry")
            )
        ]
        result = study1_questionnaire_pairwise_scores(data)
        assert "p1" not in result["participant_id"].values
        assert "p2" in result["participant_id"].values
        # 1 participant × 4 questionnaires × 2 comparisons = 8 rows
        assert len(result) == 8
