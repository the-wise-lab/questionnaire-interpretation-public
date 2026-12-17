"""
Tests for the Study 1 PSWQ item-level pairwise discrimination analysis.
"""

import pandas as pd
import matplotlib.pyplot as plt

from analysis.analyse import (
    PSWQ_ITEM_COLS,
    plot_study1_pswq_item_discrimination,
    PSWQ_ITEM_RANGE,
    study1_pswq_item_pairwise_scores,
)

# Synthetic test data with 2 participants and 2 PSWQ items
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
        "pswq_item_01": [5, 3, 3, 2, 2, 2],
        "pswq_item_02": [4, 2, 2, 3, 3, 3],
    }
)


class TestStudy1PswqItemPairwiseScores:
    def test_returns_dataframe(self):
        result = study1_pswq_item_pairwise_scores(SYNTHETIC_DATA)
        assert isinstance(result, pd.DataFrame)

    def test_has_expected_columns(self):
        result = study1_pswq_item_pairwise_scores(SYNTHETIC_DATA)
        required = {
            "participant_id",
            "item",
            "comparison_type",
            "target_score",
            "comparison_score",
            "raw_difference",
            "normalised_difference",
            "high_gt_comparison",
        }
        assert required.issubset(set(result.columns))

    def test_includes_expected_items(self):
        result = study1_pswq_item_pairwise_scores(SYNTHETIC_DATA)
        observed = set(result["item"].unique())
        assert "pswq_item_01" in observed
        assert "pswq_item_02" in observed

    def test_comparison_type_values(self):
        result = study1_pswq_item_pairwise_scores(SYNTHETIC_DATA)
        observed = set(result["comparison_type"].unique())
        assert observed == {"high_vs_somatic", "high_vs_problem_solving"}

    def test_correct_raw_difference_high_vs_somatic(self):
        result = study1_pswq_item_pairwise_scores(SYNTHETIC_DATA)
        # p1, pswq_item_01 => 5 - 3 = 2
        row = result[
            (result["participant_id"] == "p1")
            & (result["item"] == "pswq_item_01")
            & (result["comparison_type"] == "high_vs_somatic")
        ].iloc[0]
        assert row["raw_difference"] == 2.0

    def test_correct_raw_difference_high_vs_problem(self):
        result = study1_pswq_item_pairwise_scores(SYNTHETIC_DATA)
        # p1, pswq_item_01 => 5 - 3 = 2
        row = result[
            (result["participant_id"] == "p1")
            & (result["item"] == "pswq_item_01")
            & (result["comparison_type"] == "high_vs_problem_solving")
        ].iloc[0]
        assert row["raw_difference"] == 2.0

    def test_normalised_difference_uses_item_range(self):
        result = study1_pswq_item_pairwise_scores(SYNTHETIC_DATA)
        # p1, pswq_item_01, high_vs_somatic => 2 / 4 = 0.5
        row = result[
            (result["participant_id"] == "p1")
            & (result["item"] == "pswq_item_01")
            & (result["comparison_type"] == "high_vs_somatic")
        ].iloc[0]
        expected_norm = 2.0 / PSWQ_ITEM_RANGE
        assert abs(row["normalised_difference"] - expected_norm) < 1e-4

    def test_drops_missing_vignettes(self):
        data = SYNTHETIC_DATA.copy()
        # Drop the high_worry row for p1
        data = data[
            ~(
                (data["participant_id"] == "p1")
                & (data["vignette_type"] == "high_worry")
            )
        ]
        result = study1_pswq_item_pairwise_scores(data)
        assert "p1" not in result["participant_id"].values
        assert "p2" in result["participant_id"].values


class TestStudy1PswqItemDiscriminationPlot:
    def test_orders_items_by_mean_discriminability(self, tmp_path, monkeypatch):
        summary = pd.DataFrame(
            [
                {
                    "item": "pswq_item_01",
                    "item_text": "Item 1",
                    "comparison_type": "high_vs_somatic",
                    "mean_normalised_difference": 0.20,
                    "dz": 0.5,
                    "ci_low": 0.10,
                    "ci_high": 0.30,
                },
                {
                    "item": "pswq_item_02",
                    "item_text": "Item 2",
                    "comparison_type": "high_vs_somatic",
                    "mean_normalised_difference": 0.80,
                    "dz": 0.1,
                    "ci_low": 0.70,
                    "ci_high": 0.90,
                },
                {
                    "item": "pswq_item_01",
                    "item_text": "Item 1",
                    "comparison_type": "high_vs_problem_solving",
                    "mean_normalised_difference": 0.40,
                    "dz": 0.3,
                    "ci_low": 0.30,
                    "ci_high": 0.50,
                },
                {
                    "item": "pswq_item_02",
                    "item_text": "Item 2",
                    "comparison_type": "high_vs_problem_solving",
                    "mean_normalised_difference": 0.10,
                    "dz": 0.9,
                    "ci_low": 0.00,
                    "ci_high": 0.20,
                },
            ]
        )

        captured = []
        original_set_yticklabels = plt.Axes.set_yticklabels

        def record_yticklabels(self, labels, *args, **kwargs):
            captured.append(list(labels))
            return original_set_yticklabels(self, labels, *args, **kwargs)

        monkeypatch.setattr(plt.Axes, "set_yticklabels", record_yticklabels)

        plot_study1_pswq_item_discrimination(summary, tmp_path)

        assert captured[0][0].startswith("2.")
        assert captured[0][1].startswith("1.")
        assert captured[1][0].startswith("1.")
        assert captured[1][1].startswith("2.")
