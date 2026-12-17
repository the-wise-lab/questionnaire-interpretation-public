"""
Tests for PSWQ scoring, including per-item outputs.
"""

import numpy as np
import pytest

from analysis.scoring import check_attention, score_pswq


class TestScorePswq:
    def test_returns_total(self):
        items = {i: 3 for i in range(16)}
        result = score_pswq(items)
        assert "pswq_total" in result
        assert result["pswq_total"] == 16 * 3

    def test_returns_all_item_columns(self):
        items = {i: 3 for i in range(16)}
        result = score_pswq(items)
        for i in range(16):
            assert f"pswq_item_{i + 1:02d}" in result

    def test_reverse_scoring(self):
        # Reverse items are 1, 3, 8, 10, 11 (0-indexed: 0, 2, 7, 9, 10)
        items = {i: 1 for i in range(16)}
        result = score_pswq(items)
        # For non-reverse items, 1 stays 1. For reverse items, 1 -> 5.
        expected_total = (11 * 1) + (5 * 5)
        assert result["pswq_total"] == expected_total
        assert result["pswq_item_01"] == 5
        assert result["pswq_item_02"] == 1
        assert result["pswq_item_03"] == 5
        assert result["pswq_item_08"] == 5
        assert result["pswq_item_10"] == 5
        assert result["pswq_item_11"] == 5

    def test_missing_items_are_nan(self):
        items = {i: 3 for i in range(10)}
        result = score_pswq(items)
        assert np.isnan(result["pswq_item_16"])
        assert not np.isnan(result["pswq_item_01"])


class TestCheckAttention:
    # Responses are 0-indexed, as the task stores them. As pre-registered, only
    # the two most correct responses pass.
    @pytest.mark.parametrize(
        "questionnaire_id, response, passed",
        [
            ("pswq", 1, True),
            ("pswq", 2, False),
            ("ptq", 1, True),
            ("ptq", 2, False),
            ("rrs", 3, True),
            ("rrs", 2, False),
            ("rrs", None, False),  # missing counts as a failure
        ],
    )
    def test_only_two_most_correct_responses_pass(self, questionnaire_id, response, passed):
        data = {"attentionCheck": {"response": response}}
        assert check_attention(data, questionnaire_id) is passed
