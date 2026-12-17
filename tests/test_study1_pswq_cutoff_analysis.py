"""
Tests for the Study 1 PSWQ cutoff analysis helper.
"""

import numpy as np
import pandas as pd

from analysis.analyse import study1_pswq_cutoff_analysis

# ── Synthetic test data ──────────────────────────────────

SYNTHETIC_DATA = pd.DataFrame(
    {
        "participant_id": [
            "p1",
            "p2",
            "p3",
            "p4",
            "p1",
            "p2",
            "p3",
            "p1",
            "p2",
            "p3",
            "p4",
            "p5",
        ],
        "vignette_type": [
            "high_worry",
            "high_worry",
            "high_worry",
            "high_worry",
            "low_worry",
            "low_worry",
            "low_worry",
            "problem_solving",
            "problem_solving",
            "problem_solving",
            "problem_solving",
            "problem_solving",
        ],
        "pswq_total": [
            50,
            55,
            60,
            45,
            30,
            35,
            40,
            42,
            44,
            46,
            38,
            45,
        ],
    }
)

CUTOFF = 45


class TestStudy1PswqCutoffAnalysis:
    """Test suite for study1_pswq_cutoff_analysis()."""

    def test_returns_dataframe(self):
        """The helper should return a DataFrame."""
        result = study1_pswq_cutoff_analysis(SYNTHETIC_DATA, cutoff=CUTOFF)
        assert isinstance(result, pd.DataFrame)

    def test_has_expected_columns(self):
        """The result should contain all required columns."""
        result = study1_pswq_cutoff_analysis(SYNTHETIC_DATA, cutoff=CUTOFF)
        expected = {
            "analysis_type",
            "vignette_type",
            "vignette_label",
            "n",
            "cutoff",
        }
        assert expected.issubset(set(result.columns))

    def test_has_all_three_vignettes(self):
        """The result should include all 3 vignette types in VIGNETTE_ORDER."""
        result = study1_pswq_cutoff_analysis(SYNTHETIC_DATA, cutoff=CUTOFF)
        vignettes = result["vignette_type"].unique()
        assert set(vignettes) == {"high_worry", "low_worry", "problem_solving"}

    def test_has_both_analysis_types(self):
        """The result should include both mean_vs_cutoff and cutoff_proportion rows."""
        result = study1_pswq_cutoff_analysis(SYNTHETIC_DATA, cutoff=CUTOFF)
        types = result["analysis_type"].unique()
        assert set(types) == {"mean_vs_cutoff", "cutoff_proportion"}

    def test_total_row_count(self):
        """Should have 6 rows: 3 vignettes × 2 analysis types."""
        result = study1_pswq_cutoff_analysis(SYNTHETIC_DATA, cutoff=CUTOFF)
        assert len(result) == 6

    def test_proportion_uses_gte_cutoff(self):
        """cutoff_proportion should count pswq_total >= cutoff (not > cutoff)."""
        # Edge case: pswq_total == 45 should be counted as at_or_above
        result = study1_pswq_cutoff_analysis(SYNTHETIC_DATA, cutoff=CUTOFF)
        prop_rows = result[result["analysis_type"] == "cutoff_proportion"]

        # high_worry: [50, 55, 60, 45] => all 4 >= 45
        high_row = prop_rows[prop_rows["vignette_type"] == "high_worry"].iloc[0]
        assert high_row["n_at_or_above_cutoff"] == 4
        assert high_row["n"] == 4
        assert high_row["proportion_at_or_above_cutoff"] == 1.0

        # low_worry: [30, 35, 40] => 0 of 3 >= 45
        low_row = prop_rows[prop_rows["vignette_type"] == "low_worry"].iloc[0]
        assert low_row["n_at_or_above_cutoff"] == 0
        assert low_row["n"] == 3

    def test_mean_vs_cutoff_has_t_and_p(self):
        """mean_vs_cutoff rows should include t-statistic and p-value."""
        result = study1_pswq_cutoff_analysis(SYNTHETIC_DATA, cutoff=CUTOFF)
        mean_rows = result[result["analysis_type"] == "mean_vs_cutoff"]
        for _, row in mean_rows.iterrows():
            assert pd.notna(row["t"])
            assert pd.notna(row["p_unc"])
            assert pd.notna(row["dof"])
            assert pd.notna(row["mean_pswq_total"])

    def test_drops_nan_pswq(self):
        """Rows with NaN pswq_total should be excluded from calculations."""
        data_with_nan = SYNTHETIC_DATA.copy()
        data_with_nan.loc[0, "pswq_total"] = np.nan  # high_worry now has 3 valid
        result = study1_pswq_cutoff_analysis(data_with_nan, cutoff=CUTOFF)
        high_mean = result[
            (result["vignette_type"] == "high_worry")
            & (result["analysis_type"] == "mean_vs_cutoff")
        ].iloc[0]
        assert high_mean["n"] == 3  # was 4, now 3

    def test_mean_vs_cutoff_mean_difference(self):
        """mean_difference_from_cutoff should equal mean - cutoff."""
        result = study1_pswq_cutoff_analysis(SYNTHETIC_DATA, cutoff=CUTOFF)
        mean_rows = result[result["analysis_type"] == "mean_vs_cutoff"]
        for _, row in mean_rows.iterrows():
            expected_diff = row["mean_pswq_total"] - row["cutoff"]
            assert abs(row["mean_difference_from_cutoff"] - expected_diff) < 1e-10

    # ── Bayes factor tests ─────────────────────────────────

    def test_has_bf_columns(self):
        """The result should contain bf10 and bf01 columns."""
        result = study1_pswq_cutoff_analysis(SYNTHETIC_DATA, cutoff=CUTOFF)
        assert "bf10" in result.columns
        assert "bf01" in result.columns

    def test_mean_rows_have_bf_values(self):
        """mean_vs_cutoff rows should have non-null BF values."""
        result = study1_pswq_cutoff_analysis(SYNTHETIC_DATA, cutoff=CUTOFF)
        mean_rows = result[result["analysis_type"] == "mean_vs_cutoff"]
        for _, row in mean_rows.iterrows():
            assert pd.notna(row["bf10"])
            assert pd.notna(row["bf01"])

    def test_proportion_rows_have_null_bf(self):
        """cutoff_proportion rows should have null BF values."""
        result = study1_pswq_cutoff_analysis(SYNTHETIC_DATA, cutoff=CUTOFF)
        prop_rows = result[result["analysis_type"] == "cutoff_proportion"]
        for _, row in prop_rows.iterrows():
            assert pd.isna(row["bf10"])
            assert pd.isna(row["bf01"])

    def test_bf_positive(self):
        """BF values should be positive."""
        result = study1_pswq_cutoff_analysis(SYNTHETIC_DATA, cutoff=CUTOFF)
        mean_rows = result[result["analysis_type"] == "mean_vs_cutoff"]
        for _, row in mean_rows.iterrows():
            assert row["bf10"] > 0
            assert row["bf01"] > 0

    def test_bf01_is_reciprocal(self):
        """bf01 should be approximately 1 / bf10."""
        result = study1_pswq_cutoff_analysis(SYNTHETIC_DATA, cutoff=CUTOFF)
        mean_rows = result[result["analysis_type"] == "mean_vs_cutoff"]
        for _, row in mean_rows.iterrows():
            assert abs(row["bf01"] - 1.0 / row["bf10"]) < 1e-3

    # ── Bayesian posterior tests ────────────────────────────

    def test_has_posterior_columns(self):
        """The result should contain Bayesian posterior columns."""
        result = study1_pswq_cutoff_analysis(SYNTHETIC_DATA, cutoff=CUTOFF)
        expected = {
            "posterior_mean",
            "posterior_ci_low",
            "posterior_ci_high",
            "p_mu_ge_cutoff",
            "p_mu_lt_cutoff",
        }
        assert expected.issubset(set(result.columns))

    def test_mean_rows_have_posterior_values(self):
        """mean_vs_cutoff rows should have non-null Bayesian values."""
        result = study1_pswq_cutoff_analysis(SYNTHETIC_DATA, cutoff=CUTOFF)
        mean_rows = result[result["analysis_type"] == "mean_vs_cutoff"]
        for _, row in mean_rows.iterrows():
            assert pd.notna(row["posterior_mean"])
            assert pd.notna(row["posterior_ci_low"])
            assert pd.notna(row["posterior_ci_high"])
            assert pd.notna(row["p_mu_ge_cutoff"])
            assert pd.notna(row["p_mu_lt_cutoff"])

    def test_proportion_rows_have_null_posterior(self):
        """cutoff_proportion rows should have null Bayesian posterior columns."""
        result = study1_pswq_cutoff_analysis(SYNTHETIC_DATA, cutoff=CUTOFF)
        prop_rows = result[result["analysis_type"] == "cutoff_proportion"]
        for _, row in prop_rows.iterrows():
            assert pd.isna(row["posterior_mean"])
            assert pd.isna(row["posterior_ci_low"])
            assert pd.isna(row["posterior_ci_high"])
            assert pd.isna(row["p_mu_ge_cutoff"])
            assert pd.isna(row["p_mu_lt_cutoff"])

    def test_posterior_mean_equals_sample_mean(self):
        """posterior_mean should equal mean_pswq_total."""
        result = study1_pswq_cutoff_analysis(SYNTHETIC_DATA, cutoff=CUTOFF)
        mean_rows = result[result["analysis_type"] == "mean_vs_cutoff"]
        for _, row in mean_rows.iterrows():
            assert abs(row["posterior_mean"] - row["mean_pswq_total"]) < 1e-4

    def test_posterior_ci_ordered(self):
        """Credible interval should be ordered: ci_low <= mean <= ci_high."""
        result = study1_pswq_cutoff_analysis(SYNTHETIC_DATA, cutoff=CUTOFF)
        mean_rows = result[result["analysis_type"] == "mean_vs_cutoff"]
        for _, row in mean_rows.iterrows():
            assert row["posterior_ci_low"] <= row["posterior_mean"]
            assert row["posterior_mean"] <= row["posterior_ci_high"]

    def test_posterior_probabilities_sum_to_one(self):
        """p_mu_ge_cutoff + p_mu_lt_cutoff should approximately equal 1."""
        result = study1_pswq_cutoff_analysis(SYNTHETIC_DATA, cutoff=CUTOFF)
        mean_rows = result[result["analysis_type"] == "mean_vs_cutoff"]
        for _, row in mean_rows.iterrows():
            assert abs(row["p_mu_ge_cutoff"] + row["p_mu_lt_cutoff"] - 1.0) < 1e-4

    def test_posterior_probabilities_in_range(self):
        """Posterior probabilities should be between 0 and 1."""
        result = study1_pswq_cutoff_analysis(SYNTHETIC_DATA, cutoff=CUTOFF)
        mean_rows = result[result["analysis_type"] == "mean_vs_cutoff"]
        for _, row in mean_rows.iterrows():
            assert 0 <= row["p_mu_ge_cutoff"] <= 1
            assert 0 <= row["p_mu_lt_cutoff"] <= 1

    def test_high_worry_higher_posterior_prob(self):
        """high_worry should have higher p_mu_ge_cutoff than low_worry in synthetic data."""
        result = study1_pswq_cutoff_analysis(SYNTHETIC_DATA, cutoff=CUTOFF)
        high_row = result[
            (result["vignette_type"] == "high_worry")
            & (result["analysis_type"] == "mean_vs_cutoff")
        ].iloc[0]
        low_row = result[
            (result["vignette_type"] == "low_worry")
            & (result["analysis_type"] == "mean_vs_cutoff")
        ].iloc[0]
        assert high_row["p_mu_ge_cutoff"] > low_row["p_mu_ge_cutoff"]
