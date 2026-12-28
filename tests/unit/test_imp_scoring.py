"""
Tests for imp_scoring module.

Tests the following fixes:
- 3.2: Sigmoid Z-score normalization (preserves ranking for exceptional compounds)
- 3.11: Distance score clipping to 0-1 range

Async functions (calculate_imp_score, calculate_pdb_evidence_score) tested with
AsyncMock httpx.AsyncClient. Pure math functions tested synchronously.
"""

import pytest
import numpy as np
import pandas as pd

from unittest.mock import patch, MagicMock, AsyncMock

import httpx

from backend.modules.imp_scoring import (
    calculate_efficiency_outlier_score,
    calculate_angle_score,
    calculate_distance_to_best_score,
    calculate_interference_score,
    calculate_imp_score,
    calculate_imp_score_phase1,
    calculate_pdb_evidence_score,
    create_detailed_pdb_summary,
    get_imp_score_breakdown,
    _build_component_scores,
    WEIGHT_EFFICIENCY,
    WEIGHT_DISTANCE,
    WEIGHT_ANGLE,
    WEIGHT_INTERFERENCE,
    WEIGHT_PDB,
    BASE_WEIGHT_WITHOUT_PDB,
)


@pytest.fixture
def mock_client():
    """Mock httpx.AsyncClient for async PDB tests."""
    return AsyncMock(spec=httpx.AsyncClient)


class TestEfficiencyOutlierScore:
    """Tests for calculate_efficiency_outlier_score function (fix for 3.2)."""

    def test_basic_calculation(self):
        """Test basic efficiency score calculation."""
        df = pd.DataFrame({
            'SEI': [8.0, 10.0, 12.0, 9.0, 11.0],
            'BEI': [20.0, 25.0, 30.0, 22.0, 28.0],
            'NSEI': [1.5, 2.0, 2.5, 1.8, 2.2],
            'NBEI': [0.3, 0.35, 0.4, 0.32, 0.38]
        })

        scores = calculate_efficiency_outlier_score(df)

        # All scores should be between 0 and 1
        assert all(scores >= 0)
        assert all(scores <= 1)

        # Higher values should have higher scores
        # Index 2 has highest values, should have highest score
        assert scores.iloc[2] == scores.max()

    def test_sigmoid_preserves_ranking(self):
        """Test that sigmoid normalization preserves ranking for exceptional compounds."""
        # Create data with an exceptional outlier (z-score > 3)
        df = pd.DataFrame({
            'SEI': [8.0, 9.0, 10.0, 11.0, 50.0],  # 50.0 is extreme outlier
            'BEI': [20.0, 22.0, 25.0, 28.0, 80.0],
            'NSEI': [1.5, 1.7, 2.0, 2.2, 5.0],
            'NBEI': [0.3, 0.32, 0.35, 0.38, 0.8]
        })

        scores = calculate_efficiency_outlier_score(df)

        # The exceptional outlier (index 4) should have the highest score
        assert scores.iloc[4] == scores.max()

        # Scores should be monotonically increasing (preserving ranking)
        for i in range(1, len(scores)):
            assert scores.iloc[i] >= scores.iloc[i-1], f"Ranking not preserved at index {i}"

    def test_sigmoid_vs_clip_behavior(self):
        """Test that sigmoid gives different scores to extreme outliers (vs hard clipping)."""
        # Create data with two extreme outliers
        df = pd.DataFrame({
            'SEI': [8.0, 9.0, 100.0, 200.0],  # Two extreme outliers
            'BEI': [20.0, 22.0, 100.0, 200.0],
            'NSEI': [1.5, 1.7, 10.0, 20.0],
            'NBEI': [0.3, 0.32, 1.0, 2.0]
        })

        scores = calculate_efficiency_outlier_score(df)

        # With sigmoid, the more extreme outlier should have a higher score
        # (With hard clipping at z=3, they would have the same score of 1.0)
        assert scores.iloc[3] > scores.iloc[2], \
            "Sigmoid should differentiate between extreme outliers"

    def test_handles_zero_std(self):
        """Test handling of zero standard deviation (all same values)."""
        df = pd.DataFrame({
            'SEI': [10.0, 10.0, 10.0],  # All same
            'BEI': [20.0, 20.0, 20.0],
            'NSEI': [2.0, 2.0, 2.0],
            'NBEI': [0.35, 0.35, 0.35]
        })

        scores = calculate_efficiency_outlier_score(df)

        # Should not raise error and should return valid scores
        assert len(scores) == 3
        assert all(scores >= 0)

    def test_handles_nan_values(self):
        """Test handling of NaN values in metrics."""
        df = pd.DataFrame({
            'SEI': [8.0, np.nan, 12.0],
            'BEI': [20.0, 25.0, np.nan],
            'NSEI': [1.5, 2.0, 2.5],
            'NBEI': [0.3, 0.35, 0.4]
        })

        # Should not raise error
        scores = calculate_efficiency_outlier_score(df)
        assert len(scores) == 3

    def test_negative_z_scores_map_to_zero(self):
        """Test that negative z-scores (below average) map to ~0."""
        df = pd.DataFrame({
            'SEI': [1.0, 5.0, 10.0, 15.0, 20.0],  # 1.0 is well below average
            'BEI': [5.0, 15.0, 25.0, 35.0, 45.0],
            'NSEI': [0.5, 1.0, 2.0, 3.0, 4.0],
            'NBEI': [0.1, 0.2, 0.35, 0.5, 0.6]
        })

        scores = calculate_efficiency_outlier_score(df)

        # Lowest value compound should have score close to 0
        assert scores.iloc[0] < 0.1


class TestAngleScore:
    """Tests for calculate_angle_score function."""

    def test_optimal_angle_gets_max_score(self):
        """Test that optimal angle (45 deg) gets score of 1.0."""
        angles = pd.Series([45.0])
        scores = calculate_angle_score(angles, optimal_angle=45.0)
        assert scores.iloc[0] == 1.0

    def test_deviation_reduces_score(self):
        """Test that deviation from optimal reduces score."""
        angles = pd.Series([0.0, 22.5, 45.0, 67.5, 90.0])
        scores = calculate_angle_score(angles, optimal_angle=45.0)

        # 45 deg should have highest score
        assert scores.iloc[2] == scores.max()

        # Symmetric deviations should have same score
        assert abs(scores.iloc[1] - scores.iloc[3]) < 0.01

    def test_clipping_to_zero_one(self):
        """Test that scores are clipped to 0-1 range."""
        angles = pd.Series([-10.0, 100.0, 45.0])
        scores = calculate_angle_score(angles, optimal_angle=45.0)

        assert all(scores >= 0)
        assert all(scores <= 1)


class TestDistanceScore:
    """Tests for calculate_distance_to_best_score function (fix for 3.11)."""

    def test_basic_calculation(self):
        """Test basic distance score calculation."""
        df = pd.DataFrame({
            'Modulus_SEI_BEI': [10.0, 20.0, 30.0, 40.0, 50.0]
        })

        scores = calculate_distance_to_best_score(df)

        # Best compound (50.0) should have score of 1.0
        assert scores.iloc[4] == 1.0

        # Worst compound (10.0) should have score of 0.2 (10/50)
        assert abs(scores.iloc[0] - 0.2) < 0.01

    def test_score_clipped_to_one(self):
        """Test that scores are clipped to maximum of 1.0 (fix for 3.11)."""
        df = pd.DataFrame({
            'Modulus_SEI_BEI': [10.0, 20.0, 30.0]
        })

        scores = calculate_distance_to_best_score(df)

        # All scores should be <= 1.0
        assert all(scores <= 1.0)
        assert all(scores >= 0.0)

    def test_handles_zero_best_modulus(self):
        """Test handling of zero best modulus."""
        df = pd.DataFrame({
            'Modulus_SEI_BEI': [0.0, 0.0, 0.0]
        })

        scores = calculate_distance_to_best_score(df)

        # Should return all zeros
        assert all(scores == 0.0)

    def test_handles_negative_values(self):
        """Test handling of negative modulus values."""
        df = pd.DataFrame({
            'Modulus_SEI_BEI': [-10.0, 10.0, 20.0]
        })

        scores = calculate_distance_to_best_score(df)

        # All scores should be in 0-1 range (negative clipped to 0)
        assert all(scores >= 0)
        assert all(scores <= 1)

    def test_handles_nan_values(self):
        """Test handling of NaN values."""
        df = pd.DataFrame({
            'Modulus_SEI_BEI': [10.0, np.nan, 30.0]
        })

        scores = calculate_distance_to_best_score(df)

        # Should not raise error
        assert len(scores) == 3

    def test_missing_column_raises_error(self):
        """Test that missing modulus column raises ValueError."""
        df = pd.DataFrame({
            'other_column': [10.0, 20.0, 30.0]
        })

        with pytest.raises(ValueError) as excinfo:
            calculate_distance_to_best_score(df)

        assert "not found in DataFrame" in str(excinfo.value)


class TestIMPScoreNewWeights:
    """Tests for new IMP Score weight system (5 components, direct percentages)."""

    async def test_imp_score_new_weights(self, mock_client):
        """Verify the weight system: 45/15/10/15/15, renormalized with PDB off."""
        df = pd.DataFrame({
            'SEI': [5.0, 10.0, 15.0],
            'BEI': [20.0, 25.0, 30.0],
            'NSEI': [1.0, 2.0, 3.0],
            'NBEI': [0.25, 0.35, 0.45],
            'Angle_SEI_BEI': [45.0, 45.0, 45.0],
            'Modulus_SEI_BEI': [20.0, 30.0, 40.0],
            'QED': [1.0, 1.0, 1.0],
            'SMILES': ['CCO', 'CCCO', 'CCCCO'],
            'PAINS_Violation': [0, 0, 0],
            'Aggregator_Risk': [0, 0, 0],
            'Redox_Reactive': [0, 0, 0],
            'Fluorescence_Interference': [0, 0, 0],
            'Thiol_Reactive': [0, 0, 0],
        })

        result = await calculate_imp_score(mock_client, df, use_pdb=False)

        assert 'Interference_Score' in result.columns
        assert 'Interference_Contribution' in result.columns
        assert 'IMP_Final_Score' in result.columns

        # Angle is optimal (45 deg) -> Angle_Score = 1.0. With use_pdb=False the
        # four remaining weights are renormalized by BASE_WEIGHT_WITHOUT_PDB, so
        # Angle_Contribution = (WEIGHT_ANGLE / 0.85) * 1.0 * 1.0 (QED=1).
        expected_angle = WEIGHT_ANGLE / BASE_WEIGHT_WITHOUT_PDB
        for i, contrib in enumerate(result['Angle_Contribution']):
            assert contrib == pytest.approx(expected_angle, abs=0.01), \
                f"Row {i}: Angle_Contribution should be ~{expected_angle:.4f}, got {contrib}"

        # Interference is clean -> Interference_Score = 0.0, so its contribution
        # is zero whatever the weight or divisor.
        for i, contrib in enumerate(result['Interference_Contribution']):
            assert abs(contrib - 0.0) < 0.01, \
                f"Row {i}: Interference_Contribution should be ~0.0, got {contrib}"

        # All scores in valid range
        for score in result['IMP_Final_Score']:
            assert 0.0 <= score <= 1.0


class TestQEDMultiplierNewFormula:
    """Tests for updated QED multiplier formula: 0.75 + 0.25 * QED."""

    def test_qed_multiplier_qed_zero_gives_075(self):
        """Test that QED=0 gives multiplier of 0.75 (floor)."""
        df = pd.DataFrame({
            'SEI': [10.0],
            'BEI': [25.0],
            'NSEI': [2.0],
            'NBEI': [0.35],
            'Angle_SEI_BEI': [45.0],
            'Modulus_SEI_BEI': [30.0],
            'QED': [0.0],
            'SMILES': ['CCO']
        })

        result = calculate_imp_score_phase1(df)

        # QED multiplier should be 0.75 when QED = 0
        assert abs(result['QED_Multiplier'].iloc[0] - 0.75) < 0.001, \
            f"QED=0 should give multiplier 0.75, got {result['QED_Multiplier'].iloc[0]}"

    def test_qed_multiplier_qed_one_gives_100(self):
        """Test that QED=1 gives multiplier of 1.0 (max)."""
        df = pd.DataFrame({
            'SEI': [10.0],
            'BEI': [25.0],
            'NSEI': [2.0],
            'NBEI': [0.35],
            'Angle_SEI_BEI': [45.0],
            'Modulus_SEI_BEI': [30.0],
            'QED': [1.0],
            'SMILES': ['CCO']
        })

        result = calculate_imp_score_phase1(df)

        # QED multiplier should be 1.0 when QED = 1
        assert abs(result['QED_Multiplier'].iloc[0] - 1.0) < 0.001, \
            f"QED=1 should give multiplier 1.0, got {result['QED_Multiplier'].iloc[0]}"

    def test_qed_multiplier_qed_half_gives_0875(self):
        """Test that QED=0.5 gives multiplier of 0.875."""
        df = pd.DataFrame({
            'SEI': [10.0],
            'BEI': [25.0],
            'NSEI': [2.0],
            'NBEI': [0.35],
            'Angle_SEI_BEI': [45.0],
            'Modulus_SEI_BEI': [30.0],
            'QED': [0.5],
            'SMILES': ['CCO']
        })

        result = calculate_imp_score_phase1(df)

        # QED multiplier should be 0.875 when QED = 0.5
        # Formula: 0.75 + 0.25 * 0.5 = 0.75 + 0.125 = 0.875
        assert abs(result['QED_Multiplier'].iloc[0] - 0.875) < 0.001, \
            f"QED=0.5 should give multiplier 0.875, got {result['QED_Multiplier'].iloc[0]}"

    def test_qed_multiplier_new_formula(self):
        """Combined test verifying the full QED multiplier formula: 0.75 + 0.25 * QED."""
        df = pd.DataFrame({
            'SEI': [10.0, 10.0, 10.0],
            'BEI': [25.0, 25.0, 25.0],
            'NSEI': [2.0, 2.0, 2.0],
            'NBEI': [0.35, 0.35, 0.35],
            'Angle_SEI_BEI': [45.0, 45.0, 45.0],
            'Modulus_SEI_BEI': [30.0, 30.0, 30.0],
            'QED': [0.0, 0.5, 1.0],
            'SMILES': ['CCO', 'CCO', 'CCO']
        })

        result = calculate_imp_score_phase1(df)

        # Verify the formula: 0.75 + 0.25 * QED
        expected_multipliers = [0.75, 0.875, 1.0]

        for i, expected in enumerate(expected_multipliers):
            actual = result['QED_Multiplier'].iloc[i]
            assert abs(actual - expected) < 0.001, \
                f"QED={df['QED'].iloc[i]} should give multiplier {expected}, got {actual}"


class TestEfficiencyScoreUsesSEIBEIOnly:
    """Tests verifying efficiency score uses only SEI and BEI (not NSEI/NBEI)."""

    def test_efficiency_score_uses_only_sei_bei(self):
        """
        Verify that NSEI and NBEI values do not affect the efficiency score.
        Only SEI and BEI should be used in the calculation.
        """
        # Create two dataframes with same SEI/BEI but different NSEI/NBEI
        df1 = pd.DataFrame({
            'SEI': [10.0, 15.0, 20.0],
            'BEI': [25.0, 30.0, 35.0],
            'NSEI': [1.0, 1.5, 2.0],  # Low NSEI values
            'NBEI': [0.1, 0.15, 0.2]  # Low NBEI values
        })

        df2 = pd.DataFrame({
            'SEI': [10.0, 15.0, 20.0],  # Same SEI
            'BEI': [25.0, 30.0, 35.0],  # Same BEI
            'NSEI': [5.0, 7.5, 10.0],   # Very different NSEI values
            'NBEI': [0.5, 0.75, 1.0]    # Very different NBEI values
        })

        # Calculate efficiency scores (default should be SEI and BEI only)
        scores1 = calculate_efficiency_outlier_score(df1)
        scores2 = calculate_efficiency_outlier_score(df2)

        # Scores should be identical since only SEI and BEI are used
        for i in range(len(scores1)):
            assert abs(scores1.iloc[i] - scores2.iloc[i]) < 0.001, \
                f"NSEI/NBEI should not affect efficiency score at index {i}: {scores1.iloc[i]} vs {scores2.iloc[i]}"

    def test_efficiency_score_default_metrics_sei_bei(self):
        """Test that the default metrics parameter is ['SEI', 'BEI']."""
        df = pd.DataFrame({
            'SEI': [8.0, 10.0, 12.0],
            'BEI': [20.0, 25.0, 30.0],
            'NSEI': [1.5, 2.0, 2.5],
            'NBEI': [0.3, 0.35, 0.4]
        })

        # Calculate with default (should be SEI, BEI only)
        scores_default = calculate_efficiency_outlier_score(df)

        # Calculate explicitly with SEI and BEI
        scores_explicit = calculate_efficiency_outlier_score(df, metrics=['SEI', 'BEI'])

        # Should be identical
        for i in range(len(scores_default)):
            assert abs(scores_default.iloc[i] - scores_explicit.iloc[i]) < 0.001, \
                f"Default should use SEI/BEI only at index {i}"

    def test_nsei_nbei_still_calculated_in_imp_score(self):
        """Verify that NSEI and NBEI are still calculated and stored but not used in efficiency score."""
        df = pd.DataFrame({
            'SEI': [10.0],
            'BEI': [25.0],
            'NSEI': [2.0],  # Should still be in dataframe
            'NBEI': [0.35],  # Should still be in dataframe
            'Angle_SEI_BEI': [45.0],
            'Modulus_SEI_BEI': [30.0],
            'QED': [1.0],
            'SMILES': ['CCO']
        })

        result = calculate_imp_score_phase1(df)

        # NSEI and NBEI should still exist in the result dataframe
        assert 'NSEI' in result.columns, "NSEI should still be in the dataframe"
        assert 'NBEI' in result.columns, "NBEI should still be in the dataframe"

        # But they should not affect the efficiency score (verified in other tests)
        assert 'Efficiency_Score' in result.columns, "Efficiency_Score should be calculated"


class TestInterferenceScore:
    """Tests for calculate_interference_score function."""

    def test_all_scored_flags_triggered(self):
        """All 5 scored flags -> score = 1.0 (BRENK/NIH ignored)."""
        df = pd.DataFrame({
            'PAINS_Violation': [1],
            'Aggregator_Risk': [1],
            'Redox_Reactive': [1],
            'Fluorescence_Interference': [1],
            'Thiol_Reactive': [1],
            'BRENK_Alerts': [1],  # display-only, not counted
            'NIH_Alerts': [1],    # display-only, not counted
        })
        result = calculate_interference_score(df)
        assert abs(result['Interference_Score'].iloc[0] - 1.0) < 0.001

    def test_no_flags(self):
        """No flags -> score = 0.0."""
        df = pd.DataFrame({
            'PAINS_Violation': [0],
            'Aggregator_Risk': [0],
            'Redox_Reactive': [0],
            'Fluorescence_Interference': [0],
            'Thiol_Reactive': [0],
            'BRENK_Alerts': [0],
            'NIH_Alerts': [0],
        })
        result = calculate_interference_score(df)
        assert abs(result['Interference_Score'].iloc[0] - 0.0) < 0.001

    def test_two_flags(self):
        """2 of 5 scored flags -> score = 2/5 = 0.4."""
        df = pd.DataFrame({
            'PAINS_Violation': [1],
            'Aggregator_Risk': [1],
            'Redox_Reactive': [0],
            'Fluorescence_Interference': [0],
            'Thiol_Reactive': [0],
        })
        result = calculate_interference_score(df)
        assert abs(result['Interference_Score'].iloc[0] - 2.0/5.0) < 0.001

    def test_brenk_nih_not_counted(self):
        """BRENK and NIH should NOT affect interference score."""
        df_without = pd.DataFrame({
            'PAINS_Violation': [1],
            'Aggregator_Risk': [0],
            'Redox_Reactive': [0],
            'Fluorescence_Interference': [0],
            'Thiol_Reactive': [0],
            'BRENK_Alerts': [0],
            'NIH_Alerts': [0],
        })
        df_with = pd.DataFrame({
            'PAINS_Violation': [1],
            'Aggregator_Risk': [0],
            'Redox_Reactive': [0],
            'Fluorescence_Interference': [0],
            'Thiol_Reactive': [0],
            'BRENK_Alerts': [1],  # should not matter
            'NIH_Alerts': [1],    # should not matter
        })
        result_without = calculate_interference_score(df_without)
        result_with = calculate_interference_score(df_with)
        assert abs(result_without['Interference_Score'].iloc[0] - result_with['Interference_Score'].iloc[0]) < 0.001

    def test_missing_columns_defaults_to_zero(self):
        """Missing interference columns -> score = 0.0."""
        df = pd.DataFrame({'some_col': [1, 2, 3]})
        result = calculate_interference_score(df)
        assert all(result['Interference_Score'] == 0.0)

    def test_multiple_rows(self):
        """Test vectorized calculation across multiple rows."""
        df = pd.DataFrame({
            'PAINS_Violation': [1, 0, 1],
            'Aggregator_Risk': [0, 0, 1],
            'Redox_Reactive': [0, 0, 1],
            'Fluorescence_Interference': [0, 0, 1],
            'Thiol_Reactive': [0, 0, 1],
        })
        result = calculate_interference_score(df)
        assert abs(result['Interference_Score'].iloc[0] - 1.0/5.0) < 0.001  # 1 of 5
        assert abs(result['Interference_Score'].iloc[1] - 0.0) < 0.001      # 0 of 5
        assert abs(result['Interference_Score'].iloc[2] - 1.0) < 0.001      # 5 of 5


class TestNewWeights:
    """Tests for new weight system (5 components, no normalization)."""

    def test_weights_sum_to_100(self):
        """All 5 weights must sum to exactly 1.0."""
        total = WEIGHT_EFFICIENCY + WEIGHT_DISTANCE + WEIGHT_ANGLE + WEIGHT_INTERFERENCE + WEIGHT_PDB
        assert abs(total - 1.0) < 0.001, f"Weights sum to {total}, expected 1.0"

    def test_individual_weights(self):
        """Verify each weight value."""
        assert abs(WEIGHT_EFFICIENCY - 0.45) < 0.001
        assert abs(WEIGHT_DISTANCE - 0.15) < 0.001
        assert abs(WEIGHT_ANGLE - 0.10) < 0.001
        assert abs(WEIGHT_INTERFERENCE - 0.15) < 0.001
        assert abs(WEIGHT_PDB - 0.15) < 0.001


class TestCalculateImpScore:
    """Tests for unified calculate_imp_score function (async)."""

    def _make_test_df(self, interference_flags=None):
        """Helper to create test DataFrame with all required columns."""
        data = {
            'SEI': [5.0, 10.0, 15.0],
            'BEI': [20.0, 25.0, 30.0],
            'NSEI': [1.0, 2.0, 3.0],
            'NBEI': [0.25, 0.35, 0.45],
            'Angle_SEI_BEI': [45.0, 45.0, 45.0],
            'Modulus_SEI_BEI': [20.0, 30.0, 40.0],
            'QED': [1.0, 1.0, 1.0],
            'SMILES': ['CCO', 'CCCO', 'CCCCO'],
        }
        if interference_flags:
            data.update(interference_flags)
        else:
            for col in ['PAINS_Violation', 'Aggregator_Risk', 'Redox_Reactive',
                        'Fluorescence_Interference', 'Thiol_Reactive']:
                data[col] = [0, 0, 0]
        return pd.DataFrame(data)

    async def test_has_interference_contribution(self, mock_client):
        """New function should produce Interference_Score and Interference_Contribution columns."""
        df = self._make_test_df()
        result = await calculate_imp_score(mock_client, df, use_pdb=False)
        assert 'Interference_Score' in result.columns
        assert 'Interference_Contribution' in result.columns

    async def test_interference_affects_final_score(self, mock_client):
        """Compounds with interference flags should have higher IMP scores than clean ones."""
        df_clean = self._make_test_df()
        df_flagged = self._make_test_df(interference_flags={
            'PAINS_Violation': [1, 1, 1],
            'Aggregator_Risk': [1, 1, 1],
            'Redox_Reactive': [1, 1, 1],
            'Fluorescence_Interference': [0, 0, 0],
            'Thiol_Reactive': [0, 0, 0],
        })
        result_clean = await calculate_imp_score(mock_client, df_clean, use_pdb=False)
        result_flagged = await calculate_imp_score(mock_client, df_flagged, use_pdb=False)

        for i in range(len(result_clean)):
            assert result_flagged['IMP_Final_Score'].iloc[i] > result_clean['IMP_Final_Score'].iloc[i]

    async def test_no_pdb_sets_pdb_zero(self, mock_client):
        """With use_pdb=False, PDB_Score and PDB_Contribution should be 0."""
        df = self._make_test_df()
        result = await calculate_imp_score(mock_client, df, use_pdb=False)
        assert all(result['PDB_Score'] == 0.0)
        assert all(result['PDB_Contribution'] == 0.0)

    async def test_scores_in_valid_range(self, mock_client):
        """All final scores should be in [0, 1]."""
        df = self._make_test_df()
        result = await calculate_imp_score(mock_client, df, use_pdb=False)
        assert all(result['IMP_Final_Score'] >= 0.0)
        assert all(result['IMP_Final_Score'] <= 1.0)

    async def test_qed_multiplier_still_works(self, mock_client):
        """QED multiplier formula should still be 0.75 + 0.25 * QED."""
        df = self._make_test_df()
        df['QED'] = [0.0, 0.5, 1.0]
        result = await calculate_imp_score(mock_client, df, use_pdb=False)
        assert abs(result['QED_Multiplier'].iloc[0] - 0.75) < 0.001
        assert abs(result['QED_Multiplier'].iloc[1] - 0.875) < 0.001
        assert abs(result['QED_Multiplier'].iloc[2] - 1.0) < 0.001

    async def test_base_score_formula(self, mock_client):
        """Base score equals the weighted sum, renormalized when PDB is off."""
        df = self._make_test_df()
        df['QED'] = [1.0, 1.0, 1.0]
        result = await calculate_imp_score(mock_client, df, use_pdb=False)

        for i in range(len(result)):
            expected = (
                WEIGHT_EFFICIENCY * result['Efficiency_Score'].iloc[i] +
                WEIGHT_DISTANCE * result['Distance_Score'].iloc[i] +
                WEIGHT_ANGLE * result['Angle_Score'].iloc[i] +
                WEIGHT_INTERFERENCE * result['Interference_Score'].iloc[i] +
                WEIGHT_PDB * result['PDB_Score'].iloc[i]
            ) / BASE_WEIGHT_WITHOUT_PDB
            assert abs(result['IMP_Base_Score'].iloc[i] - expected) < 0.001

    async def test_pdb_disabled_renormalizes_weights(self, mock_client):
        """
        With PDB off the remaining four weights are renormalized to 1.00, so a
        compound maxing those four reaches 1.0 instead of being capped at 0.95.
        Without this, the same compound scores lower purely because of a toggle.
        """
        df = self._make_test_df()
        df['QED'] = [1.0, 1.0, 1.0]
        result = await calculate_imp_score(mock_client, df, use_pdb=False)

        for i in range(len(result)):
            four_component_sum = (
                WEIGHT_EFFICIENCY * result['Efficiency_Score'].iloc[i] +
                WEIGHT_DISTANCE * result['Distance_Score'].iloc[i] +
                WEIGHT_ANGLE * result['Angle_Score'].iloc[i] +
                WEIGHT_INTERFERENCE * result['Interference_Score'].iloc[i]
            )
            # Renormalized score exceeds the un-renormalized sum whenever the
            # four components contribute anything at all.
            if four_component_sum > 0:
                assert result['IMP_Base_Score'].iloc[i] > four_component_sum

    async def test_renormalization_divisor_value(self):
        """Divisor is 1 - WEIGHT_PDB, so the four remaining weights sum to 1."""
        assert BASE_WEIGHT_WITHOUT_PDB == pytest.approx(0.85)
        assert (
            WEIGHT_EFFICIENCY + WEIGHT_DISTANCE + WEIGHT_ANGLE + WEIGHT_INTERFERENCE
        ) == pytest.approx(BASE_WEIGHT_WITHOUT_PDB)


class TestEfficiencyOutlierScoreMissingMetrics:
    """Tests for missing metric column validation."""

    def test_missing_sei_raises(self):
        df = pd.DataFrame({'BEI': [1, 2, 3]})
        with pytest.raises(ValueError, match="Missing efficiency metrics"):
            calculate_efficiency_outlier_score(df, metrics=['SEI', 'BEI'])

    def test_missing_bei_raises(self):
        df = pd.DataFrame({'SEI': [1, 2, 3]})
        with pytest.raises(ValueError, match="Missing efficiency metrics"):
            calculate_efficiency_outlier_score(df, metrics=['SEI', 'BEI'])


class TestCalculateImpScoreMissingColumns:
    """Tests for missing required columns in calculate_imp_score (async)."""

    async def test_missing_smiles_raises(self, mock_client):
        df = pd.DataFrame({
            'SEI': [10], 'BEI': [25], 'NSEI': [2], 'NBEI': [0.35],
            'Angle_SEI_BEI': [45], 'Modulus_SEI_BEI': [30], 'QED': [1.0],
        })
        with pytest.raises(ValueError, match="Missing required columns"):
            await calculate_imp_score(mock_client, df, use_pdb=False)

    async def test_missing_all_raises(self, mock_client):
        df = pd.DataFrame({'x': [1]})
        with pytest.raises(ValueError, match="Missing required columns"):
            await calculate_imp_score(mock_client, df, use_pdb=False)

    def test_phase1_missing_columns_raises(self):
        df = pd.DataFrame({'SEI': [10], 'BEI': [25]})
        with pytest.raises(ValueError, match="Missing required columns"):
            calculate_imp_score_phase1(df)


class TestCreatePdbSummary:
    """Tests for create_pdb_summary (pure DataFrame operation)."""

    def test_basic_summary(self):
        from backend.modules.imp_scoring import create_pdb_summary
        df = pd.DataFrame({
            'ChEMBL_ID': ['C1', 'C2'],
            'Molecule_Name': ['A', 'B'],
            'SMILES': ['CCO', 'CCCO'],
            'PDB_Score': [0.8, 0.3],
            'PDB_Num_Structures': [5, 2],
            'PDB_High_Quality': [3, 0],
            'PDB_Medium_Quality': [2, 1],
            'PDB_Poor_Quality': [0, 1],
            'PDB_IDs': ['1ABC,2DEF', '3GHI'],
            'PDB_Best_Resolution': [1.5, 3.0],
        })
        result = create_pdb_summary(df)
        assert len(result) == 2
        assert result.iloc[0]['PDB_Score'] == 0.8  # Sorted descending
        assert 'PDB_High_Quality_Pct' in result.columns

    def test_zero_structures_safe_division(self):
        from backend.modules.imp_scoring import create_pdb_summary
        df = pd.DataFrame({
            'ChEMBL_ID': ['C1'],
            'Molecule_Name': ['A'],
            'SMILES': ['CCO'],
            'PDB_Score': [0.0],
            'PDB_Num_Structures': [0],
            'PDB_High_Quality': [0],
            'PDB_Medium_Quality': [0],
            'PDB_Poor_Quality': [0],
            'PDB_IDs': [''],
            'PDB_Best_Resolution': [np.nan],
        })
        result = create_pdb_summary(df)
        assert result['PDB_High_Quality_Pct'].iloc[0] == 0.0

    def test_missing_pdb_columns_returns_empty(self):
        from backend.modules.imp_scoring import create_pdb_summary
        df = pd.DataFrame({'x': [1]})
        result = create_pdb_summary(df)
        assert result.empty


class TestPDBEvidenceDirection:
    """The PDB term must lower the artifact probability, not raise it.

    IMP is a false-positive probability, so an experimentally observed
    target:ligand complex is exonerating evidence. Before 2026-12-28 the term
    was added directly, meaning crystallographic validation made a compound look
    MORE artifact-like.
    """

    def _cohort(self):
        return pd.DataFrame({
            'SEI': [8.0, 8.0, 8.0],
            'BEI': [22.0, 22.0, 22.0],
            'NSEI': [2.0, 2.0, 2.0],
            'NBEI': [0.3, 0.3, 0.3],
            'Angle_SEI_BEI': [45.0, 45.0, 45.0],
            'Modulus_SEI_BEI': [25.0, 25.0, 25.0],
            'QED': [1.0, 1.0, 1.0],
            'SMILES': ['CCO', 'CCCO', 'CCCCO'],
            'PAINS_Violation': [0, 0, 0],
            'Aggregator_Risk': [0, 0, 0],
            'Redox_Reactive': [0, 0, 0],
            'Fluorescence_Interference': [0, 0, 0],
            'Thiol_Reactive': [0, 0, 0],
        })

    @patch("backend.modules.imp_scoring._fetch_pdb_for_compound", new_callable=AsyncMock)
    async def test_strong_evidence_lowers_score_below_no_evidence(
        self, mock_fetch, mock_client
    ):
        """A well-validated compound must score lower than an uncrystallised one."""
        mock_fetch.return_value = {
            "pdb_score": 1.0, "num_structures": 20,
            "num_high_quality": 20, "num_medium_quality": 0,
            "num_poor_quality": 0, "pdb_ids": ["1ABC"],
            "resolutions": [1.4] * 20,
        }
        validated = await calculate_imp_score(mock_client, self._cohort(), use_pdb=True)

        mock_fetch.return_value = {
            "pdb_score": 0.0, "num_structures": 0,
            "num_high_quality": 0, "num_medium_quality": 0,
            "num_poor_quality": 0, "pdb_ids": [], "resolutions": [],
        }
        uncrystallised = await calculate_imp_score(mock_client, self._cohort(), use_pdb=True)

        assert (
            validated['IMP_Final_Score'].iloc[0]
            < uncrystallised['IMP_Final_Score'].iloc[0]
        )

    @patch("backend.modules.imp_scoring._fetch_pdb_for_compound", new_callable=AsyncMock)
    async def test_perfect_evidence_contributes_nothing(self, mock_fetch, mock_client):
        mock_fetch.return_value = {
            "pdb_score": 1.0, "num_structures": 5,
            "num_high_quality": 5, "num_medium_quality": 0,
            "num_poor_quality": 0, "pdb_ids": ["1ABC"],
            "resolutions": [1.2] * 5,
        }
        result = await calculate_imp_score(mock_client, self._cohort(), use_pdb=True)
        for contrib in result['PDB_Contribution']:
            assert contrib == pytest.approx(0.0, abs=1e-9)

    @patch("backend.modules.imp_scoring._fetch_pdb_for_compound", new_callable=AsyncMock)
    async def test_no_structures_matches_pdb_disabled(self, mock_fetch, mock_client):
        """Absence of structures is no information, not evidence of an artifact."""
        mock_fetch.return_value = {
            "pdb_score": 0.0, "num_structures": 0,
            "num_high_quality": 0, "num_medium_quality": 0,
            "num_poor_quality": 0, "pdb_ids": [], "resolutions": [],
        }
        enabled = await calculate_imp_score(mock_client, self._cohort(), use_pdb=True)
        disabled = await calculate_imp_score(mock_client, self._cohort(), use_pdb=False)

        assert enabled['IMP_Final_Score'].iloc[0] == pytest.approx(
            disabled['IMP_Final_Score'].iloc[0], abs=0.0001
        )

    @patch("backend.modules.imp_scoring._fetch_pdb_for_compound", new_callable=AsyncMock)
    async def test_unassessable_structures_treated_as_absent(
        self, mock_fetch, mock_client
    ):
        """Depositions with no reported resolution cannot be scored either way."""
        mock_fetch.return_value = {
            "pdb_score": 0.0, "num_structures": 3,
            "num_high_quality": 0, "num_medium_quality": 0,
            "num_poor_quality": 0, "pdb_ids": ["1ABC", "2DEF", "3GHI"],
            "resolutions": [None, None, None],
        }
        unassessable = await calculate_imp_score(mock_client, self._cohort(), use_pdb=True)
        disabled = await calculate_imp_score(mock_client, self._cohort(), use_pdb=False)

        assert unassessable['IMP_Final_Score'].iloc[0] == pytest.approx(
            disabled['IMP_Final_Score'].iloc[0], abs=0.0001
        )

    @patch("backend.modules.imp_scoring._fetch_pdb_for_compound", new_callable=AsyncMock)
    async def test_poor_evidence_scores_above_no_evidence(self, mock_fetch, mock_client):
        """A single low-resolution complex is weaker than silence.

        This is the manuscript's quaternized-N+ caveat: a poor-quality complex
        of a promiscuous compound is not validation.
        """
        mock_fetch.return_value = {
            "pdb_score": 0.15, "num_structures": 1,
            "num_high_quality": 0, "num_medium_quality": 0,
            "num_poor_quality": 1, "pdb_ids": ["1ABC"], "resolutions": [3.8],
        }
        poor = await calculate_imp_score(mock_client, self._cohort(), use_pdb=True)
        disabled = await calculate_imp_score(mock_client, self._cohort(), use_pdb=False)

        assert (
            poor['IMP_Final_Score'].iloc[0] > disabled['IMP_Final_Score'].iloc[0]
        )


class TestPDBEvidenceRobustness:
    """The inverted term must not let bad PDB data escape the [0,1] contract.

    IMP_Final_Score is never clamped, so it stays in range only while each
    component honours its own.
    """

    def _cohort(self):
        return pd.DataFrame({
            'SEI': [8.0, 8.0], 'BEI': [22.0, 22.0],
            'NSEI': [2.0, 2.0], 'NBEI': [0.3, 0.3],
            'Angle_SEI_BEI': [45.0, 45.0], 'Modulus_SEI_BEI': [25.0, 25.0],
            'QED': [0.7, 0.7], 'SMILES': ['CCO', 'CCCO'],
            'PAINS_Violation': [0, 0], 'Aggregator_Risk': [0, 0],
            'Redox_Reactive': [0, 0], 'Fluorescence_Interference': [0, 0],
            'Thiol_Reactive': [0, 0],
        })

    @patch("backend.modules.imp_scoring._fetch_pdb_for_compound", new_callable=AsyncMock)
    async def test_nan_pdb_score_degrades_to_neutral(self, mock_fetch, mock_client):
        """A NaN score must not propagate through (1 - score)."""
        mock_fetch.return_value = {
            "pdb_score": float("nan"), "num_structures": 5,
            "num_high_quality": 5, "num_medium_quality": 0,
            "num_poor_quality": 0, "pdb_ids": ["1ABC"], "resolutions": [1.5] * 5,
        }
        nan_scored = await calculate_imp_score(
            mock_client, self._cohort(), use_pdb=True
        )
        disabled = await calculate_imp_score(
            mock_client, self._cohort(), use_pdb=False
        )

        assert nan_scored['IMP_Final_Score'].notna().all()
        assert ((nan_scored['IMP_Final_Score'] >= 0.0)
                & (nan_scored['IMP_Final_Score'] <= 1.0)).all()
        # Finite and in range is not enough: a wrong divisor or a residual PDB
        # contribution would satisfy both. The neutral fallback means the row
        # must score exactly as it does with PDB switched off.
        for i in range(len(nan_scored)):
            assert nan_scored['IMP_Final_Score'].iloc[i] == pytest.approx(
                disabled['IMP_Final_Score'].iloc[i], abs=1e-9
            )
            assert nan_scored['PDB_Contribution'].iloc[i] == pytest.approx(
                0.0, abs=1e-9
            )

    @patch("backend.modules.imp_scoring._fetch_pdb_for_compound", new_callable=AsyncMock)
    async def test_out_of_range_pdb_score_is_clipped(self, mock_fetch, mock_client):
        """A corrupted cached score must not drive the term negative."""
        mock_fetch.return_value = {
            "pdb_score": 1.8, "num_structures": 5,
            "num_high_quality": 5, "num_medium_quality": 0,
            "num_poor_quality": 0, "pdb_ids": ["1ABC"], "resolutions": [1.4] * 5,
        }
        clipped = await calculate_imp_score(
            mock_client, self._cohort(), use_pdb=True
        )

        # A zero contribution alone would also hold if 1.8 were treated as
        # missing, so pin the clip itself: 1.8 must score exactly as a perfect
        # 1.0 does, and strictly below the neutral no-evidence path.
        mock_fetch.return_value = {**mock_fetch.return_value, "pdb_score": 1.0}
        perfect = await calculate_imp_score(
            mock_client, self._cohort(), use_pdb=True
        )
        disabled = await calculate_imp_score(
            mock_client, self._cohort(), use_pdb=False
        )

        assert ((clipped['IMP_Final_Score'] >= 0.0)
                & (clipped['IMP_Final_Score'] <= 1.0)).all()
        for i in range(len(clipped)):
            assert clipped['IMP_Final_Score'].iloc[i] == pytest.approx(
                perfect['IMP_Final_Score'].iloc[i], abs=1e-9
            )
            assert (clipped['IMP_Final_Score'].iloc[i]
                    < disabled['IMP_Final_Score'].iloc[i])
            # Compared per element: `Series == pytest.approx(x)` is all False
            # whatever the values hold.
            assert clipped['PDB_Contribution'].iloc[i] == pytest.approx(
                0.0, abs=1e-9
            )


class TestGoldenFixtures:
    """Regression tests using golden compound fixtures to detect scoring drift."""

    def _build_golden_df(self, golden_compounds):
        """Build a DataFrame from golden compound inputs."""
        rows = [c["input"] for c in golden_compounds]
        return pd.DataFrame(rows)

    async def test_golden_scores_match(self, golden_compounds, mock_client):
        """All 10 golden compounds produce expected scores to 4dp when run as full cohort."""
        df = self._build_golden_df(golden_compounds)
        result = await calculate_imp_score(mock_client, df, use_pdb=False)

        numeric_keys = [
            "Efficiency_Score", "Angle_Score", "Distance_Score",
            "Interference_Score", "PDB_Score", "IMP_Base_Score",
            "QED_Multiplier", "IMP_Final_Score",
        ]

        for i, compound in enumerate(golden_compounds):
            expected = compound["expected"]
            for key in numeric_keys:
                exp_val = expected[key]
                act_val = result[key].iloc[i]
                assert act_val == pytest.approx(exp_val, abs=0.0001), (
                    f"Compound {i} ({compound['name']}): {key} expected {exp_val}, got {act_val}"
                )

    # Plan 21-04: test_golden_classifications_match removed — qualitative
    # IMP_Classification column no longer emitted by the scoring pipeline.

    async def test_qed_zero_multiplier_floor(self, golden_compounds, mock_client):
        """Compound with QED=0 has QED_Multiplier == 0.75."""
        df = self._build_golden_df(golden_compounds)
        result = await calculate_imp_score(mock_client, df, use_pdb=False)
        # Index 5 is QED=0 edge
        assert result["QED_Multiplier"].iloc[5] == pytest.approx(0.75, abs=0.0001)

    async def test_qed_one_multiplier_ceiling(self, golden_compounds, mock_client):
        """Compound with QED=1 has QED_Multiplier == 1.0."""
        df = self._build_golden_df(golden_compounds)
        result = await calculate_imp_score(mock_client, df, use_pdb=False)
        # Index 6 is QED=1 edge
        assert result["QED_Multiplier"].iloc[6] == pytest.approx(1.0, abs=0.0001)


class TestPDBEvidenceScore:
    """Tests for calculate_pdb_evidence_score paths (async)."""

    def _make_pdb_df(self, n=2):
        """Create minimal DataFrame for PDB tests."""
        return pd.DataFrame({
            "SMILES": ["CCO", "CCCO"][:n],
            "SEI": [10.0, 15.0][:n],
            "BEI": [25.0, 30.0][:n],
        })

    async def test_pdb_disabled_returns_zeros(self, mock_client):
        """With use_pdb=False, PDB_Score is 0.0 for all rows."""
        df = self._make_pdb_df()
        result = await calculate_pdb_evidence_score(mock_client, df, use_pdb=False)
        assert all(result["PDB_Score"] == 0.0)
        assert all(result["PDB_Num_Structures"] == 0)
        assert all(result["PDB_IDs"] == "")

    @patch("backend.modules.imp_scoring._fetch_pdb_for_compound", new_callable=AsyncMock)
    async def test_pdb_enabled_with_mock(self, mock_fetch, mock_client):
        """Mocked PDB returns valid scores."""
        mock_fetch.return_value = {
            "pdb_score": 0.8,
            "num_structures": 2,
            "num_high_quality": 1,
            "num_medium_quality": 1,
            "num_poor_quality": 0,
            "pdb_ids": ["1ABC", "2DEF"],
            "resolutions": [1.5, 2.5],
        }
        df = self._make_pdb_df()
        result = await calculate_pdb_evidence_score(mock_client, df, use_pdb=True)
        for val in result["PDB_Score"]:
            assert val == pytest.approx(0.8, abs=0.001)
        assert all(result["PDB_Num_Structures"] == 2)

    @patch("backend.modules.imp_scoring._fetch_pdb_for_compound", new_callable=AsyncMock)
    async def test_pdb_progress_callback(self, mock_fetch, mock_client):
        """Progress callback is called during PDB scoring."""
        mock_fetch.return_value = {
            "pdb_score": 0.5,
            "num_structures": 1,
            "num_high_quality": 1,
            "num_medium_quality": 0,
            "num_poor_quality": 0,
            "pdb_ids": ["1ABC"],
            "resolutions": [1.8],
        }
        callback = MagicMock()
        df = self._make_pdb_df()
        await calculate_pdb_evidence_score(mock_client, df, use_pdb=True, progress_callback=callback)
        assert callback.call_count >= 1

    @patch("backend.modules.imp_scoring._fetch_pdb_for_compound", new_callable=AsyncMock)
    async def test_pdb_transient_retry(self, mock_fetch, mock_client):
        """Exception in PDB fetch falls back to zero score."""
        mock_fetch.side_effect = ConnectionError("connection timeout")
        df = self._make_pdb_df(n=1)
        result = await calculate_pdb_evidence_score(mock_client, df, use_pdb=True)
        # After exception, falls back to zero
        assert result["PDB_Score"].iloc[0] == pytest.approx(0.0, abs=0.001)


class TestCreateDetailedPdbSummary:
    """Tests for create_detailed_pdb_summary (reads from _pdb_details_cache)."""

    @patch("backend.modules.imp_scoring._pdb_details_cache", {
        "1ABC": {
            "pdb_id": "1ABC",
            "title": "Test Structure",
            "resolution": 1.8,
            "experimental_method": "X-RAY DIFFRACTION",
            "uniprot_ids": ["P12345"],
            "url": "https://www.rcsb.org/structure/1ABC",
            "doi": "10.1234/test",
        },
        "2DEF": {
            "pdb_id": "2DEF",
            "title": "Another Structure",
            "resolution": 2.5,
            "experimental_method": "X-RAY DIFFRACTION",
            "uniprot_ids": ["P67890"],
            "url": "https://www.rcsb.org/structure/2DEF",
            "doi": "10.5678/test",
        },
    })
    def test_basic_detail_fetch(self):
        """Cache-based create_detailed_pdb_summary returns valid DataFrame."""
        df = pd.DataFrame({
            "PDB_IDs": ["1ABC,2DEF"],
            "ChEMBL_ID": ["CHEMBL25"],
            "Molecule_Name": ["Aspirin"],
        })
        result = create_detailed_pdb_summary(df)
        assert len(result) == 2
        assert "PDB_ID" in result.columns
        assert "Title" in result.columns
        assert "Resolution" in result.columns
        assert "Quality" in result.columns
        assert result["Title"].iloc[0] == "Test Structure"

    def test_no_pdb_ids_column(self):
        """Returns empty DataFrame when PDB_IDs column is missing."""
        df = pd.DataFrame({"x": [1, 2]})
        result = create_detailed_pdb_summary(df)
        assert result.empty

    def test_empty_pdb_ids(self):
        """Returns empty DataFrame when all PDB_IDs are empty."""
        df = pd.DataFrame({
            "PDB_IDs": ["", np.nan],
            "ChEMBL_ID": ["C1", "C2"],
            "Molecule_Name": ["A", "B"],
        })
        result = create_detailed_pdb_summary(df)
        assert result.empty

    @patch("backend.modules.imp_scoring._pdb_details_cache", {})
    def test_missing_cache_produces_na_fallback(self):
        """When PDB IDs not in cache, produces N/A fallback entries."""
        df = pd.DataFrame({
            "PDB_IDs": ["1ABC"],
            "ChEMBL_ID": ["CHEMBL25"],
            "Molecule_Name": ["Aspirin"],
        })
        result = create_detailed_pdb_summary(df)
        assert len(result) == 1
        assert result["Title"].iloc[0] == "N/A"
        assert result["Resolution"].iloc[0] == "N/A"
        assert result["Quality"].iloc[0] == "N/A"


class TestBuildComponentScores:
    """Tests for _build_component_scores helper."""

    def _make_scored_row(self):
        """Create a Series with all score columns."""
        return pd.Series({
            "Efficiency_Score": 0.85,
            "Distance_Score": 0.72,
            "Angle_Score": 0.95,
            "Interference_Score": 0.4,
            "PDB_Score": 0.6,
            "Efficiency_Contribution": 0.3825,
            "Distance_Contribution": 0.144,
            "Angle_Contribution": 0.1425,
            "Interference_Contribution": 0.06,
            "PDB_Contribution": 0.03,
        })

    def test_all_components_present(self):
        """Result has efficiency, distance, angle, interference, pdb keys."""
        row = self._make_scored_row()
        result = _build_component_scores(row)
        assert set(result.keys()) == {"efficiency", "distance", "angle", "interference", "pdb"}

    def test_weight_labels_correct(self):
        """Verify weight percentage strings are correct."""
        row = self._make_scored_row()
        result = _build_component_scores(row)
        assert result["efficiency"]["weight"] == "45%"
        assert result["distance"]["weight"] == "15%"
        assert result["angle"]["weight"] == "10%"
        assert result["interference"]["weight"] == "15%"
        assert result["pdb"]["weight"] == "15%"

    def test_values_populated(self):
        """Each component has value, weight, contribution, description keys."""
        row = self._make_scored_row()
        result = _build_component_scores(row)
        for component_name, component in result.items():
            assert "value" in component, f"{component_name} missing 'value'"
            assert "weight" in component, f"{component_name} missing 'weight'"
            assert "contribution" in component, f"{component_name} missing 'contribution'"
            assert "description" in component, f"{component_name} missing 'description'"


class TestGetImpScoreBreakdown:
    """Tests for get_imp_score_breakdown."""

    def _make_full_row(self):
        """Create a Series with all IMP score columns."""
        return pd.Series({
            "SEI": 15.0, "BEI": 25.0, "NSEI": 2.5, "NBEI": 0.4,
            "Modulus_SEI_BEI": 30.0, "Angle_SEI_BEI": 45.0,
            "Efficiency_Score": 0.7, "Angle_Score": 1.0, "Distance_Score": 0.8,
            "Interference_Score": 0.4, "PDB_Score": 0.5,
            "Efficiency_Contribution": 0.315, "Angle_Contribution": 0.15,
            "Distance_Contribution": 0.16, "Interference_Contribution": 0.06,
            "PDB_Contribution": 0.025,
            "IMP_Base_Score": 0.71, "QED": 0.8, "QED_Multiplier": 0.95,
            "QED_Impact": -0.0355, "IMP_Final_Score": 0.6745,
            "PDB_Num_Structures": 3, "PDB_High_Quality": 2,
            "PDB_Medium_Quality": 1, "PDB_Poor_Quality": 0,
            "PDB_IDs": "1ABC,2DEF,3GHI", "PDB_Best_Resolution": 1.5,
        })

    def test_breakdown_has_all_sections(self):
        """Returns dict with all required sections."""
        row = self._make_full_row()
        result = get_imp_score_breakdown(row)
        assert "efficiency_metrics" in result
        assert "plane_geometry" in result
        assert "component_scores" in result
        assert "final_calculation" in result
        assert "pdb_details" in result

    def test_efficiency_metrics_contain_sei_bei(self):
        """SEI and BEI have used_in_score: True, NSEI has used_in_score: False."""
        row = self._make_full_row()
        result = get_imp_score_breakdown(row)
        eff = result["efficiency_metrics"]
        assert eff["SEI"]["used_in_score"] is True
        assert eff["BEI"]["used_in_score"] is True
        assert eff["NSEI"]["used_in_score"] is False
        assert eff["NBEI"]["used_in_score"] is False


class TestEdgeCases:
    """Edge case tests for IMP scoring robustness (async)."""

    def _make_5row_df(self, **overrides):
        """Create a 5-row DataFrame with one row overridden for edge case testing."""
        data = {
            "SEI": [10.0, 15.0, 20.0, 25.0, 30.0],
            "BEI": [20.0, 25.0, 30.0, 35.0, 40.0],
            "NSEI": [1.5, 2.0, 2.5, 3.0, 3.5],
            "NBEI": [0.3, 0.35, 0.4, 0.45, 0.5],
            "Angle_SEI_BEI": [45.0, 45.0, 45.0, 45.0, 45.0],
            "Modulus_SEI_BEI": [20.0, 25.0, 30.0, 35.0, 40.0],
            "QED": [0.5, 0.6, 0.7, 0.8, 0.9],
            "SMILES": ["CCO", "CCCO", "CCCCO", "c1ccccc1", "CC=O"],
            "PAINS_Violation": [0, 0, 0, 0, 0],
            "Aggregator_Risk": [0, 0, 0, 0, 0],
            "Redox_Reactive": [0, 0, 0, 0, 0],
            "Fluorescence_Interference": [0, 0, 0, 0, 0],
            "Thiol_Reactive": [0, 0, 0, 0, 0],
        }
        for key, val in overrides.items():
            if isinstance(val, list):
                data[key] = val
            else:
                # Override first row only
                data[key][0] = val
        return pd.DataFrame(data)

    async def test_single_row_dataframe(self, mock_client):
        """Single compound does not crash, scores are valid 0-1 or NaN."""
        df = pd.DataFrame({
            "SEI": [15.0], "BEI": [25.0], "NSEI": [2.0], "NBEI": [0.35],
            "Angle_SEI_BEI": [45.0], "Modulus_SEI_BEI": [30.0],
            "QED": [0.7], "SMILES": ["CCO"],
            "PAINS_Violation": [0], "Aggregator_Risk": [0],
            "Redox_Reactive": [0], "Fluorescence_Interference": [0],
            "Thiol_Reactive": [0],
        })
        result = await calculate_imp_score(mock_client, df, use_pdb=False)
        score = result["IMP_Final_Score"].iloc[0]
        assert np.isnan(score) or (0.0 <= score <= 1.0)

    async def test_all_nan_metrics(self, mock_client):
        """All NaN SEI/BEI/NSEI/NBEI handles gracefully."""
        df = self._make_5row_df()
        df.loc[0, "SEI"] = np.nan
        df.loc[0, "BEI"] = np.nan
        df.loc[0, "NSEI"] = np.nan
        df.loc[0, "NBEI"] = np.nan
        # Should not crash
        result = await calculate_imp_score(mock_client, df, use_pdb=False)
        assert len(result) == 5

    # Plan 21-04: boundary-score interpretation tests removed —
    # interpret_imp_score function deleted; qualitative labels no longer produced.

    async def test_negative_modulus(self, mock_client):
        """Negative Modulus_SEI_BEI does not crash."""
        df = self._make_5row_df()
        df.loc[0, "Modulus_SEI_BEI"] = -5.0
        result = await calculate_imp_score(mock_client, df, use_pdb=False)
        assert len(result) == 5

    async def test_angle_greater_than_90(self, mock_client):
        """Angle > 90 does not crash."""
        df = self._make_5row_df()
        df.loc[0, "Angle_SEI_BEI"] = 120.0
        result = await calculate_imp_score(mock_client, df, use_pdb=False)
        assert len(result) == 5

    async def test_angle_negative(self, mock_client):
        """Angle < 0 does not crash."""
        df = self._make_5row_df()
        df.loc[0, "Angle_SEI_BEI"] = -10.0
        result = await calculate_imp_score(mock_client, df, use_pdb=False)
        assert len(result) == 5


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
