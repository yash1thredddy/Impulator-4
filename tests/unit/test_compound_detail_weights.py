"""Tests for the IMP weight and formula helpers on the compound detail page.

These guard two things the review caught: that the displayed weights follow the
row's actual evidence status rather than a fixed 15%, and that building the
report's formula lines does not crash when no row has a valid IMP score.
"""

import numpy as np
import pandas as pd
import pytest

from backend.modules.imp_scoring import (
    BASE_WEIGHT_WITHOUT_PDB,
    WEIGHT_ANGLE,
    WEIGHT_DISTANCE,
    WEIGHT_EFFICIENCY,
    WEIGHT_INTERFERENCE,
    WEIGHT_PDB,
)
from frontend.ui.pages.compound_detail import (
    _imp_base_formula_lines,
    _imp_components_for_row,
    _row_has_pdb_evidence,
)


def _row(n_structures, best_resolution, pdb_score):
    return pd.Series({
        "PDB_Num_Structures": n_structures,
        "PDB_Best_Resolution": best_resolution,
        "PDB_Score": pdb_score,
    })


class TestRowHasPDBEvidence:
    def test_usable_structure_counts_as_evidence(self):
        assert _row_has_pdb_evidence(_row(8, 1.6, 0.74))

    @pytest.mark.parametrize(
        "row",
        [
            _row(0, np.nan, 0.0),            # never crystallised
            _row(3, np.nan, 0.0),            # deposited, no resolution reported
            _row(5, 1.5, np.nan),            # unusable score
            pd.Series({"Efficiency_Score": 0.5}),  # columns absent entirely
        ],
    )
    def test_absent_or_unassessable_is_not_evidence(self, row):
        assert not _row_has_pdb_evidence(row)

    def test_none_row_is_not_evidence(self):
        """The HTML report builds formula lines even with no valid row."""
        assert not _row_has_pdb_evidence(None)


class TestComponentWeights:
    def test_nominal_weights_match_the_scorer(self):
        """The page must not restate weights that the scorer owns."""
        labels = dict(
            (name, weight)
            for _, name, weight in _imp_components_for_row(_row(8, 1.6, 0.74))
        )
        assert labels == {
            "Efficiency": f"{WEIGHT_EFFICIENCY:.0%}",
            "Distance": f"{WEIGHT_DISTANCE:.0%}",
            "Angle": f"{WEIGHT_ANGLE:.0%}",
            "Interference": f"{WEIGHT_INTERFERENCE:.0%}",
            "PDB Evidence": f"{WEIGHT_PDB:.0%}",
        }

    def test_pdb_marked_omitted_without_evidence(self):
        components = _imp_components_for_row(_row(0, np.nan, 0.0))
        weights = dict((col, weight) for col, _, weight in components)
        assert weights["PDB_Score"] == "omitted"

    def test_remaining_weights_renormalized_and_sum_to_100(self):
        components = _imp_components_for_row(_row(0, np.nan, 0.0))
        shown = [
            float(weight.rstrip("%"))
            for col, _, weight in components
            if col != "PDB_Score"
        ]
        assert sum(shown) == pytest.approx(100.0, abs=0.01)
        assert shown[0] == pytest.approx(
            WEIGHT_EFFICIENCY / BASE_WEIGHT_WITHOUT_PDB * 100, abs=0.01
        )


class TestBaseFormulaLines:
    def test_evidence_formula_shows_the_inverted_term(self):
        symbolic, substituted = _imp_base_formula_lines(
            _row(8, 1.6, 0.704), 0.676, 0.758, 0.882, 0.200, 0.704
        )
        assert "(1 - PDB)" in symbolic
        assert "(1 - 0.704)" in substituted
        # the old sign must not reappear
        assert "+ 0.15 x PDB" not in symbolic

    def test_no_evidence_formula_shows_the_divisor(self):
        symbolic, substituted = _imp_base_formula_lines(
            _row(0, np.nan, 0.0), 0.676, 0.758, 0.882, 0.200, 0.0
        )
        assert f"/ {BASE_WEIGHT_WITHOUT_PDB:.2f}" in symbolic
        assert f"/ {BASE_WEIGHT_WITHOUT_PDB:.2f}" in substituted
        assert "PDB omitted" in symbolic

    def test_none_row_does_not_crash(self):
        """Regression: this raised AttributeError before the None guard."""
        symbolic, substituted = _imp_base_formula_lines(
            None, "N/A", "N/A", "N/A", "N/A", "N/A", wrap=str
        )
        assert "Eff" in symbolic
        assert "N/A" in substituted
