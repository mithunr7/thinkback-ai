"""Unit tests for the hybrid misconception classifier."""

from src.classifier import classify_error


def test_classifies_distributive_property_error():
    diag = classify_error(
        previous_expr="2(x - 3) + 4 = 12",
        erroneous_expr="2x - 3 + 4 = 12",
        sympy_evidence="Expected {7}, got {11/2}",
        error_step_number=2,
        use_llm_fallback=False,
    )
    assert diag.misconception_code == "DISTRIBUTION_ERROR"
    assert diag.detection_source == "sympy_heuristic"


def test_classifies_transposition_sign_error():
    diag = classify_error(
        previous_expr="2x + 5 = 11",
        erroneous_expr="2x = 11 + 5",
        sympy_evidence="Expected {3}, got {8}",
        error_step_number=2,
        use_llm_fallback=False,
    )
    assert diag.misconception_code == "SIGN_ERROR_TRANSPOSITION"
    assert diag.detection_source == "sympy_heuristic"


def test_classifies_binomial_identity_error():
    diag = classify_error(
        previous_expr="(a + b)^2",
        erroneous_expr="a^2 + b^2",
        sympy_evidence="Difference is 2*a*b",
        error_step_number=2,
        use_llm_fallback=False,
    )
    assert diag.misconception_code == "BINOMIAL_IDENTITY_ERROR"
    assert diag.detection_source == "sympy_heuristic"


def test_classifies_fraction_and_arithmetic_slips():
    frac_diag = classify_error(
        previous_expr="x/2 + x/3 = 5",
        erroneous_expr="2x/5 = 5",
        sympy_evidence="Expected {6}, got {25/2}",
        error_step_number=2,
        use_llm_fallback=False,
    )
    assert frac_diag.misconception_code == "FRACTION_OPERATION_ERROR"

    arith_diag = classify_error(
        previous_expr="2x = 11 - 5",
        erroneous_expr="2x = 7",
        sympy_evidence="Expected {3}, got {7/2}",
        error_step_number=3,
        use_llm_fallback=False,
    )
    assert arith_diag.misconception_code == "ARITHMETIC_SLIP"
