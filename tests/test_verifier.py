"""Unit tests for the 3-outcome SymPy verifier (VALID, INVALID, UNABLE_TO_VERIFY)."""

from src.parser import parse_math_step
from src.verifier import verify_solution, verify_transition


def _steps(exprs: list[str], start: int = 1):
    return [parse_math_step(e, step_number=i) for i, e in enumerate(exprs, start=start)]


def test_valid_linear_equation_solution_including_division_shortcut():
    report = verify_solution(
        "2(x - 3) + 4 = 12",
        _steps(
            [
                "2(x - 3) + 4 = 12",
                "2x - 6 + 4 = 12",
                "2x - 2 = 12",
                "2x = 14",
                "x = 7",
            ]
        ),
    )
    assert report.overall_status == "VALID"
    assert report.first_error_step is None
    assert all(t.outcome == "VALID" for t in report.transitions)


def test_valid_alternative_method_dividing_first():
    report = verify_solution(
        "2(x - 3) + 4 = 12",
        _steps(
            [
                "2(x - 3) = 8",
                "x - 3 = 4",
                "x = 7",
            ]
        ),
    )
    assert report.overall_status == "VALID"


def test_invalid_transposition_sign_error_localizes_earliest_step():
    report = verify_solution(
        "2x + 5 = 11",
        _steps(
            [
                "2x + 5 = 11",
                "2x = 11 + 5",  # First error at step 2
                "2x = 16",      # Valid follow-through from step 2
                "x = 8",        # Valid follow-through from step 3
            ]
        ),
    )
    assert report.overall_status == "INVALID"
    assert report.first_error_step == 2


def test_invalid_distributive_property_error():
    report = verify_solution(
        "2(x - 3) + 4 = 12",
        _steps(
            [
                "2(x - 3) + 4 = 12",
                "2x - 3 + 4 = 12",
                "2x + 1 = 12",
            ]
        ),
    )
    assert report.overall_status == "INVALID"
    assert report.first_error_step == 2


def test_valid_and_invalid_polynomial_identities():
    valid_report = verify_solution(
        "(a + b)^2",
        _steps(["(a + b)^2", "a^2 + 2ab + b^2"]),
    )
    assert valid_report.overall_status == "VALID"

    invalid_report = verify_solution(
        "(a + b)^2",
        _steps(["(a + b)^2", "a^2 + b^2"]),
    )
    assert invalid_report.overall_status == "INVALID"
    assert invalid_report.first_error_step == 2


def test_valid_and_invalid_fraction_operations():
    valid_report = verify_solution(
        "x/2 + x/3 = 5",
        _steps(["x/2 + x/3 = 5", "(3x + 2x)/6 = 5", "5x = 30", "x = 6"]),
    )
    assert valid_report.overall_status == "VALID"

    invalid_report = verify_solution(
        "x/2 + x/3 = 5",
        _steps(["x/2 + x/3 = 5", "2x/5 = 5"]),
    )
    assert invalid_report.overall_status == "INVALID"
    assert invalid_report.first_error_step == 2


def test_unable_to_verify_for_stretch_goals_and_unparseable_steps():
    # Quadratic equation (stretch goal) -> UNABLE_TO_VERIFY, NOT INVALID
    quad_report = verify_solution(
        "x^2 - 5x + 6 = 0",
        _steps(["x^2 - 5x + 6 = 0", "(x - 2)(x - 3) = 0"]),
    )
    assert quad_report.overall_status == "UNABLE_TO_VERIFY"
    assert quad_report.first_error_step is None
    assert quad_report.first_unable_step == 1

    # Two-variable equation -> UNABLE_TO_VERIFY
    two_var_report = verify_solution(
        None,
        _steps(["2x + y = 7", "y = 7 - 2x"]),
    )
    assert two_var_report.overall_status == "UNABLE_TO_VERIFY"
    assert two_var_report.first_error_step is None

    # Variable in denominator -> UNABLE_TO_VERIFY
    rational_report = verify_solution(
        None,
        _steps(["1/x = 2", "x = 1/2"]),
    )
    assert rational_report.overall_status == "UNABLE_TO_VERIFY"
    assert rational_report.first_error_step is None


def test_question_to_step1_transcription_error():
    report = verify_solution(
        "3x - 7 = 8",
        _steps(["3x + 7 = 8", "3x = 1"]),
    )
    assert report.overall_status == "INVALID"
    assert report.first_error_step == 1


def test_variable_denominator_transformation_never_marked_valid():
    # Simplifying (x^2 - 1)/(x - 1) -> x + 1 drops the x != 1 domain restriction;
    # the verifier must return UNABLE_TO_VERIFY and never mark it VALID.
    report = verify_solution(
        "(x^2 - 1)/(x - 1)",
        _steps(["(x^2 - 1)/(x - 1)", "x + 1"]),
    )
    assert report.overall_status == "UNABLE_TO_VERIFY"
    assert report.first_error_step is None
    assert all(t.outcome != "VALID" for t in report.transitions)
