"""Deterministic 3-outcome SymPy verifier for Class 10 MVP algebra.

Outcomes:
- VALID: Mathematically equivalent under the applicable strategy.
- INVALID: Proven non-equivalent (earliest INVALID transition localizes the error).
- UNABLE_TO_VERIFY: Unsupported construct, parse failure, or inconclusive SymPy check.
  Never interpreted as proof that the student is wrong.
"""

from __future__ import annotations

from typing import Optional, Tuple

import sympy as sp

from src.parser import parse_math_step, parse_to_sympy
from src.schemas import ParsedStep, TransitionVerification, VerificationReport


def _check_polynomial_degree(
    expr: sp.Expr, var: sp.Symbol
) -> Tuple[Optional[int], Optional[str]]:
    """Return polynomial degree in `var` if `expr` is a polynomial, else (None, reason)."""
    try:
        expanded = sp.together(expr)
        _, denom = sp.fraction(expanded)
        if var in denom.free_symbols:
            return None, "Variables in the denominator (rational equations) are outside MVP scope."
        poly = sp.Poly(sp.expand(expr), var)
        return poly.degree(), None
    except Exception:
        return None, "Expression could not be represented as a polynomial in one variable."


def _verify_single_var_equations(
    eq1: sp.Eq, eq2: sp.Eq, from_step: int, to_step: int, from_expr: str, to_expr: str
) -> TransitionVerification:
    """Verify two single-variable equations by comparing real solution sets via solveset."""
    vars_union = sorted(
        list(eq1.free_symbols | eq2.free_symbols), key=lambda s: s.name
    )
    if len(vars_union) > 1:
        return TransitionVerification(
            from_step=from_step,
            to_step=to_step,
            from_expr=from_expr,
            to_expr=to_expr,
            outcome="UNABLE_TO_VERIFY",
            strategy_used="solveset_reals",
            sympy_evidence="Multiple variables across steps.",
            limitation_note="Multi-variable equations are outside the MVP scope.",
        )

    # Constant equations (no variables in either step)
    if len(vars_union) == 0:
        res1 = sp.simplify(eq1.lhs - eq1.rhs) == 0
        res2 = sp.simplify(eq2.lhs - eq2.rhs) == 0
        outcome = "VALID" if res1 == res2 else "INVALID"
        return TransitionVerification(
            from_step=from_step,
            to_step=to_step,
            from_expr=from_expr,
            to_expr=to_expr,
            outcome=outcome,
            strategy_used="constant_truth_value",
            sympy_evidence=f"Truth value check: previous={res1}, current={res2}.",
        )

    var = vars_union[0]
    diff1 = eq1.lhs - eq1.rhs
    diff2 = eq2.lhs - eq2.rhs

    deg1, reason1 = _check_polynomial_degree(diff1, var)
    deg2, reason2 = _check_polynomial_degree(diff2, var)

    if reason1 or reason2:
        return TransitionVerification(
            from_step=from_step,
            to_step=to_step,
            from_expr=from_expr,
            to_expr=to_expr,
            outcome="UNABLE_TO_VERIFY",
            strategy_used="solveset_reals",
            sympy_evidence="Non-polynomial equation structure.",
            limitation_note=reason1 or reason2,
        )

    # Stretch-goal guard: genuine quadratic or higher-degree equations (non-identity)
    is_identity_1 = sp.simplify(diff1) == 0
    is_identity_2 = sp.simplify(diff2) == 0
    if (deg1 is not None and deg1 >= 2 and not is_identity_1) or (
        deg2 is not None and deg2 >= 2 and not is_identity_2
    ):
        return TransitionVerification(
            from_step=from_step,
            to_step=to_step,
            from_expr=from_expr,
            to_expr=to_expr,
            outcome="UNABLE_TO_VERIFY",
            strategy_used="solveset_reals",
            sympy_evidence=f"Detected polynomial equation of degree >= 2 (deg1={deg1}, deg2={deg2}).",
            limitation_note="Quadratic and higher-degree equations are stretch goals outside MVP scope.",
        )

    try:
        sol1 = sp.solveset(eq1, var, domain=sp.S.Reals)
        sol2 = sp.solveset(eq2, var, domain=sp.S.Reals)
    except Exception as exc:
        return TransitionVerification(
            from_step=from_step,
            to_step=to_step,
            from_expr=from_expr,
            to_expr=to_expr,
            outcome="UNABLE_TO_VERIFY",
            strategy_used="solveset_reals",
            sympy_evidence=f"solveset raised an error: {exc}",
            limitation_note="Equation could not be solved symbolically over the reals.",
        )

    if isinstance(sol1, (sp.ConditionSet, sp.ImageSet)) or isinstance(
        sol2, (sp.ConditionSet, sp.ImageSet)
    ):
        return TransitionVerification(
            from_step=from_step,
            to_step=to_step,
            from_expr=from_expr,
            to_expr=to_expr,
            outcome="UNABLE_TO_VERIFY",
            strategy_used="solveset_reals",
            sympy_evidence=f"Inconclusive solveset result: sol1={sol1}, sol2={sol2}",
            limitation_note="solveset returned an unevaluated ConditionSet/ImageSet.",
        )

    if sol1 == sol2:
        return TransitionVerification(
            from_step=from_step,
            to_step=to_step,
            from_expr=from_expr,
            to_expr=to_expr,
            outcome="VALID",
            strategy_used="solveset_reals",
            sympy_evidence=f"Real solution sets match: {sol1}",
        )

    return TransitionVerification(
        from_step=from_step,
        to_step=to_step,
        from_expr=from_expr,
        to_expr=to_expr,
        outcome="INVALID",
        strategy_used="solveset_reals",
        sympy_evidence=f"Expected real solution set {sol1}, got {sol2}.",
    )


def _verify_expressions(
    expr1: sp.Expr, expr2: sp.Expr, from_step: int, to_step: int, from_expr: str, to_expr: str
) -> TransitionVerification:
    """Verify two algebraic expressions via symbolic difference simplification."""
    try:
        diff = sp.simplify(expr1 - expr2)
    except Exception as exc:
        return TransitionVerification(
            from_step=from_step,
            to_step=to_step,
            from_expr=from_expr,
            to_expr=to_expr,
            outcome="UNABLE_TO_VERIFY",
            strategy_used="symbolic_simplification",
            sympy_evidence=f"Simplification failed: {exc}",
            limitation_note="SymPy simplify could not evaluate this expression difference.",
        )

    if diff == sp.S.Zero:
        return TransitionVerification(
            from_step=from_step,
            to_step=to_step,
            from_expr=from_expr,
            to_expr=to_expr,
            outcome="VALID",
            strategy_used="symbolic_simplification",
            sympy_evidence="Symbolic difference simplifies to 0.",
        )

    eq_check = diff.equals(0)
    if eq_check is True:
        return TransitionVerification(
            from_step=from_step,
            to_step=to_step,
            from_expr=from_expr,
            to_expr=to_expr,
            outcome="VALID",
            strategy_used="symbolic_simplification",
            sympy_evidence="Symbolic difference evaluates to 0.",
        )
    if eq_check is False or sp.expand(diff) != 0:
        # Confirm it's genuinely a non-zero polynomial/rational expression
        if diff.is_polynomial() or diff.is_number:
            return TransitionVerification(
                from_step=from_step,
                to_step=to_step,
                from_expr=from_expr,
                to_expr=to_expr,
                outcome="INVALID",
                strategy_used="symbolic_simplification",
                sympy_evidence=f"Expressions are not equivalent; difference simplifies to {diff}.",
            )
        if eq_check is False:
            return TransitionVerification(
                from_step=from_step,
                to_step=to_step,
                from_expr=from_expr,
                to_expr=to_expr,
                outcome="INVALID",
                strategy_used="symbolic_simplification",
                sympy_evidence=f"Expressions are not equivalent; difference simplifies to {diff}.",
            )

    return TransitionVerification(
        from_step=from_step,
        to_step=to_step,
        from_expr=from_expr,
        to_expr=to_expr,
        outcome="UNABLE_TO_VERIFY",
        strategy_used="symbolic_simplification",
        sympy_evidence=f"Inconclusive difference: {diff}",
        limitation_note="Symbolic simplification could not conclusively prove or disprove equivalence.",
    )


def verify_transition(prev_step: ParsedStep, curr_step: ParsedStep) -> TransitionVerification:
    """Verify a single mathematical transition from prev_step to curr_step."""
    if prev_step.parse_status != "parsed" or curr_step.parse_status != "parsed":
        reason = curr_step.parse_error or prev_step.parse_error or "Step could not be parsed."
        return TransitionVerification(
            from_step=prev_step.step_number,
            to_step=curr_step.step_number,
            from_expr=prev_step.raw_input_text,
            to_expr=curr_step.raw_input_text,
            outcome="UNABLE_TO_VERIFY",
            strategy_used="parse_guard",
            sympy_evidence=reason,
            limitation_note="Unparsed or unsupported syntax cannot be verified automatically.",
        )

    obj1, err1, status1 = parse_to_sympy(prev_step.raw_input_text)
    obj2, err2, status2 = parse_to_sympy(curr_step.raw_input_text)
    if status1 != "parsed" or status2 != "parsed" or obj1 is None or obj2 is None:
        return TransitionVerification(
            from_step=prev_step.step_number,
            to_step=curr_step.step_number,
            from_expr=prev_step.raw_input_text,
            to_expr=curr_step.raw_input_text,
            outcome="UNABLE_TO_VERIFY",
            strategy_used="parse_guard",
            sympy_evidence=err2 or err1 or "Re-parse failed.",
            limitation_note="Unsupported or unparseable expression.",
        )

    # Both equations
    if isinstance(obj1, sp.Eq) and isinstance(obj2, sp.Eq):
        return _verify_single_var_equations(
            obj1,
            obj2,
            prev_step.step_number,
            curr_step.step_number,
            prev_step.raw_input_text,
            curr_step.raw_input_text,
        )

    # Both expressions
    if not isinstance(obj1, sp.Eq) and not isinstance(obj2, sp.Eq):
        return _verify_expressions(
            obj1,
            obj2,
            prev_step.step_number,
            curr_step.step_number,
            prev_step.raw_input_text,
            curr_step.raw_input_text,
        )

    # Special case: Question/previous step is an expression E (e.g. "2(x + 3)")
    # and the student writes an identity equation E = R (e.g. "2(x + 3) = 2x + 3").
    if not isinstance(obj1, sp.Eq) and isinstance(obj2, sp.Eq):
        if sp.simplify(obj2.lhs - obj1) == 0:
            return _verify_expressions(
                obj1,
                obj2.rhs,
                prev_step.step_number,
                curr_step.step_number,
                prev_step.raw_input_text,
                curr_step.raw_input_text,
            )

    return TransitionVerification(
        from_step=prev_step.step_number,
        to_step=curr_step.step_number,
        from_expr=prev_step.raw_input_text,
        to_expr=curr_step.raw_input_text,
        outcome="UNABLE_TO_VERIFY",
        strategy_used="type_mismatch_guard",
        sympy_evidence="One step is an equation ('=') and the other is a standalone expression.",
        limitation_note="Cannot compare an equation with a bare expression without '='.",
    )


def verify_solution(
    problem_expr_text: Optional[str], parsed_steps: list[ParsedStep]
) -> VerificationReport:
    """Verify all consecutive transitions and identify the earliest INVALID or UNABLE step."""
    transitions: list[TransitionVerification] = []

    if not parsed_steps:
        return VerificationReport(
            overall_status="UNABLE_TO_VERIFY",
            first_error_step=None,
            first_unable_step=None,
            transitions=[],
        )

    # Optional Step 0 (problem statement) -> Step 1 check
    if problem_expr_text and problem_expr_text.strip():
        problem_step = parse_math_step(problem_expr_text, step_number=0)
        if problem_step.parse_status == "parsed":
            transitions.append(verify_transition(problem_step, parsed_steps[0]))

    for idx in range(len(parsed_steps) - 1):
        transitions.append(verify_transition(parsed_steps[idx], parsed_steps[idx + 1]))

    first_error_step: Optional[int] = None
    first_unable_step: Optional[int] = None
    for t in transitions:
        if t.outcome == "INVALID" and first_error_step is None:
            first_error_step = t.to_step
        if t.outcome == "UNABLE_TO_VERIFY" and first_unable_step is None:
            first_unable_step = t.to_step

    if first_error_step is not None and (
        first_unable_step is None or first_error_step <= first_unable_step
    ):
        overall = "INVALID"
    elif first_unable_step is not None:
        overall = "UNABLE_TO_VERIFY"
    elif first_error_step is not None:
        overall = "INVALID"
    else:
        overall = "VALID"

    return VerificationReport(
        overall_status=overall,  # type: ignore[arg-type]
        first_error_step=first_error_step,
        first_unable_step=first_unable_step,
        transitions=transitions,
    )
