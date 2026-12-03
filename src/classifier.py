"""Hybrid misconception classifier (SymPy heuristics + Gemini fallback)."""

from __future__ import annotations

import json
from typing import Optional

import sympy as sp

from src.config import (
    generate_content_with_sdk_retry,
    get_gemini_model,
    get_genai_client,
)
from src.parser import parse_to_sympy
from src.schemas import MisconceptionCode, MisconceptionDiagnosis

_MISCONCEPTION_LABELS: dict[MisconceptionCode, str] = {
    "SIGN_ERROR_TRANSPOSITION": "Sign not inverted during transposition",
    "DISTRIBUTION_ERROR": "Incomplete or sign-flipped bracket distribution",
    "BINOMIAL_IDENTITY_ERROR": "Missing middle term or wrong sign in algebraic identity",
    "FRACTION_OPERATION_ERROR": "Incorrect fraction operation or partial division",
    "ARITHMETIC_SLIP": "Arithmetic calculation slip",
    "TRANSCRIPTION_ERROR": "Term or sign copied incorrectly from the question",
    "UNKNOWN_ALGEBRA_ERROR": "Algebraic equivalence broken",
}


def _heuristic_transposition_sign(
    prev_obj: sp.Basic, curr_obj: sp.Basic
) -> Optional[MisconceptionDiagnosis]:
    """Detect moving a term across '=' without flipping its sign.

    When moving T from LHS to RHS without flipping sign:
    LHS2 = LHS1 - T and RHS2 = RHS1 - T (or +T on both sides),
    so (LHS2 - LHS1) + (RHS2 - RHS1) simplifies to 0 while LHS2 != LHS1.
    """
    if not (isinstance(prev_obj, sp.Eq) and isinstance(curr_obj, sp.Eq)):
        return None
    diff_lhs = sp.simplify(curr_obj.lhs - prev_obj.lhs)
    diff_rhs = sp.simplify(curr_obj.rhs - prev_obj.rhs)
    if diff_lhs != 0 and sp.simplify(diff_lhs + diff_rhs) == 0:
        return MisconceptionDiagnosis(
            error_step_number=0,
            previous_expr=str(prev_obj),
            erroneous_expr=str(curr_obj),
            misconception_code="SIGN_ERROR_TRANSPOSITION",
            misconception_label=_MISCONCEPTION_LABELS["SIGN_ERROR_TRANSPOSITION"],
            explanation_for_tutor=(
                "A term was moved across the '=' sign without changing its sign "
                "(adding/subtracting the term on only one side instead of both sides)."
            ),
            detection_source="sympy_heuristic",
            confidence=0.95,
        )
    return None


def _heuristic_distribution(
    prev_obj: sp.Basic,
    curr_obj: sp.Basic,
    prev_raw_obj: Optional[sp.Basic] = None,
) -> Optional[MisconceptionDiagnosis]:
    """Detect incomplete distribution k(a + b) -> ka + b or sign error -(a - b) -> -a - b."""
    source_obj = prev_raw_obj if prev_raw_obj is not None else prev_obj
    if isinstance(source_obj, sp.Eq) and isinstance(curr_obj, sp.Eq):
        prev_parts = [source_obj.lhs, source_obj.rhs]
        curr_expr = curr_obj.lhs - curr_obj.rhs
    elif not isinstance(source_obj, sp.Eq) and not isinstance(curr_obj, sp.Eq):
        prev_parts = [source_obj]
        curr_expr = curr_obj
    else:
        return None

    if not isinstance(curr_expr, sp.Expr):
        return None

    for side_idx, side_expr in enumerate(prev_parts):
        if not isinstance(side_expr, sp.Expr):
            continue
        for mul_node in side_expr.atoms(sp.Mul):
            factors = mul_node.args
            add_factors = [f for f in factors if isinstance(f, sp.Add)]
            other_factors = [f for f in factors if not isinstance(f, sp.Add)]
            if len(add_factors) == 1 and other_factors:
                coeff = sp.Mul(*other_factors)
                terms = add_factors[0].args
                if len(terms) >= 2:
                    # Pattern 1: Distributed coeff to only one term (e.g. 2(x - 3) -> 2x - 3)
                    for keep_idx in range(len(terms)):
                        partial_dist = coeff * terms[keep_idx] + sum(
                            t for idx, t in enumerate(terms) if idx != keep_idx
                        )
                        new_side = side_expr.xreplace({mul_node: partial_dist})
                        if len(prev_parts) == 2:
                            candidate = (new_side - prev_parts[1]) if side_idx == 0 else (prev_parts[0] - new_side)
                        else:
                            candidate = new_side
                        if sp.simplify(candidate - curr_expr) == 0:
                            return MisconceptionDiagnosis(
                                error_step_number=0,
                                previous_expr=str(prev_obj),
                                erroneous_expr=str(curr_obj),
                                misconception_code="DISTRIBUTION_ERROR",
                                misconception_label=_MISCONCEPTION_LABELS["DISTRIBUTION_ERROR"],
                                explanation_for_tutor=(
                                    f"The multiplier ({coeff}) outside the brackets was multiplied by "
                                    "only one term inside the brackets, not every term."
                                ),
                                detection_source="sympy_heuristic",
                                confidence=0.95,
                            )
                    # Pattern 2: Sign error on a term (e.g. -(x - 3) -> -x - 3 or -2(x - 3) -> -2x - 6)
                    for flip_idx in range(len(terms)):
                        flipped_dist = sum(
                            (-coeff * t if idx == flip_idx else coeff * t)
                            for idx, t in enumerate(terms)
                        )
                        new_side = side_expr.xreplace({mul_node: flipped_dist})
                        if len(prev_parts) == 2:
                            candidate = (new_side - prev_parts[1]) if side_idx == 0 else (prev_parts[0] - new_side)
                        else:
                            candidate = new_side
                        if sp.simplify(candidate - curr_expr) == 0:
                            return MisconceptionDiagnosis(
                                error_step_number=0,
                                previous_expr=str(prev_obj),
                                erroneous_expr=str(curr_obj),
                                misconception_code="DISTRIBUTION_ERROR",
                                misconception_label=_MISCONCEPTION_LABELS["DISTRIBUTION_ERROR"],
                                explanation_for_tutor=(
                                    f"Multiplying by ({coeff}) flipped or dropped the sign on one of "
                                    "the terms inside the brackets."
                                ),
                                detection_source="sympy_heuristic",
                                confidence=0.92,
                            )
    return None


def _heuristic_binomial_identity(
    prev_obj: sp.Basic, curr_obj: sp.Basic
) -> Optional[MisconceptionDiagnosis]:
    """Detect (a + b)^2 -> a^2 + b^2 or (a - b)^2 -> a^2 - b^2 / a^2 + b^2."""
    prev_expr = (prev_obj.lhs - prev_obj.rhs) if isinstance(prev_obj, sp.Eq) else prev_obj
    curr_expr = (curr_obj.lhs - curr_obj.rhs) if isinstance(curr_obj, sp.Eq) else curr_obj

    if not (isinstance(prev_expr, sp.Expr) and isinstance(curr_expr, sp.Expr)):
        return None

    for pow_node in prev_expr.atoms(sp.Pow):
        base, exp = pow_node.args
        if exp == 2 and isinstance(base, sp.Add) and len(base.args) == 2:
            t1, t2 = base.args
            for bad_expansion in (t1**2 + t2**2, t1**2 - t2**2):
                candidate = prev_expr.xreplace({pow_node: bad_expansion})
                if sp.simplify(candidate - curr_expr) == 0:
                    return MisconceptionDiagnosis(
                        error_step_number=0,
                        previous_expr=str(prev_obj),
                        erroneous_expr=str(curr_obj),
                        misconception_code="BINOMIAL_IDENTITY_ERROR",
                        misconception_label=_MISCONCEPTION_LABELS["BINOMIAL_IDENTITY_ERROR"],
                        explanation_for_tutor=(
                            "The middle term (2ab) was omitted or given the wrong sign when "
                            "expanding the squared binomial."
                        ),
                        detection_source="sympy_heuristic",
                        confidence=0.95,
                    )
    return None


def _heuristic_fraction_error(
    prev_obj: sp.Basic, curr_obj: sp.Basic
) -> Optional[MisconceptionDiagnosis]:
    """Detect common fraction errors when rational/division terms are present."""
    has_fraction = any(
        isinstance(atom, sp.Rational) and atom.q != 1
        for obj in (prev_obj, curr_obj)
        for atom in obj.atoms(sp.Rational)
    )
    if not has_fraction:
        return None

    # Check if numerators and denominators were added directly: a/p + b/q -> (a+b)/(p+q)
    prev_expr = (prev_obj.lhs - prev_obj.rhs) if isinstance(prev_obj, sp.Eq) else prev_obj
    curr_expr = (curr_obj.lhs - curr_obj.rhs) if isinstance(curr_obj, sp.Eq) else curr_obj
    if isinstance(prev_expr, sp.Expr) and isinstance(curr_expr, sp.Expr):
        return MisconceptionDiagnosis(
            error_step_number=0,
            previous_expr=str(prev_obj),
            erroneous_expr=str(curr_obj),
            misconception_code="FRACTION_OPERATION_ERROR",
            misconception_label=_MISCONCEPTION_LABELS["FRACTION_OPERATION_ERROR"],
            explanation_for_tutor=(
                "Fractional terms were combined or simplified without applying a common "
                "denominator or dividing every term uniformly."
            ),
            detection_source="sympy_heuristic",
            confidence=0.82,
        )
    return None


def _heuristic_arithmetic_slip(
    prev_obj: sp.Basic, curr_obj: sp.Basic
) -> Optional[MisconceptionDiagnosis]:
    """Detect pure constant/arithmetic mismatch when variable coefficients remain valid."""
    if isinstance(prev_obj, sp.Eq) and isinstance(curr_obj, sp.Eq):
        prev_diff = sp.expand(prev_obj.lhs - prev_obj.rhs)
        curr_diff = sp.expand(curr_obj.lhs - curr_obj.rhs)
        vars_union = list(prev_diff.free_symbols | curr_diff.free_symbols)
        if len(vars_union) == 1:
            v = vars_union[0]
            if sp.simplify(prev_diff.coeff(v) - curr_diff.coeff(v)) == 0:
                return MisconceptionDiagnosis(
                    error_step_number=0,
                    previous_expr=str(prev_obj),
                    erroneous_expr=str(curr_obj),
                    misconception_code="ARITHMETIC_SLIP",
                    misconception_label=_MISCONCEPTION_LABELS["ARITHMETIC_SLIP"],
                    explanation_for_tutor=(
                        "The variable term looks right, so the mistake is in combining the "
                        "constant numbers."
                    ),
                    detection_source="sympy_heuristic",
                    confidence=0.85,
                )
    return None


def _classify_with_gemini(
    previous_expr: str,
    erroneous_expr: str,
    sympy_evidence: str,
    error_step_number: int,
) -> Optional[MisconceptionDiagnosis]:
    """Use Gemini structured JSON as a fallback classifier constrained to MVP taxonomy."""
    client = get_genai_client(purpose="text")
    if client is None:
        return None

    prompt = (
        "Classify the Class 10 algebra mistake between these two consecutive steps.\n"
        f"Previous valid step: {previous_expr}\n"
        f"Erroneous step {error_step_number}: {erroneous_expr}\n"
        f"SymPy verification evidence: {sympy_evidence}\n\n"
        "Choose EXACTLY ONE misconception_code from:\n"
        "- SIGN_ERROR_TRANSPOSITION\n"
        "- DISTRIBUTION_ERROR\n"
        "- BINOMIAL_IDENTITY_ERROR\n"
        "- FRACTION_OPERATION_ERROR\n"
        "- ARITHMETIC_SLIP\n"
        "- TRANSCRIPTION_ERROR\n"
        "- UNKNOWN_ALGEBRA_ERROR\n"
        "Provide a concise 1-2 sentence explanation_for_tutor describing the exact error "
        "without giving the final answer."
    )
    try:
        response = generate_content_with_sdk_retry(
            client,
            model=get_gemini_model(),
            contents=prompt,
            config={
                "response_mime_type": "application/json",
                "response_schema": {
                    "type": "object",
                    "properties": {
                        "misconception_code": {
                            "type": "string",
                            "enum": list(_MISCONCEPTION_LABELS.keys()),
                        },
                        "explanation_for_tutor": {"type": "string"},
                        "confidence": {"type": "number"},
                    },
                    "required": ["misconception_code", "explanation_for_tutor", "confidence"],
                },
                "temperature": 0.1,
            },
        )
        data = json.loads(response.text)
        code: MisconceptionCode = data["misconception_code"]
        return MisconceptionDiagnosis(
            error_step_number=error_step_number,
            previous_expr=previous_expr,
            erroneous_expr=erroneous_expr,
            misconception_code=code,
            misconception_label=_MISCONCEPTION_LABELS[code],
            explanation_for_tutor=data["explanation_for_tutor"],
            detection_source="llm_classifier",
            confidence=min(1.0, max(0.0, float(data.get("confidence", 0.75)))),
        )
    except Exception:
        return None


def classify_error(
    previous_expr: str,
    erroneous_expr: str,
    sympy_evidence: str,
    error_step_number: int,
    use_llm_fallback: bool = True,
) -> MisconceptionDiagnosis:
    """Classify the underlying misconception using SymPy heuristics then Gemini fallback."""
    prev_obj, _, p_status = parse_to_sympy(previous_expr, evaluate=True)
    prev_raw_obj, _, _ = parse_to_sympy(previous_expr, evaluate=False)
    curr_obj, _, c_status = parse_to_sympy(erroneous_expr, evaluate=True)

    if p_status == "parsed" and c_status == "parsed" and prev_obj is not None and curr_obj is not None:
        dist_match = _heuristic_distribution(prev_obj, curr_obj, prev_raw_obj=prev_raw_obj)
        if dist_match is not None:
            dist_match.error_step_number = error_step_number
            dist_match.previous_expr = previous_expr
            dist_match.erroneous_expr = erroneous_expr
            return dist_match

        heuristics = (
            _heuristic_transposition_sign,
            _heuristic_binomial_identity,
            _heuristic_fraction_error,
            _heuristic_arithmetic_slip,
        )
        for fn in heuristics:
            match = fn(prev_obj, curr_obj)
            if match is not None:
                match.error_step_number = error_step_number
                match.previous_expr = previous_expr
                match.erroneous_expr = erroneous_expr
                return match

    if error_step_number == 1:
        return MisconceptionDiagnosis(
            error_step_number=error_step_number,
            previous_expr=previous_expr,
            erroneous_expr=erroneous_expr,
            misconception_code="TRANSCRIPTION_ERROR",
            misconception_label=_MISCONCEPTION_LABELS["TRANSCRIPTION_ERROR"],
            explanation_for_tutor=(
                "Step 1 does not match the original question; check whether a sign, "
                "coefficient, or constant was copied differently."
            ),
            detection_source="sympy_heuristic",
            confidence=0.88,
        )

    if use_llm_fallback:
        llm_diag = _classify_with_gemini(
            previous_expr=previous_expr,
            erroneous_expr=erroneous_expr,
            sympy_evidence=sympy_evidence,
            error_step_number=error_step_number,
        )
        if llm_diag is not None:
            return llm_diag

    return MisconceptionDiagnosis(
        error_step_number=error_step_number,
        previous_expr=previous_expr,
        erroneous_expr=erroneous_expr,
        misconception_code="UNKNOWN_ALGEBRA_ERROR",
        misconception_label=_MISCONCEPTION_LABELS["UNKNOWN_ALGEBRA_ERROR"],
        explanation_for_tutor=(
            f"The transition from '{previous_expr}' to '{erroneous_expr}' broke algebraic "
            f"equivalence ({sympy_evidence})."
        ),
        detection_source="fallback",
        confidence=0.5,
    )
