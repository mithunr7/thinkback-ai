"""Adaptive Socratic tutoring state machine and Gemini response generator.

State transitions and hint escalation are controlled deterministically in Python
(never left to LLM whim). Every student math correction is validated by SymPy.
"""

from __future__ import annotations

from functools import lru_cache
import re
import time
from typing import Optional, Tuple

import sympy as sp

from src.config import (
    MAX_HINT_LEVEL,
    generate_content_with_sdk_retry,
    get_gemini_model,
    get_genai_client,
    sanitize_api_error,
)
from src.parser import extract_math_candidate, parse_math_step, parse_to_sympy
from src.schemas import (
    ChatTurn,
    MisconceptionDiagnosis,
    PedagogicalStrategy,
    StudentReplyEvaluation,
    TutorSessionState,
    TutorTurnOutput,
)
from src.verifier import verify_transition

_STRATEGY_BY_LEVEL: dict[int, PedagogicalStrategy] = {
    1: "socratic_nudge",
    2: "conceptual_rule_reminder",
    3: "analogous_worked_example",
    4: "guided_micro_scaffolding",
}

_ANSWER_REQUEST_PATTERNS = (
    "tell me the answer",
    "give me the answer",
    "just solve it",
    "what is the answer",
    "show the full solution",
    "what is x",
)


@lru_cache(maxsize=64)
def _compute_forbidden_final_answer(previous_valid_expr: str) -> Optional[str]:
    """Find the final single-variable numeric solution so we can guard against leaks."""
    obj, _, status = parse_to_sympy(previous_valid_expr)
    if status != "parsed" or not isinstance(obj, sp.Eq) or len(obj.free_symbols) != 1:
        return None
    var = next(iter(obj.free_symbols))
    try:
        sol = sp.solveset(obj, var, domain=sp.S.Reals)
        if isinstance(sol, sp.FiniteSet) and len(sol) == 1:
            val = next(iter(sol))
            return f"{var.name} = {val}"
    except Exception:
        return None
    return None


def _contains_answer_leak(message: str, forbidden_answer: Optional[str]) -> bool:
    """Detect if the tutor text prematurely states the final numeric answer (e.g., 'x = 7')."""
    if not forbidden_answer:
        return False
    compact_msg = re.sub(r"\s+", "", message.lower())
    compact_ans = re.sub(r"\s+", "", forbidden_answer.lower())
    return compact_ans in compact_msg


def _check_isolated_solution(
    candidate_math: str, original_equation_expr: str
) -> Tuple[bool, Optional[str], Optional[str]]:
    """Check if candidate_math isolates the target variable equal to a numeric constant
    and verify that substituting it into original_equation_expr satisfies the equation.

    Supports both `x = 7` and `7 = x`.
    """
    cand_obj, _, cand_status = parse_to_sympy(candidate_math, evaluate=True)
    orig_obj, _, orig_status = parse_to_sympy(original_equation_expr, evaluate=True)
    if (
        cand_status != "parsed"
        or orig_status != "parsed"
        or not isinstance(cand_obj, sp.Eq)
        or not isinstance(orig_obj, sp.Eq)
        or len(orig_obj.free_symbols) != 1
    ):
        return False, None, None

    target_var = next(iter(orig_obj.free_symbols))
    sol_val: Optional[sp.Expr] = None

    if cand_obj.lhs == target_var and cand_obj.rhs.is_number and not cand_obj.rhs.free_symbols:
        sol_val = cand_obj.rhs
    elif cand_obj.rhs == target_var and cand_obj.lhs.is_number and not cand_obj.lhs.free_symbols:
        sol_val = cand_obj.lhs
    else:
        return False, None, None

    lhs_sub = sp.simplify(orig_obj.lhs.subs(target_var, sol_val))
    rhs_sub = sp.simplify(orig_obj.rhs.subs(target_var, sol_val))
    if sp.simplify(lhs_sub - rhs_sub) != 0:
        return False, None, None

    final_answer = f"{target_var.name} = {sol_val}"
    check_text = (
        f"Substitution check on `{original_equation_expr}` with `{final_answer}`: "
        f"`{lhs_sub} = {rhs_sub}` (both sides match)."
    )
    return True, final_answer, check_text


def _deterministic_fallback_message(
    diagnosis: MisconceptionDiagnosis,
    strategy: PedagogicalStrategy,
    state: TutorSessionState,
    evaluation: Optional[StudentReplyEvaluation] = None,
) -> str:
    """Produce a safe, misconception-aware pedagogical message if Gemini is unavailable."""
    code = diagnosis.misconception_code
    step_num = diagnosis.error_step_number
    prev_e = diagnosis.previous_expr
    bad_e = diagnosis.erroneous_expr

    if strategy == "problem_completed":
        return (
            f"Well done! You solved the equation cleanly and reached `{state.final_answer}`.\n\n"
            f"**Final Verification:** {state.substitution_check}"
        )

    if strategy == "celebrate_and_advance":
        return (
            f"Nice catch! `{state.corrected_expr}` is mathematically equivalent to `{prev_e}`. "
            "Keep going — try simplifying further to isolate the variable!"
        )

    if strategy == "clarify_unverified_math":
        return (
            "I couldn't automatically verify that expression format. "
            f"Could you write Step {step_num} as a single clean equation or expression (for example, `2x - 6 + 4 = 12`)?"
        )

    if strategy == "socratic_nudge":
        if code == "DISTRIBUTION_ERROR":
            return (
                f"Look closely at Step {step_num}: `{prev_e}` became `{bad_e}`. "
                "When a number sits right outside parentheses, how should it interact with *every* term inside?"
            )
        if code == "SIGN_ERROR_TRANSPOSITION":
            return (
                f"Check Step {step_num} where `{prev_e}` turned into `{bad_e}`. "
                "If you move a term to the other side of `=`, what happens to its sign?"
            )
        if code == "BINOMIAL_IDENTITY_ERROR":
            return (
                f"Take another look at Step {step_num}: `{prev_e}` -> `{bad_e}`. "
                "When you multiply `(a + b)(a + b)`, are there only two terms or is there a middle term too?"
            )
        if code == "FRACTION_OPERATION_ERROR":
            return (
                f"Check Step {step_num}: `{prev_e}` -> `{bad_e}`. "
                "Before combining or dividing fractions, check whether every term shares the same denominator or divisor."
            )
        return (
            f"Take a closer look at the transition to Step {step_num} (`{prev_e}` -> `{bad_e}`). "
            "Try plugging a simple test number or re-checking each operation on that line — what looks off?"
        )

    if strategy == "conceptual_rule_reminder":
        prefix = (
            "I won't give away the final answer yet, because you're very close! "
            if evaluation == "asking_for_answer"
            else "No problem — let's break down the rule behind this step. "
        )
        if code == "DISTRIBUTION_ERROR":
            return (
                prefix
                + "By the **distributive property**, `a(b + c) = ab + ac`. That means the factor outside the "
                f"brackets must multiply *both* terms inside, including keeping track of negative signs. "
                f"Try rewriting `{prev_e}` with that rule."
            )
        if code == "SIGN_ERROR_TRANSPOSITION":
            return (
                prefix
                + "Think of an equation like a balanced scale: to remove a term from one side, we apply the "
                "**opposite operation** to both sides (so `+` becomes `-`, and `-` becomes `+` on the other side). "
                f"How should Step {step_num} look if you apply the opposite operation to `{prev_e}`?"
            )
        if code == "BINOMIAL_IDENTITY_ERROR":
            return (
                prefix
                + "Remember the identity `(a + b)^2 = a^2 + 2ab + b^2` (or `a^2 - 2ab + b^2` when subtracting). "
                "Squaring a sum isn't just squaring each piece separately. Try expanding `{prev_e}` again."
            )
        return prefix + f"{diagnosis.explanation_for_tutor} How would you rewrite Step {step_num}?"

    if strategy == "analogous_worked_example":
        if code == "DISTRIBUTION_ERROR":
            return (
                "Let's try a simpler parallel example first:\n"
                "Suppose we have `3(x - 2) = 9`.\n"
                "- Multiply `3` by `x` -> `3x`\n"
                "- Multiply `3` by `-2` -> `-6`\n"
                "So `3(x - 2) = 9` becomes `3x - 6 = 9`.\n\n"
                f"Now apply that exact same pattern to your Step {step_num} starting from `{prev_e}`!"
            )
        if code == "SIGN_ERROR_TRANSPOSITION":
            return (
                "Let's look at a simpler parallel example:\n"
                "Suppose `x + 4 = 10`.\n"
                "To move `+ 4` away from `x`, we subtract `4` from both sides: `x = 10 - 4`.\n\n"
                f"Using that same idea on `{prev_e}`, what should Step {step_num} be?"
            )
        if code == "BINOMIAL_IDENTITY_ERROR":
            return (
                "Let's try a quick parallel example:\n"
                "`(x + 1)^2 = (x + 1)(x + 1) = x^2 + 2(x)(1) + 1^2 = x^2 + 2x + 1`.\n\n"
                f"Notice the middle `2 * first * second` term! Now try expanding `{prev_e}`."
            )
        return (
            "Let's try a simpler example with the same idea: if `2(y + 1) = 8`, expanding carefully gives "
            "`2y + 2 = 8`. Now look back at `{prev_e}` — how would you fix Step {step_num}?"
        )

    # Level 4: guided_micro_scaffolding
    if code == "DISTRIBUTION_ERROR":
        return (
            f"Let's fill in just one piece together from `{prev_e}`: "
            "multiply the outside number by the first term inside, **and** multiply it by the second term inside. "
            "Write out the expanded equation with both products (for example, `2x - ___ + ... = ...`)."
        )
    if code == "SIGN_ERROR_TRANSPOSITION":
        return (
            f"Let's do this one small piece at a time from `{prev_e}`: "
            "keep the variable term on the left, move the constant to the right, and flip its sign. "
            "What do you get on the right side before simplifying?"
        )
    return (
        f"Let's scaffold Step {step_num} from `{prev_e}`: rewrite just that single line fixing only the "
        "highlighted operation, without jumping ahead to the final answer."
    )


def _generate_tutor_message_with_gemini(
    diagnosis: MisconceptionDiagnosis,
    strategy: PedagogicalStrategy,
    state: TutorSessionState,
    evaluation: Optional[StudentReplyEvaluation],
    latest_student_message: Optional[str],
    use_llm: bool = True,
) -> Tuple[str, bool, Optional[str], float]:
    """Generate an adaptive tutor message via Gemini, with leak guard and safe fallback."""
    if not use_llm:
        return _deterministic_fallback_message(diagnosis, strategy, state, evaluation), True, None, 0.0

    client = get_genai_client(purpose="text")
    if client is None:
        return (
            _deterministic_fallback_message(diagnosis, strategy, state, evaluation),
            True,
            "GEMINI_API_KEY not configured; using deterministic tutoring fallback.",
            0.0,
        )

    forbidden_answer = _compute_forbidden_final_answer(diagnosis.previous_expr)
    strategy_instructions = {
        "socratic_nudge": (
            "Level 1 (Socratic Nudge): Point out the specific step transition and ask ONE concise "
            "guiding question so the student spots the slip themselves. Do NOT name the formal rule "
            "yet and do NOT give the corrected expression."
        ),
        "conceptual_rule_reminder": (
            "Level 2 (Conceptual Rule Reminder): Briefly explain the underlying Class 10 algebra rule "
            "in friendly language, then ask the student to retry rewriting ONLY that step."
        ),
        "analogous_worked_example": (
            "Level 3 (Analogous Worked Mini-Example): The student is still confused. Show a SHORT "
            "worked example using DIFFERENT, simpler numbers demonstrating the exact same rule, then "
            "ask them to apply it to their own equation."
        ),
        "guided_micro_scaffolding": (
            "Level 4 (Guided Micro-Scaffolding): Break the single step into a fill-in-the-blank prompt "
            "for that line only, still requiring the student to supply the missing number/sign and "
            "without stating the final solved value of the variable."
        ),
        "celebrate_and_advance": (
            "The student's intermediate step was verified VALID by SymPy, but the variable is NOT "
            "isolated yet! Briefly praise their progress and invite them to simplify further to isolate the variable."
        ),
        "problem_completed": (
            "The student has reached the final isolated solution and SymPy verified it by substitution! "
            "Congratulate them warmly, confirm the problem is complete (do NOT ask them to simplify further "
            "or give any more hints), and include the final substitution check."
        ),
        "clarify_unverified_math": (
            "SymPy could not automatically verify the student's written expression. Neutrally ask "
            "them to rewrite that step clearly as a standard equation or expression without assuming they are wrong."
        ),
    }[strategy]

    history_text = "\n".join(
        f"{t.role.upper()}: {t.message}" for t in state.history[-6:]
    ) or "(No prior turns)"

    prompt = (
        "You are ThinkBack AI, a warm, encouraging Class 10 maths tutor.\n"
        "STRICT RULES:\n"
        "- Never reveal the final solved value of the variable (e.g., never reveal the final answer).\n"
        "- Keep responses concise (2-5 short sentences), clear for a 15-year-old student.\n"
        "- Follow the assigned pedagogical strategy strictly.\n\n"
        f"Problem Context:\n"
        f"- Target Step: Step {diagnosis.error_step_number}\n"
        f"- Previous Valid Step: {diagnosis.previous_expr}\n"
        f"- Student's Erroneous Step: {diagnosis.erroneous_expr}\n"
        f"- Misconception: {diagnosis.misconception_label} ({diagnosis.explanation_for_tutor})\n"
        f"- Student Learner Profile: {state.learner_profile}\n"
        f"- Current Hint Level: {state.hint_level}/4\n"
        f"- Latest Student Reply Evaluation: {evaluation}\n"
        f"- Latest Student Message: {latest_student_message or '(Initial turn)'}\n\n"
        f"Recent Conversation:\n{history_text}\n\n"
        f"ASSIGNED STRATEGY:\n{strategy_instructions}\n"
    )
    if state.corrected_expr:
        prompt += f"- Verified Student Correction: {state.corrected_expr}\n"

    t_llm = time.perf_counter()
    try:
        response = generate_content_with_sdk_retry(
            client,
            model=get_gemini_model(),
            contents=prompt,
            config={"temperature": 0.4},
        )
        llm_ms = round((time.perf_counter() - t_llm) * 1000.0, 2)
        msg = (response.text or "").strip()
        if not msg:
            raise ValueError("Empty response from Gemini")
        if strategy not in ("celebrate_and_advance", "problem_completed") and _contains_answer_leak(
            msg, forbidden_answer
        ):
            return (
                _deterministic_fallback_message(diagnosis, strategy, state, evaluation),
                True,
                "Blocked potential final-answer leak in LLM output; used safe fallback.",
                llm_ms,
            )
        if strategy == "problem_completed" and state.substitution_check:
            if state.substitution_check not in msg:
                msg = f"{msg}\n\n**Final Verification:** {state.substitution_check}"
        return msg, False, None, llm_ms
    except Exception as exc:
        llm_ms = round((time.perf_counter() - t_llm) * 1000.0, 2)
        return (
            _deterministic_fallback_message(diagnosis, strategy, state, evaluation),
            True,
            f"Gemini API fallback triggered: {sanitize_api_error(exc)}",
            llm_ms,
        )


def init_tutor_session(
    diagnosis: MisconceptionDiagnosis,
    use_llm: bool = True,
    original_equation_expr: Optional[str] = None,
) -> Tuple[TutorSessionState, TutorTurnOutput]:
    """Initialize a Level 1 tutoring session from a MisconceptionDiagnosis."""
    t_start = time.perf_counter()
    state = TutorSessionState(
        target_step_number=diagnosis.error_step_number,
        original_equation_expr=original_equation_expr or diagnosis.previous_expr,
        previous_valid_expr=diagnosis.previous_expr,
        erroneous_expr=diagnosis.erroneous_expr,
        hint_level=1,
        attempts_on_step=0,
        confused_turns=0,
        learner_profile="unknown",
        is_step_corrected=False,
        is_completed=False,
        is_problem_completed=False,
    )
    strategy: PedagogicalStrategy = "socratic_nudge"
    msg, used_fallback, api_err, llm_ms = _generate_tutor_message_with_gemini(
        diagnosis=diagnosis,
        strategy=strategy,
        state=state,
        evaluation=None,
        latest_student_message=None,
        use_llm=use_llm,
    )
    state.history.append(
        ChatTurn(role="tutor", message=msg, hint_level=1, strategy=strategy)
    )
    output = TutorTurnOutput(
        student_reply_evaluation=None,
        pedagogical_strategy=strategy,
        tutor_message=msg,
        revealed_full_answer=False,
        used_fallback=used_fallback,
        api_error=api_err,
        llm_latency_ms=llm_ms,
        total_turn_ms=round((time.perf_counter() - t_start) * 1000.0, 2),
    )
    return state, output


def process_student_reply(
    state: TutorSessionState,
    diagnosis: MisconceptionDiagnosis,
    student_message: str,
    use_llm: bool = True,
) -> Tuple[TutorSessionState, TutorTurnOutput]:
    """Evaluate a student's reply via SymPy + deterministic state machine and respond."""
    t_start = time.perf_counter()
    if state.is_completed or state.is_problem_completed:
        # Terminal success state: do not escalate hints or generate further tutoring hints.
        done_msg = (
            f"This problem is already complete (`{state.final_answer}`)."
            + (f" {state.substitution_check}" if state.substitution_check else "")
        )
        return state.model_copy(deep=True), TutorTurnOutput(
            student_reply_evaluation="problem_solved",
            pedagogical_strategy="problem_completed",
            tutor_message=done_msg,
            revealed_full_answer=False,
            used_fallback=True,
            api_error=None,
            llm_latency_ms=0.0,
            total_turn_ms=round((time.perf_counter() - t_start) * 1000.0, 2),
        )

    updated = state.model_copy(deep=True)
    updated.history.append(ChatTurn(role="student", message=student_message))
    original_eq = updated.original_equation_expr or updated.previous_valid_expr

    candidate_math = extract_math_candidate(student_message)
    evaluation: StudentReplyEvaluation
    strategy: PedagogicalStrategy

    if candidate_math is not None:
        prev_parsed = parse_math_step(
            updated.previous_valid_expr, step_number=max(0, updated.target_step_number - 1)
        )
        cand_parsed = parse_math_step(
            candidate_math, step_number=updated.target_step_number
        )
        check = verify_transition(prev_parsed, cand_parsed)

        if check.outcome == "VALID":
            updated.is_step_corrected = True
            updated.corrected_expr = candidate_math
            updated.attempts_on_step += 1
            # Infer learner profile from how quickly they adjusted
            if updated.hint_level == 1 and updated.confused_turns == 0:
                updated.learner_profile = "quick_adjuster"
            elif updated.learner_profile == "unknown":
                updated.learner_profile = (
                    "needs_scaffolding" if updated.confused_turns >= 2 else "quick_adjuster"
                )

            # Check terminal success state: variable isolated equal to numeric constant & verified on original eq
            is_solved, final_ans, sub_check = _check_isolated_solution(
                candidate_math, original_eq
            )
            if is_solved:
                updated.is_completed = True
                updated.is_problem_completed = True
                updated.final_answer = final_ans
                updated.substitution_check = sub_check
                evaluation = "problem_solved"
                strategy = "problem_completed"
            else:
                evaluation = "correct_fix"
                strategy = "celebrate_and_advance"

        elif check.outcome == "UNABLE_TO_VERIFY":
            evaluation = "unable_to_verify_reply"
            strategy = "clarify_unverified_math"
            # Do not escalate hint_level or penalize student for unverified syntax

        else:
            # INVALID math attempt
            updated.attempts_on_step += 1
            updated.confused_turns += 1
            if candidate_math.replace(" ", "") == updated.erroneous_expr.replace(" ", ""):
                evaluation = "repeated_error"
            else:
                evaluation = "still_confused"
            updated.hint_level = min(MAX_HINT_LEVEL, updated.hint_level + 1)
            if updated.hint_level >= 3:
                updated.learner_profile = "needs_scaffolding"
            strategy = _STRATEGY_BY_LEVEL[updated.hint_level]
    else:
        # Verbal / conceptual response (no parseable math expression)
        lowered = student_message.lower()
        if any(pat in lowered for pat in _ANSWER_REQUEST_PATTERNS):
            evaluation = "asking_for_answer"
        else:
            evaluation = "still_confused"
        updated.attempts_on_step += 1
        updated.confused_turns += 1
        updated.hint_level = min(MAX_HINT_LEVEL, updated.hint_level + 1)
        if updated.hint_level >= 3:
            updated.learner_profile = "needs_scaffolding"
        strategy = _STRATEGY_BY_LEVEL[updated.hint_level]

    msg, used_fallback, api_err, llm_ms = _generate_tutor_message_with_gemini(
        diagnosis=diagnosis,
        strategy=strategy,
        state=updated,
        evaluation=evaluation,
        latest_student_message=student_message,
        use_llm=use_llm,
    )
    updated.history.append(
        ChatTurn(
            role="tutor",
            message=msg,
            hint_level=updated.hint_level,
            strategy=strategy,
        )
    )
    output = TutorTurnOutput(
        student_reply_evaluation=evaluation,
        pedagogical_strategy=strategy,
        tutor_message=msg,
        revealed_full_answer=False,
        used_fallback=used_fallback,
        api_error=api_err,
        llm_latency_ms=llm_ms,
        total_turn_ms=round((time.perf_counter() - t_start) * 1000.0, 2),
    )
    return updated, output
