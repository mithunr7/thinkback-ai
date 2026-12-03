"""Tests verifying Student A vs Student B trajectories on the real tutor state machine."""

from src.classifier import classify_error
from src.tutor import init_tutor_session, process_student_reply


def _shared_diagnosis():
    return classify_error(
        previous_expr="2(x - 3) + 4 = 12",
        erroneous_expr="2x - 3 + 4 = 12",
        sympy_evidence="Expected real solution set {7}, got {11/2}.",
        error_step_number=2,
        use_llm_fallback=False,
    )


def test_student_a_quick_learner_fixes_on_level_1():
    diag = _shared_diagnosis()
    state, turn1 = init_tutor_session(diag, use_llm=False)

    assert state.hint_level == 1
    assert turn1.pedagogical_strategy == "socratic_nudge"

    state, turn2 = process_student_reply(
        state, diag, "Oh! I forgot to multiply 2 by -3, so it is 2x - 6 + 4 = 12", use_llm=False
    )
    assert turn2.student_reply_evaluation == "correct_fix"
    assert turn2.pedagogical_strategy == "celebrate_and_advance"
    assert state.is_step_corrected is True
    assert state.learner_profile == "quick_adjuster"
    assert state.hint_level == 1


def test_student_b_escalates_through_rule_and_example_before_solving():
    diag = _shared_diagnosis()
    state, turn1 = init_tutor_session(diag, use_llm=False)
    assert turn1.pedagogical_strategy == "socratic_nudge"

    # Turn 1: Student B is confused -> Level 2 conceptual rule reminder
    state, turn2 = process_student_reply(
        state, diag, "I don't understand what's wrong, I multiplied 2 by x!", use_llm=False
    )
    assert state.hint_level == 2
    assert turn2.pedagogical_strategy == "conceptual_rule_reminder"
    assert state.is_step_corrected is False

    # Turn 2: Student B still stuck -> Level 3 analogous worked example
    state, turn3 = process_student_reply(
        state, diag, "Still confused, can you show me an example or just tell me the answer?", use_llm=False
    )
    assert state.hint_level == 3
    assert turn3.pedagogical_strategy == "analogous_worked_example"
    assert state.learner_profile == "needs_scaffolding"
    assert turn3.revealed_full_answer is False

    # Turn 3: Student B gets it after the simpler example
    state, turn4 = process_student_reply(
        state, diag, "2x - 6 + 4 = 12", use_llm=False
    )
    assert turn4.student_reply_evaluation == "correct_fix"
    assert state.is_step_corrected is True
    assert state.learner_profile == "needs_scaffolding"


def test_unverified_math_reply_does_not_penalize_student():
    diag = _shared_diagnosis()
    state, _ = init_tutor_session(diag, use_llm=False)

    # Stretch goal quadratic in reply -> UNABLE_TO_VERIFY -> neutral clarification, no escalation
    state, turn = process_student_reply(
        state, diag, "x^2 - 5x + 6 = 0", use_llm=False
    )
    assert turn.student_reply_evaluation == "unable_to_verify_reply"
    assert turn.pedagogical_strategy == "clarify_unverified_math"
    assert state.hint_level == 1


def test_intermediate_valid_equation_does_not_complete_session():
    diag = _shared_diagnosis()
    state, _ = init_tutor_session(diag, use_llm=False)

    state, turn = process_student_reply(state, diag, "2x = 14", use_llm=False)
    assert turn.student_reply_evaluation == "correct_fix"
    assert turn.pedagogical_strategy == "celebrate_and_advance"
    assert state.is_step_corrected is True
    assert state.is_completed is False
    assert state.is_problem_completed is False
    assert state.final_answer is None


def test_isolated_x_equals_7_completes_session_with_substitution_check():
    diag = _shared_diagnosis()
    state, _ = init_tutor_session(diag, use_llm=False)

    # Escalate once first, then reach x = 7
    state, _ = process_student_reply(state, diag, "I am stuck", use_llm=False)
    assert state.hint_level == 2

    state, turn_intermediate = process_student_reply(state, diag, "2x = 14", use_llm=False)
    assert state.is_completed is False
    assert turn_intermediate.pedagogical_strategy == "celebrate_and_advance"

    state, turn_final = process_student_reply(state, diag, "x = 7", use_llm=False)
    assert turn_final.student_reply_evaluation == "problem_solved"
    assert turn_final.pedagogical_strategy == "problem_completed"
    assert state.is_completed is True
    assert state.is_problem_completed is True
    assert state.final_answer == "x = 7"
    assert state.hint_level == 2  # Stopped escalating
    assert state.substitution_check is not None
    assert "12 = 12" in state.substitution_check
    assert "simplify" not in turn_final.tutor_message.lower()


def test_symmetric_7_equals_x_completes_session():
    diag = _shared_diagnosis()
    state, _ = init_tutor_session(diag, use_llm=False)

    state, turn_final = process_student_reply(state, diag, "7 = x", use_llm=False)
    assert turn_final.student_reply_evaluation == "problem_solved"
    assert turn_final.pedagogical_strategy == "problem_completed"
    assert state.is_completed is True
    assert state.final_answer == "x = 7"
    assert state.learner_profile == "quick_adjuster"


def test_incorrect_final_answer_does_not_complete_session():
    diag = _shared_diagnosis()
    state, _ = init_tutor_session(diag, use_llm=False)

    state, turn = process_student_reply(state, diag, "x = 8", use_llm=False)
    assert state.is_completed is False
    assert state.is_problem_completed is False
    assert state.final_answer is None
    assert turn.pedagogical_strategy != "problem_completed"
    assert state.hint_level == 2


def test_final_answer_verified_against_original_equation_when_error_is_later_step():
    # Error occurs at Step 3 (2x - 2 = 12 -> 2x = 10), while original equation is 2(x - 3) + 4 = 12
    later_diag = classify_error(
        previous_expr="2x - 2 = 12",
        erroneous_expr="2x = 10",
        sympy_evidence="Expected {7}, got {5}.",
        error_step_number=3,
        use_llm_fallback=False,
    )
    state, _ = init_tutor_session(
        later_diag,
        use_llm=False,
        original_equation_expr="2(x - 3) + 4 = 12",
    )

    state, turn = process_student_reply(state, later_diag, "x = 7", use_llm=False)
    assert state.is_completed is True
    assert state.substitution_check is not None
    assert "2(x - 3) + 4 = 12" in state.substitution_check
    assert "12 = 12" in state.substitution_check
    assert turn.pedagogical_strategy == "problem_completed"


def test_no_further_hints_generated_after_completion():
    diag = _shared_diagnosis()
    state, _ = init_tutor_session(diag, use_llm=False)

    state, _ = process_student_reply(state, diag, "x = 7", use_llm=False)
    assert state.is_completed is True
    history_len_at_completion = len(state.history)
    hint_level_at_completion = state.hint_level

    state_after, turn_after = process_student_reply(
        state, diag, "Wait, do I need to simplify anything else?", use_llm=False
    )
    assert state_after.is_completed is True
    assert state_after.hint_level == hint_level_at_completion
    assert len(state_after.history) == history_len_at_completion
    assert turn_after.pedagogical_strategy == "problem_completed"
