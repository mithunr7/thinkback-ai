"""Tests verifying Student A & B demo fixtures, extractor safety, and API failure resilience."""

from pathlib import Path

from assets.demo_scripts import DEMO_CASES, STUDENT_A_DEMO, STUDENT_B_DEMO
from src.classifier import classify_error
from src.extractor import extract_from_image, validate_extracted_steps_with_parser
from src.parser import parse_math_step
from src.schemas import ExtractedStep, ExtractionResult
from src.tutor import init_tutor_session, process_student_reply
from src.verifier import verify_solution


def test_demo_a_and_b_share_same_problem_and_image_with_distinct_trajectories():
    assert STUDENT_A_DEMO.image_path == STUDENT_B_DEMO.image_path
    assert (
        STUDENT_A_DEMO.extraction_fixture.problem_expr_text
        == STUDENT_B_DEMO.extraction_fixture.problem_expr_text
    )
    assert STUDENT_A_DEMO.student_replies != STUDENT_B_DEMO.student_replies

    for key, demo in DEMO_CASES.items():
        assert Path(demo.image_path).exists(), f"Missing image for {key}"
        ext = demo.extraction_fixture
        parsed_steps = [parse_math_step(s.extracted_expr_text, s.step_number) for s in ext.steps]
        assert all(p.parse_status == "parsed" for p in parsed_steps)

        report = verify_solution(ext.problem_expr_text, parsed_steps)
        assert report.overall_status == "INVALID"
        assert report.first_error_step == 2

        err_trans = next(t for t in report.transitions if t.to_step == 2)
        diag = classify_error(
            previous_expr=err_trans.from_expr,
            erroneous_expr=err_trans.to_expr,
            sympy_evidence=err_trans.sympy_evidence,
            error_step_number=2,
            use_llm_fallback=False,
        )
        assert diag.misconception_code == "DISTRIBUTION_ERROR"

        state, _ = init_tutor_session(diag, use_llm=False)
        for reply in demo.student_replies:
            state, _ = process_student_reply(state, diag, reply, use_llm=False)

        assert state.is_step_corrected is True
        if key == "student_a":
            assert state.learner_profile == "quick_adjuster"
            assert state.hint_level == 1
        else:
            assert state.learner_profile == "needs_scaffolding"
            assert state.hint_level == 3


def test_extractor_flags_unsafe_or_unparseable_output_for_confirmation():
    raw = ExtractionResult(
        in_scope=True,
        topic="linear_equation_one_var",
        problem_transcription="2x + 5 = 11",
        steps=[
            ExtractedStep(
                step_number=1,
                display_latex="2x + 5 = 11",
                extracted_expr_text="__import__('os').system('ls')",
                confidence="high",
                ambiguous_portions=[],
            )
        ],
    )
    validated = validate_extracted_steps_with_parser(raw)
    assert validated.steps[0].confidence == "low"
    assert len(validated.steps[0].ambiguous_portions) >= 1


def test_missing_api_key_does_not_crash_extractor(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    res = extract_from_image(b"fake_image_bytes", mime_type="image/png")
    assert res.api_error is not None
    assert res.steps == []
