"""Demo fixtures for Student A and Student B sharing the same problem & sample image.

Important: Only the initial problem transcription and simulated *student replies*
are defined here. All verification, diagnosis, state escalation, and tutor
messages run live through parser.py, verifier.py, classifier.py, and tutor.py.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from src.schemas import ExtractedStep, ExtractionResult

ASSETS_DIR = Path(__file__).resolve().parent
SHARED_IMAGE_PATH = ASSETS_DIR / "sample_problem.png"


@dataclass(frozen=True)
class DemoCase:
    key: str
    title: str
    subtitle: str
    image_path: Path
    extraction_fixture: ExtractionResult
    student_replies: list[str]


def _shared_extraction() -> ExtractionResult:
    return ExtractionResult(
        in_scope=True,
        topic="linear_equation_one_var",
        problem_transcription="Solve for x: 2(x - 3) + 4 = 12",
        problem_expr_text="2(x - 3) + 4 = 12",
        problem_latex="2(x - 3) + 4 = 12",
        steps=[
            ExtractedStep(
                step_number=1,
                display_latex="2(x - 3) + 4 = 12",
                extracted_expr_text="2(x - 3) + 4 = 12",
                confidence="high",
                ambiguous_portions=[],
            ),
            ExtractedStep(
                step_number=2,
                display_latex="2x - 3 + 4 = 12",
                extracted_expr_text="2x - 3 + 4 = 12",
                confidence="medium",
                ambiguous_portions=["Please confirm '- 3' after '2x' in Step 2."],
            ),
            ExtractedStep(
                step_number=3,
                display_latex="2x + 1 = 12",
                extracted_expr_text="2x + 1 = 12",
                confidence="high",
                ambiguous_portions=[],
            ),
            ExtractedStep(
                step_number=4,
                display_latex="2x = 11",
                extracted_expr_text="2x = 11",
                confidence="high",
                ambiguous_portions=[],
            ),
            ExtractedStep(
                step_number=5,
                display_latex=r"x = \frac{11}{2}",
                extracted_expr_text="x = 11/2",
                confidence="high",
                ambiguous_portions=[],
            ),
        ],
    )


STUDENT_A_DEMO = DemoCase(
    key="student_a",
    title="Student A — Quick Self-Correction (Distribution Error)",
    subtitle="Solves 2(x - 3) + 4 = 12, forgets to multiply 2 by -3, fixes on Level 1 nudge.",
    image_path=SHARED_IMAGE_PATH,
    extraction_fixture=_shared_extraction(),
    student_replies=[
        "Oh! I forgot to multiply 2 by -3. It should be 2x - 6 + 4 = 12",
    ],
)


STUDENT_B_DEMO = DemoCase(
    key="student_b",
    title="Student B — Needs Progressive Scaffolding (Same Problem & Mistake)",
    subtitle="Same question & bracket error as Student A; escalates through rule reminder & simpler example.",
    image_path=SHARED_IMAGE_PATH,
    extraction_fixture=_shared_extraction(),
    student_replies=[
        "I don't see the mistake, I multiplied 2 by x to get 2x!",
        "Wait, why does -3 change? Can you show me a simpler example?",
        "Oh! 2 times -3 is -6, so 2x - 6 + 4 = 12",
    ],
)

DEMO_CASES = {
    "student_a": STUDENT_A_DEMO,
    "student_b": STUDENT_B_DEMO,
}
