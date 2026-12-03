"""Pydantic JSON contracts shared across all ThinkBack AI modules."""

from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, Field

ConfidenceLevel = Literal["high", "medium", "low"]
ParseStatus = Literal["parsed", "syntax_error", "unsafe_rejected", "unsupported"]
StepKind = Literal["equation", "expression"]
VerificationOutcome = Literal["VALID", "INVALID", "UNABLE_TO_VERIFY"]

MisconceptionCode = Literal[
    "SIGN_ERROR_TRANSPOSITION",
    "DISTRIBUTION_ERROR",
    "BINOMIAL_IDENTITY_ERROR",
    "FRACTION_OPERATION_ERROR",
    "ARITHMETIC_SLIP",
    "TRANSCRIPTION_ERROR",
    "UNKNOWN_ALGEBRA_ERROR",
]

LearnerProfile = Literal["unknown", "quick_adjuster", "needs_scaffolding"]
StudentReplyEvaluation = Literal[
    "correct_fix",
    "problem_solved",
    "partial_progress",
    "still_confused",
    "repeated_error",
    "asking_for_answer",
    "unable_to_verify_reply",
]
PedagogicalStrategy = Literal[
    "socratic_nudge",
    "conceptual_rule_reminder",
    "analogous_worked_example",
    "guided_micro_scaffolding",
    "celebrate_and_advance",
    "problem_completed",
    "clarify_unverified_math",
]


class ExtractedStep(BaseModel):
    step_number: int = Field(..., ge=1)
    display_latex: str = Field(..., min_length=1)
    extracted_expr_text: str = Field(..., min_length=1)
    confidence: ConfidenceLevel = "high"
    ambiguous_portions: list[str] = Field(default_factory=list)


class ExtractionResult(BaseModel):
    in_scope: bool = True
    out_of_scope_reason: Optional[str] = None
    topic: str = "linear_equation_one_var"
    problem_transcription: str = ""
    problem_expr_text: Optional[str] = None
    problem_latex: Optional[str] = None
    steps: list[ExtractedStep] = Field(default_factory=list)
    api_error: Optional[str] = None
    cache_hit: bool = False
    preprocessing_ms: Optional[float] = None
    extraction_ms: Optional[float] = None
    attempts: int = 0
    attempt_durations_ms: list[float] = Field(default_factory=list)
    http_status: Optional[int] = None
    failure_category: Optional[str] = None


class ParsedStep(BaseModel):
    step_number: int
    raw_input_text: str
    parse_status: ParseStatus
    step_kind: Optional[StepKind] = None
    canonical_str: Optional[str] = None
    canonical_latex: Optional[str] = None
    variables: list[str] = Field(default_factory=list)
    parse_error: Optional[str] = None


class TransitionVerification(BaseModel):
    from_step: int
    to_step: int
    from_expr: str
    to_expr: str
    outcome: VerificationOutcome
    strategy_used: str
    sympy_evidence: str
    limitation_note: Optional[str] = None


class VerificationReport(BaseModel):
    overall_status: VerificationOutcome
    first_error_step: Optional[int] = None
    first_unable_step: Optional[int] = None
    transitions: list[TransitionVerification] = Field(default_factory=list)


class MisconceptionDiagnosis(BaseModel):
    error_step_number: int
    previous_expr: str
    erroneous_expr: str
    misconception_code: MisconceptionCode
    misconception_label: str
    explanation_for_tutor: str
    detection_source: Literal["sympy_heuristic", "llm_classifier", "fallback"]
    confidence: float = Field(..., ge=0.0, le=1.0)


class ChatTurn(BaseModel):
    role: Literal["student", "tutor"]
    message: str
    hint_level: Optional[int] = None
    strategy: Optional[PedagogicalStrategy] = None


class TutorSessionState(BaseModel):
    target_step_number: int
    original_equation_expr: Optional[str] = None
    previous_valid_expr: str
    erroneous_expr: str
    hint_level: int = Field(default=1, ge=1, le=4)
    attempts_on_step: int = Field(default=0, ge=0)
    confused_turns: int = Field(default=0, ge=0)
    learner_profile: LearnerProfile = "unknown"
    is_step_corrected: bool = False
    is_completed: bool = False
    is_problem_completed: bool = False
    corrected_expr: Optional[str] = None
    final_answer: Optional[str] = None
    substitution_check: Optional[str] = None
    history: list[ChatTurn] = Field(default_factory=list)


class TutorTurnOutput(BaseModel):
    student_reply_evaluation: Optional[StudentReplyEvaluation] = None
    pedagogical_strategy: PedagogicalStrategy
    tutor_message: str
    revealed_full_answer: bool = False
    used_fallback: bool = False
    api_error: Optional[str] = None
    llm_latency_ms: Optional[float] = None
    total_turn_ms: Optional[float] = None


class PerformanceMetrics(BaseModel):
    image_preprocessing_ms: Optional[float] = None
    original_image_bytes: Optional[int] = None
    processed_image_bytes: Optional[int] = None
    gemini_extraction_ms: Optional[float] = None
    extraction_cache_hit: Optional[bool] = None
    extraction_success: Optional[bool] = None
    extraction_attempts: Optional[int] = None
    extraction_attempt_durations_ms: list[float] = Field(default_factory=list)
    extraction_http_status: Optional[int] = None
    extraction_failure_category: Optional[str] = None
    math_parsing_ms: Optional[float] = None
    sympy_verification_ms: Optional[float] = None
    misconception_classification_ms: Optional[float] = None
    gemini_tutoring_ms: Optional[float] = None
    total_interaction_ms: Optional[float] = None
    turn_history_ms: list[dict] = Field(default_factory=list)
