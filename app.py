"""ThinkBack AI — Class 10 Math Tutor (Minimal Educational SaaS UI)."""

from __future__ import annotations

import html
from pathlib import Path
import time
from typing import Optional

import streamlit as st

from assets.demo_scripts import DEMO_CASES, DemoCase
from src.classifier import classify_error
from src.config import get_gemini_api_key, get_gemini_model
from src.extractor import extract_from_image
from src.parser import parse_math_step
from src.schemas import (
    ExtractionResult,
    MisconceptionDiagnosis,
    ParsedStep,
    PerformanceMetrics,
    TutorSessionState,
    VerificationReport,
)
from src.tutor import init_tutor_session, process_student_reply
from src.verifier import verify_solution

st.set_page_config(
    page_title="ThinkBack AI — Class 10 Math Tutor",
    page_icon="📐",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# Palette tokens
BG = "#F8F8F4"
SURFACE = "#FFFFFF"
PRIMARY = "#245B50"
HEADING = "#193C35"
SECONDARY = "#69776F"
BORDER = "#E7E8E1"
SUCCESS_BG = "#E9F1EC"
ERROR_BG = "#F8EDEA"
INFO_BG = "#EEF1F8"
AMBER_BG = "#FDF6E7"
AMBER_BORDER = "#E6C78B"
AMBER_TEXT = "#7A5410"

_STRATEGY_FRIENDLY = {
    "socratic_nudge": "Level 1 • Guiding Question",
    "conceptual_rule_reminder": "Level 2 • Concept Reminder",
    "analogous_worked_example": "Level 3 • Simpler Example",
    "guided_micro_scaffolding": "Level 4 • Step-by-Step Scaffold",
    "celebrate_and_advance": "Valid Step • Keep Going",
    "problem_completed": "Solved • Session Complete",
    "clarify_unverified_math": "Clarification Needed",
}

_PROFILE_FRIENDLY = {
    "unknown": "Evaluating",
    "quick_adjuster": "Adjusts Quickly",
    "needs_scaffolding": "Benefits from Examples",
}

_STEP_LOGO_SVG = """
<svg width="28" height="28" viewBox="0 0 28 28" fill="none" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">
  <rect width="28" height="28" rx="8" fill="#245B50"/>
  <path d="M8 18.5L13 9.5L16.5 15L20 10.5" stroke="#F8F8F4" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/>
  <circle cx="20" cy="10.5" r="1.75" fill="#E9F1EC"/>
</svg>
"""

_HERO_ILLUSTRATION_SVG = """
<svg width="360" height="56" viewBox="0 0 360 56" fill="none" xmlns="http://www.w3.org/2000/svg" aria-hidden="true" style="pointer-events:none;">
  <path d="M18 44H86" stroke="#D9CEBA" stroke-width="1.3" stroke-linecap="round"/>
  <path d="M52 10V48" stroke="#D9CEBA" stroke-width="1.3" stroke-linecap="round"/>
  <path d="M24 42C36 14 68 14 80 42" stroke="#245B50" stroke-width="1.8" stroke-linecap="round"/>
  <circle cx="52" cy="21" r="2.6" fill="#6B84A3"/>

  <path d="M126 28H234" stroke="#E7E8E1" stroke-width="1.2" stroke-dasharray="3 3"/>
  <text x="132" y="21" fill="#69776F" font-size="11.5" font-weight="500" font-family="Inter, sans-serif">2(x − 3) = 8</text>
  <text x="158" y="44" fill="#245B50" font-size="11.5" font-weight="600" font-family="Inter, sans-serif">x = 7</text>
  <path d="M196 39L200 43L208 34" stroke="#245B50" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"/>

  <path d="M278 44L306 14L340 44H278Z" stroke="#6B84A3" stroke-width="1.6" stroke-linejoin="round"/>
  <path d="M278 37H285V44" stroke="#D9CEBA" stroke-width="1.3"/>
  <path d="M326 44C326 39.5 328.5 36.5 332 35" stroke="#245B50" stroke-width="1.3" stroke-linecap="round"/>
</svg>
"""


def _render_html(markup: str) -> None:
    """Render trusted static HTML/CSS without CommonMark 4-space code-block escaping."""
    cleaned_lines = [line.strip() for line in markup.splitlines() if line.strip()]
    st.markdown("\n".join(cleaned_lines), unsafe_allow_html=True)


def _get_active_nav_key() -> str:
    screen = st.session_state.get("current_screen", "landing")
    if screen == "upload":
        return "nav_upload"
    if screen == "workspace":
        demo_key = st.session_state.get("active_demo_key")
        if demo_key == "student_a":
            return "nav_demo_a"
        if demo_key == "student_b":
            return "nav_demo_b"
        return "nav_workspace"
    return "nav_home"


def _inject_custom_css() -> None:
    active_nav = _get_active_nav_key()
    _render_html(
        f"""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

        html, body, [class*="css"] {{
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
            color: {HEADING};
        }}
        .stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"], .main, .stMain {{
            background-color: {BG};
            border: none !important;
            box-shadow: none !important;
            outline: none !important;
        }}
        .stApp:focus,
        .stApp:focus-visible,
        [data-testid="stAppViewContainer"]:focus,
        [data-testid="stAppViewContainer"]:focus-visible,
        [data-testid="stMain"]:focus,
        [data-testid="stMain"]:focus-visible,
        .main:focus,
        .main:focus-visible,
        .stMain:focus,
        .stMain:focus-visible,
        [data-testid="stMainBlockContainer"]:focus,
        [data-testid="stMainBlockContainer"]:focus-visible,
        .block-container:focus,
        .block-container:focus-visible {{
            outline: none !important;
            box-shadow: none !important;
            border: none !important;
        }}
        /* Streamlit's stMain:focus-visible::before draws a sticky 100%-wide grey inset box-shadow rect at top:3.75rem */
        .stApp:focus::before,
        .stApp:focus-visible::before,
        .stApp[data-focus-visible]::before,
        [data-testid="stAppViewContainer"]:focus::before,
        [data-testid="stAppViewContainer"]:focus-visible::before,
        [data-testid="stAppViewContainer"][data-focus-visible]::before,
        [data-testid="stMain"]:focus::before,
        [data-testid="stMain"]:focus-visible::before,
        [data-testid="stMain"][data-focus-visible]::before,
        .main:focus::before,
        .main:focus-visible::before,
        .stMain:focus::before,
        .stMain:focus-visible::before {{
            content: none !important;
            display: none !important;
            box-shadow: none !important;
            border: none !important;
            outline: none !important;
        }}
        [data-testid="stHeader"], [data-testid="stToolbar"], [data-testid="stDecoration"] {{
            display: none !important;
        }}
        [data-testid="stSidebar"], [data-testid="collapsedControl"] {{
            display: none !important;
        }}
        .block-container {{
            max-width: 1120px;
            padding-top: 1.05rem;
            padding-bottom: 2rem;
            border: none !important;
            box-shadow: none !important;
        }}
        h1, h2, h3, h4 {{
            color: {HEADING};
            letter-spacing: -0.02em;
        }}
        .tb-nav-brand {{
            display: flex;
            align-items: center;
            gap: 0.6rem;
            padding: 0.1rem 0;
            white-space: nowrap;
        }}
        .tb-nav-title {{
            font-size: 1.05rem;
            font-weight: 700;
            color: {HEADING};
            line-height: 1.15;
        }}
        .tb-nav-sub {{
            font-size: 0.78rem;
            color: {SECONDARY};
            font-weight: 500;
        }}
        /* Clean text navigation without button outlines */
        .st-key-nav_home button,
        .st-key-nav_upload button,
        .st-key-nav_demo_a button,
        .st-key-nav_demo_b button,
        .st-key-nav_workspace button {{
            background: transparent !important;
            border: none !important;
            border-bottom: 2px solid transparent !important;
            border-radius: 0 !important;
            box-shadow: none !important;
            color: {SECONDARY} !important;
            font-weight: 500 !important;
            font-size: 0.93rem !important;
            padding: 0.3rem 0.45rem !important;
            min-height: 2rem !important;
            white-space: nowrap !important;
        }}
        .st-key-nav_home button:hover,
        .st-key-nav_upload button:hover,
        .st-key-nav_demo_a button:hover,
        .st-key-nav_demo_b button:hover,
        .st-key-nav_workspace button:hover {{
            background: transparent !important;
            border: none !important;
            border-bottom: 2px solid #C7DDD0 !important;
            color: {HEADING} !important;
        }}
        .st-key-{active_nav} button {{
            color: {PRIMARY} !important;
            font-weight: 600 !important;
            border-bottom: 2px solid {PRIMARY} !important;
        }}
        .tb-hero {{
            max-width: 720px;
            margin: 0.15rem auto 0.55rem auto;
            text-align: center;
        }}
        .tb-hero-svg {{
            display: flex;
            justify-content: center;
            align-items: center;
            margin: 0.55rem auto 0.75rem auto;
            pointer-events: none;
        }}
        .tb-pill {{
            display: inline-block;
            background: {INFO_BG};
            color: {PRIMARY};
            border: 1px solid {BORDER};
            padding: 0.28rem 0.82rem;
            border-radius: 999px;
            font-size: 0.8rem;
            font-weight: 600;
            margin-bottom: 0.55rem;
        }}
        .tb-hero-h1 {{
            font-size: clamp(2.1rem, 4vw, 2.9rem);
            font-weight: 700;
            line-height: 1.13;
            color: {HEADING};
            margin: 0.25rem 0 0.65rem 0;
        }}
        .tb-hero-desc {{
            font-size: 1.03rem;
            line-height: 1.58;
            color: {SECONDARY};
            margin: 0 auto 0.25rem auto;
            max-width: 590px;
        }}
        .tb-card {{
            background: {SURFACE};
            border: 1px solid {BORDER};
            border-radius: 14px;
            padding: 1.15rem 1.25rem;
            margin-bottom: 0.65rem;
        }}
        .tb-feature-card {{
            min-height: 148px;
            display: flex;
            flex-direction: column;
            justify-content: flex-start;
        }}
        .tb-scope-card {{
            min-height: 184px;
        }}
        .tb-feature-title {{
            font-size: 1rem;
            font-weight: 600;
            color: {HEADING};
            margin-bottom: 0.35rem;
        }}
        .tb-feature-body {{
            font-size: 0.92rem;
            line-height: 1.55;
            color: {SECONDARY};
        }}
        .tb-step-card {{
            background: {SURFACE};
            border: 1px solid {BORDER};
            border-radius: 10px;
            padding: 0.62rem 0.9rem;
            margin-bottom: 0.25rem;
        }}
        .tb-step-valid {{
            background: {SUCCESS_BG};
            border-color: #C7DDD0;
        }}
        .tb-step-error {{
            background: {ERROR_BG};
            border-color: #E5C6BE;
        }}
        .tb-step-follow {{
            background: {INFO_BG};
            border-color: #CBD4E6;
        }}
        .tb-step-uncertain {{
            background: {AMBER_BG};
            border-color: {AMBER_BORDER};
        }}
        .tb-badge {{
            display: inline-block;
            font-size: 0.76rem;
            font-weight: 600;
            padding: 0.16rem 0.55rem;
            border-radius: 999px;
            border: 1px solid {BORDER};
            background: {SURFACE};
            color: {SECONDARY};
            white-space: nowrap;
        }}
        .tb-badge-valid {{
            background: {SURFACE};
            color: {PRIMARY};
            border-color: #B7D3C2;
        }}
        .tb-badge-error {{
            background: {SURFACE};
            color: #9A3B2B;
            border-color: #E2B9AF;
        }}
        .tb-badge-follow {{
            background: {SURFACE};
            color: #39506B;
            border-color: #BAC6DD;
        }}
        .tb-badge-amber {{
            background: {SURFACE};
            color: {AMBER_TEXT};
            border-color: {AMBER_BORDER};
        }}
        .tb-ws-sub {{
            font-size: 0.94rem;
            font-weight: 500;
            color: {SECONDARY};
            margin: 0.1rem 0 0.55rem 0;
        }}
        .tb-fallback-note {{
            background: #F2F3EE;
            border: 1px solid {BORDER};
            border-radius: 10px;
            padding: 0.5rem 0.8rem;
            margin: 0.45rem 0 0.65rem 0;
            font-size: 0.83rem;
            color: {SECONDARY};
        }}
        .tb-step-group-gap {{
            height: 0.35rem;
        }}
        .tb-completion-card {{
            background: {SUCCESS_BG};
            border: 1.5px solid {PRIMARY};
            border-radius: 14px;
            padding: 1.3rem 1.35rem;
            margin-top: 0.65rem;
            margin-bottom: 0.9rem;
        }}
        .tb-sub-box {{
            background: {SURFACE};
            border: 1px solid {BORDER};
            border-radius: 10px;
            padding: 0.75rem 0.95rem;
            margin-top: 0.7rem;
            font-size: 0.93rem;
            color: {HEADING};
        }}
        .tb-progress-bar {{
            display: flex;
            gap: 0.4rem;
            margin: 0.4rem 0 0.75rem 0;
        }}
        .tb-progress-seg {{
            flex: 1;
            height: 6px;
            border-radius: 999px;
            background: {BORDER};
        }}
        .tb-progress-seg.active {{
            background: {PRIMARY};
        }}
        .tb-muted {{
            color: {SECONDARY};
            font-size: 0.88rem;
        }}
        button[kind="primary"], [data-testid="stBaseButton-primary"] {{
            background-color: {PRIMARY} !important;
            color: #FFFFFF !important;
            border: 1px solid {PRIMARY} !important;
            border-radius: 10px !important;
            font-weight: 600 !important;
            min-height: 2.7rem;
        }}
        button[kind="primary"]:hover, [data-testid="stBaseButton-primary"]:hover {{
            background-color: {HEADING} !important;
            border-color: {HEADING} !important;
        }}
        button[kind="secondary"], [data-testid="stBaseButton-secondary"] {{
            background-color: {SURFACE} !important;
            color: {HEADING} !important;
            border: 1px solid {BORDER} !important;
            border-radius: 10px !important;
            font-weight: 500 !important;
            min-height: 2.5rem;
        }}
        button[kind="secondary"]:hover, [data-testid="stBaseButton-secondary"]:hover {{
            border-color: {PRIMARY} !important;
            color: {PRIMARY} !important;
        }}
        [data-testid="stFileUploader"] section {{
            background-color: {SURFACE};
            border: 1.5px dashed #C7CBC2;
            border-radius: 14px;
            padding: 1.1rem;
        }}
        [data-testid="stChatMessage"] {{
            background-color: {SURFACE};
            border: 1px solid {BORDER};
            border-radius: 12px;
            padding: 0.9rem 1.05rem;
            margin-bottom: 0.85rem;
        }}
        @media (max-width: 768px) {{
            .block-container {{
                padding-top: 0.75rem;
                padding-left: 0.85rem;
                padding-right: 0.85rem;
            }}
            .tb-hero-h1 {{
                font-size: 1.85rem;
            }}
            .tb-feature-card, .tb-scope-card {{
                min-height: auto;
            }}
        }}
        </style>
        """
    )


def _init_session_state() -> None:
    defaults = {
        "current_screen": "landing",
        "image_bytes": None,
        "image_mime": "image/png",
        "image_caption": None,
        "active_demo_key": None,
        "extraction": None,
        "editable_problem_expr": "",
        "editable_steps": [],
        "parsed_steps": [],
        "verification_report": None,
        "diagnosis": None,
        "tutor_state": None,
        "last_turn_output": None,
        "use_llm": True,
        "extraction_cache": {},
        "parse_preview_cache": {},
        "perf_metrics": PerformanceMetrics(),
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def _cached_parse_step(expr_text: str, step_number: int) -> ParsedStep:
    cache: dict[tuple[str, int], ParsedStep] = st.session_state.parse_preview_cache
    key = (expr_text, step_number)
    if key in cache:
        return cache[key]
    parsed = parse_math_step(expr_text, step_number=step_number)
    if len(cache) >= 64:
        cache.pop(next(iter(cache)), None)
    cache[key] = parsed
    return parsed


def _reset_for_new_problem(target_screen: str = "upload") -> None:
    st.session_state.image_bytes = None
    st.session_state.image_mime = "image/png"
    st.session_state.image_caption = None
    st.session_state.active_demo_key = None
    st.session_state.extraction = None
    st.session_state.editable_problem_expr = ""
    st.session_state.editable_steps = []
    st.session_state.parsed_steps = []
    st.session_state.verification_report = None
    st.session_state.diagnosis = None
    st.session_state.tutor_state = None
    st.session_state.last_turn_output = None
    st.session_state.perf_metrics = PerformanceMetrics()
    st.session_state.current_screen = target_screen


def _load_extraction_into_gate(extraction: ExtractionResult) -> None:
    st.session_state.extraction = extraction
    st.session_state.editable_problem_expr = extraction.problem_expr_text or ""
    st.session_state.editable_steps = [
        {
            "step_number": s.step_number,
            "extracted_expr_text": s.extracted_expr_text,
            "display_latex": s.display_latex,
            "confidence": s.confidence,
            "ambiguous_portions": list(s.ambiguous_portions),
        }
        for s in extraction.steps
    ]
    st.session_state.parsed_steps = []
    st.session_state.verification_report = None
    st.session_state.diagnosis = None
    st.session_state.tutor_state = None
    st.session_state.last_turn_output = None
    metrics: PerformanceMetrics = st.session_state.perf_metrics
    metrics.image_preprocessing_ms = extraction.preprocessing_ms
    metrics.gemini_extraction_ms = extraction.extraction_ms
    metrics.extraction_cache_hit = extraction.cache_hit
    metrics.extraction_success = extraction.api_error is None
    metrics.extraction_attempts = extraction.attempts
    metrics.extraction_attempt_durations_ms = list(extraction.attempt_durations_ms)
    metrics.extraction_http_status = extraction.http_status
    metrics.extraction_failure_category = extraction.failure_category
    if st.session_state.image_bytes is not None:
        metrics.original_image_bytes = len(st.session_state.image_bytes)


def _load_demo_case(demo: DemoCase) -> None:
    img_bytes = Path(demo.image_path).read_bytes()
    st.session_state.image_bytes = img_bytes
    st.session_state.image_mime = "image/png"
    st.session_state.image_caption = demo.title
    st.session_state.active_demo_key = demo.key
    st.session_state.perf_metrics = PerformanceMetrics(original_image_bytes=len(img_bytes))
    extracted = demo.extraction_fixture.model_copy(deep=True)
    _load_extraction_into_gate(extracted)
    st.session_state.current_screen = "workspace"


def _run_verification_and_init_tutor() -> None:
    t_total_start = time.perf_counter()
    problem_text = st.session_state.editable_problem_expr.strip() or None

    t_parse = time.perf_counter()
    parsed_steps: list[ParsedStep] = []
    for idx, item in enumerate(st.session_state.editable_steps, start=1):
        parsed_steps.append(_cached_parse_step(item["extracted_expr_text"], step_number=idx))
    parse_ms = round((time.perf_counter() - t_parse) * 1000.0, 2)

    t_verify = time.perf_counter()
    report: VerificationReport = verify_solution(problem_text, parsed_steps)
    verify_ms = round((time.perf_counter() - t_verify) * 1000.0, 2)

    st.session_state.parsed_steps = parsed_steps
    st.session_state.verification_report = report
    st.session_state.diagnosis = None
    st.session_state.tutor_state = None
    st.session_state.last_turn_output = None

    metrics: PerformanceMetrics = st.session_state.perf_metrics
    metrics.math_parsing_ms = parse_ms
    metrics.sympy_verification_ms = verify_ms
    metrics.misconception_classification_ms = 0.0
    metrics.gemini_tutoring_ms = 0.0
    metrics.turn_history_ms = []

    if report.first_error_step is not None and (
        report.first_unable_step is None or report.first_error_step <= report.first_unable_step
    ):
        err_trans = next(
            (t for t in report.transitions if t.to_step == report.first_error_step), None
        )
        if err_trans is not None:
            use_llm = bool(st.session_state.use_llm and get_gemini_api_key())
            t_cls = time.perf_counter()
            diag: MisconceptionDiagnosis = classify_error(
                previous_expr=err_trans.from_expr,
                erroneous_expr=err_trans.to_expr,
                sympy_evidence=err_trans.sympy_evidence,
                error_step_number=err_trans.to_step,
                use_llm_fallback=use_llm,
            )
            metrics.misconception_classification_ms = round(
                (time.perf_counter() - t_cls) * 1000.0, 2
            )
            tutor_state, turn_out = init_tutor_session(
                diag,
                use_llm=use_llm,
                original_equation_expr=problem_text or err_trans.from_expr,
            )
            st.session_state.diagnosis = diag
            st.session_state.tutor_state = tutor_state
            st.session_state.last_turn_output = turn_out
            metrics.gemini_tutoring_ms = turn_out.llm_latency_ms
            metrics.turn_history_ms.append(
                {
                    "turn": 1,
                    "kind": "initial_hint",
                    "strategy": turn_out.pedagogical_strategy,
                    "used_fallback": turn_out.used_fallback,
                    "llm_latency_ms": turn_out.llm_latency_ms,
                    "total_turn_ms": turn_out.total_turn_ms,
                }
            )
    metrics.total_interaction_ms = round((time.perf_counter() - t_total_start) * 1000.0, 2)


def _handle_student_reply(message: str) -> None:
    if not message.strip():
        return
    if st.session_state.tutor_state is None or st.session_state.diagnosis is None:
        return
    t_total = time.perf_counter()
    use_llm = bool(st.session_state.use_llm and get_gemini_api_key())
    new_state, turn_out = process_student_reply(
        state=st.session_state.tutor_state,
        diagnosis=st.session_state.diagnosis,
        student_message=message.strip(),
        use_llm=use_llm,
    )
    total_ms = round((time.perf_counter() - t_total) * 1000.0, 2)
    st.session_state.tutor_state = new_state
    st.session_state.last_turn_output = turn_out

    metrics: PerformanceMetrics = st.session_state.perf_metrics
    metrics.gemini_tutoring_ms = turn_out.llm_latency_ms
    metrics.total_interaction_ms = total_ms
    metrics.turn_history_ms.append(
        {
            "turn": len(metrics.turn_history_ms) + 1,
            "kind": "student_reply",
            "strategy": turn_out.pedagogical_strategy,
            "used_fallback": turn_out.used_fallback,
            "llm_latency_ms": turn_out.llm_latency_ms,
            "total_turn_ms": total_ms,
        }
    )


def _render_top_nav() -> None:
    has_workspace = (
        st.session_state.extraction is not None or bool(st.session_state.editable_steps)
    )
    if has_workspace:
        nav_cols = st.columns([4.0, 0.8, 0.9, 1.1, 1.1, 1.1], vertical_alignment="center")
    else:
        nav_cols = st.columns([4.8, 0.85, 0.95, 1.15, 1.15], vertical_alignment="center")

    with nav_cols[0]:
        _render_html(
            f"""
            <div class="tb-nav-brand">
              {_STEP_LOGO_SVG}
              <div>
                <div class="tb-nav-title">ThinkBack AI</div>
                <div class="tb-nav-sub">Class 10 Math Tutor</div>
              </div>
            </div>
            """
        )
    with nav_cols[1]:
        if st.button("Home", key="nav_home", type="tertiary", width="stretch"):
            st.session_state.current_screen = "landing"
            st.rerun()
    with nav_cols[2]:
        if st.button("Upload", key="nav_upload", type="tertiary", width="stretch"):
            st.session_state.current_screen = "upload"
            st.rerun()
    with nav_cols[3]:
        if st.button("Student A", key="nav_demo_a", type="tertiary", width="stretch"):
            _load_demo_case(DEMO_CASES["student_a"])
            _run_verification_and_init_tutor()
            st.rerun()
    with nav_cols[4]:
        if st.button("Student B", key="nav_demo_b", type="tertiary", width="stretch"):
            _load_demo_case(DEMO_CASES["student_b"])
            _run_verification_and_init_tutor()
            st.rerun()
    if has_workspace:
        with nav_cols[5]:
            if st.button("Workspace", key="nav_workspace", type="tertiary", width="stretch"):
                st.session_state.current_screen = "workspace"
                st.rerun()

    _render_html(
        f"<hr style='border:none;border-top:1px solid {BORDER};margin:0.25rem 0 0.85rem 0;'>"
    )


def _render_landing_screen() -> None:
    _render_html(
        f"""
        <div class="tb-hero">
          <div class="tb-pill">Class 10 Math Tutor &bull; Step-by-Step Mistake Diagnosis</div>
          <h1 class="tb-hero-h1">Understand your mistakes. Learn how to fix them.</h1>
          <p class="tb-hero-desc">
            Upload a photo of your handwritten Class 10 maths solution. ThinkBack AI reads your steps,
            pinpoints the earliest mathematical slip using symbolic verification, and guides you toward
            the solution with adaptive hints.
          </p>
          <div class="tb-hero-svg">{_HERO_ILLUSTRATION_SVG}</div>
        </div>
        """
    )

    # Centered CTA row
    _, cta_col, _ = st.columns([1.4, 1.8, 1.4])
    with cta_col:
        if st.button(
            "Upload Handwritten Solution",
            key="hero_upload_cta",
            type="primary",
            width="stretch",
        ):
            st.session_state.current_screen = "upload"
            st.rerun()

        d1, d2 = st.columns(2)
        with d1:
            if st.button("Try Student A Demo", key="hero_demo_a", width="stretch"):
                _load_demo_case(DEMO_CASES["student_a"])
                _run_verification_and_init_tutor()
                st.rerun()
        with d2:
            if st.button("Try Student B Demo", key="hero_demo_b", width="stretch"):
                _load_demo_case(DEMO_CASES["student_b"])
                _run_verification_and_init_tutor()
                st.rerun()

    _render_html("<div style='height:0.55rem;'></div>")

    # Three feature descriptions
    f1, f2, f3 = st.columns(3, gap="medium")
    with f1:
        _render_html(
            """
            <div class="tb-card tb-feature-card">
              <div class="tb-feature-title">1. Deterministic Step Verification</div>
              <div class="tb-feature-body">
                Checks each consecutive transformation locally with SymPy so valid alternative
                methods are recognized accurately without guessing.
              </div>
            </div>
            """
        )
    with f2:
        _render_html(
            """
            <div class="tb-card tb-feature-card">
              <div class="tb-feature-title">2. Underlying Misconception Diagnosis</div>
              <div class="tb-feature-body">
                Identifies the earliest incorrect step and explains why it went off track—from
                sign inversions and bracket expansion to fraction slips.
              </div>
            </div>
            """
        )
    with f3:
        _render_html(
            """
            <div class="tb-card tb-feature-card">
              <div class="tb-feature-title">3. Adaptive Guided Tutoring</div>
              <div class="tb-feature-body">
                Starts with a light guiding question and escalates to concept reminders or
                simpler worked examples only when you need extra support.
              </div>
            </div>
            """
        )

    # Demo comparison & honest scope
    s1, s2 = st.columns([1.2, 1.0], gap="medium")
    with s1:
        _render_html(
            """
            <div class="tb-card tb-scope-card">
              <div class="tb-feature-title">Current Supported Scope</div>
              <div class="tb-feature-body">
                This initial prototype verifies foundational Class 10 algebra topics:
                <ul style="margin:0.4rem 0 0.4rem 1.1rem;padding:0;">
                  <li>Linear equations in one variable</li>
                  <li>Distributive property and bracket expansion</li>
                  <li>Polynomial simplification and basic identities</li>
                  <li>Arithmetic, sign, and basic fraction errors</li>
                </ul>
                <span class="tb-muted">Unsupported topics (such as geometry, trigonometry, or quadratics) are never falsely marked wrong—they are flagged neutrally as outside current scope.</span>
              </div>
            </div>
            """
        )
    with s2:
        _render_html(
            """
            <div class="tb-card tb-scope-card">
              <div class="tb-feature-title">Compare Adaptive Demos</div>
              <div class="tb-feature-body">
                Both demos start from the exact same handwritten mistake:
                <div style="margin-top:0.5rem;">
                  <strong>Student A:</strong> Spots the bracket mistake immediately after one gentle question.
                </div>
                <div style="margin-top:0.4rem;">
                  <strong>Student B:</strong> Stays unsure and receives step-by-step concept reminders and a simpler parallel example before solving.
                </div>
              </div>
            </div>
            """
        )


def _render_upload_screen() -> None:
    _, center, _ = st.columns([0.8, 2.4, 0.8])
    with center:
        _render_html(
            """
            <div style="margin-bottom:0.8rem;">
              <h2 style="margin-bottom:0.25rem;">Upload your handwritten maths solution</h2>
              <p class="tb-muted" style="margin:0;">
                Drag and drop a clear photo of the question and your written steps. You can review and
                edit any extracted expressions before verification runs.
              </p>
            </div>
            """
        )

        with st.container(border=True):
            _render_html(
                """
                <div style="font-size:0.9rem;color:#69776F;margin-bottom:0.6rem;">
                  <strong>Tips for clear recognition:</strong> Good lighting &bull; Keep the whole equation visible &bull;
                  Supported formats: <strong>PNG, JPG, JPEG, WEBP</strong> (max 12 MB).
                </div>
                """
            )

            uploaded = st.file_uploader(
                "Drop your handwritten solution photo here or browse",
                type=["png", "jpg", "jpeg", "webp"],
                key="photo_uploader",
            )
            if uploaded is not None:
                raw_bytes = uploaded.read()
                if raw_bytes != st.session_state.image_bytes:
                    st.session_state.image_bytes = raw_bytes
                    st.session_state.image_mime = uploaded.type or "image/png"
                    st.session_state.image_caption = uploaded.name
                    st.session_state.active_demo_key = None
                    st.session_state.extraction = None
                    st.session_state.verification_report = None
                    st.session_state.diagnosis = None
                    st.session_state.tutor_state = None
                    st.session_state.perf_metrics = PerformanceMetrics(
                        original_image_bytes=len(raw_bytes)
                    )

            if st.session_state.image_bytes is not None:
                st.image(
                    st.session_state.image_bytes,
                    caption=st.session_state.image_caption or "Uploaded Solution",
                    width="stretch",
                )

                act1, act2 = st.columns([2.2, 1.0])
                with act1:
                    if st.button(
                        "Extract & Review Steps",
                        key="upload_extract_btn",
                        type="primary",
                        width="stretch",
                    ):
                        active_model = get_gemini_model()
                        with st.spinner(
                            f"Optimizing image & reading handwriting via {active_model}..."
                        ):
                            res = extract_from_image(
                                st.session_state.image_bytes,
                                mime_type=st.session_state.image_mime,
                                session_cache=st.session_state.extraction_cache,
                            )
                        if res.api_error:
                            st.error(res.api_error)
                            st.info(
                                "You can click **Extract & Review Steps** above to retry manually, "
                                "or load one of the built-in demos below."
                            )
                            st.caption(
                                f"Attempts: {res.attempts} • Status: {res.http_status or 'N/A'} • "
                                f"Category: {res.failure_category or 'error'} • "
                                f"Elapsed: {res.extraction_ms or 0:.0f} ms"
                            )
                            st.session_state.extraction = res
                            pm = st.session_state.perf_metrics
                            pm.image_preprocessing_ms = res.preprocessing_ms
                            pm.gemini_extraction_ms = res.extraction_ms
                            pm.extraction_cache_hit = False
                            pm.extraction_success = False
                            pm.extraction_attempts = res.attempts
                            pm.extraction_attempt_durations_ms = list(res.attempt_durations_ms)
                            pm.extraction_http_status = res.http_status
                            pm.extraction_failure_category = res.failure_category
                        else:
                            _load_extraction_into_gate(res)
                            st.session_state.current_screen = "workspace"
                            st.rerun()
                with act2:
                    if st.button("Remove Image", key="upload_remove_btn", width="stretch"):
                        _reset_for_new_problem(target_screen="upload")
                        st.rerun()

        _render_html("<div style='height:0.4rem;'></div>")
        b1, b2 = st.columns(2)
        with b1:
            if st.button("Or Load Sample Worksheet (Student A)", key="upload_sample_a", width="stretch"):
                _load_demo_case(DEMO_CASES["student_a"])
                _run_verification_and_init_tutor()
                st.rerun()
        with b2:
            if st.button("← Back to Home", key="upload_back_home", width="stretch"):
                st.session_state.current_screen = "landing"
                st.rerun()

        if st.session_state.extraction is not None:
            _render_html("<div style='height:0.6rem;'></div>")
            _render_under_the_hood()


def _render_under_the_hood() -> None:
    with st.expander("Under the Hood — Technical & Performance Diagnostics"):
        tab1, tab2, tab3, tab4, tab5 = st.tabs(
            [
                "ExtractionResult",
                "VerificationReport",
                "MisconceptionDiagnosis",
                "TutorSessionState",
                "⚡ Performance & Latency",
            ]
        )
        with tab1:
            if st.session_state.extraction is not None:
                st.json(st.session_state.extraction.model_dump())
            else:
                st.caption("No extraction loaded yet.")
        with tab2:
            if st.session_state.verification_report is not None:
                st.json(st.session_state.verification_report.model_dump())
            else:
                st.caption("No verification report yet.")
        with tab3:
            if st.session_state.diagnosis is not None:
                st.json(st.session_state.diagnosis.model_dump())
            else:
                st.caption("No error diagnosed yet.")
        with tab4:
            if st.session_state.tutor_state is not None:
                st.json(st.session_state.tutor_state.model_dump())
            else:
                st.caption("No active tutor session yet.")
        with tab5:
            m: PerformanceMetrics = st.session_state.perf_metrics
            c1, c2, c3, c4 = st.columns(4)
            c1.metric(
                "Image Preprocessing",
                f"{m.image_preprocessing_ms:.2f} ms" if m.image_preprocessing_ms is not None else "—",
            )
            cache_label = (
                "Cache Hit"
                if m.extraction_cache_hit is True
                else ("Live API" if m.extraction_cache_hit is False else "—")
            )
            c2.metric(
                f"Gemini Extraction ({cache_label})",
                f"{m.gemini_extraction_ms:.2f} ms" if m.gemini_extraction_ms is not None else "—",
            )
            c3.metric(
                "Math Parsing",
                f"{m.math_parsing_ms:.2f} ms" if m.math_parsing_ms is not None else "—",
            )
            c4.metric(
                "SymPy Verification",
                f"{m.sympy_verification_ms:.2f} ms" if m.sympy_verification_ms is not None else "—",
            )

            d1, d2, d3 = st.columns(3)
            d1.metric(
                "Misconception Classification",
                f"{m.misconception_classification_ms:.2f} ms"
                if m.misconception_classification_ms is not None
                else "—",
            )
            d2.metric(
                "Gemini Tutoring (Latest)",
                f"{m.gemini_tutoring_ms:.2f} ms" if m.gemini_tutoring_ms is not None else "—",
            )
            d3.metric(
                "Total Interaction (Latest)",
                f"{m.total_interaction_ms:.2f} ms" if m.total_interaction_ms is not None else "—",
            )

            if m.extraction_success is not None:
                e1, e2, e3, e4 = st.columns(4)
                e1.metric("Extraction Outcome", "Success" if m.extraction_success else "Failed")
                e2.metric(
                    "Extraction Attempts",
                    str(m.extraction_attempts) if m.extraction_attempts is not None else "—",
                )
                e3.metric(
                    "HTTP Status",
                    str(m.extraction_http_status) if m.extraction_http_status is not None else "—",
                )
                e4.metric(
                    "Failure Category",
                    m.extraction_failure_category or "none",
                )
                if m.extraction_attempt_durations_ms:
                    st.caption(
                        "Per-attempt extraction durations (ms): "
                        + ", ".join(f"{d:.2f}" for d in m.extraction_attempt_durations_ms)
                    )

            if m.turn_history_ms or m.extraction_success is not None:
                st.caption("Sanitized performance telemetry (no secrets or student content recorded):")
                st.json(m.model_dump())


def _get_workspace_subtitle(active_demo_key: Optional[str]) -> str:
    if active_demo_key == "student_a":
        return "Student A · Quick Learner"
    if active_demo_key == "student_b":
        return "Student B · Needs More Guidance"
    return "Uploaded Solution · Step-by-Step Review"


def _get_step_status_meta(
    step_num: int,
    trans: Optional[object],
    report: Optional[VerificationReport],
    has_ambiguity: bool,
) -> tuple[str, str, str]:
    """Return (card_css_class, badge_css_class, badge_label) for a mathematical step."""
    if trans is None:
        if has_ambiguity:
            return "tb-step-card tb-step-uncertain", "tb-badge tb-badge-amber", "Check handwriting"
        return "tb-step-card", "tb-badge", "Extracted"

    outcome = getattr(trans, "outcome", None)
    if outcome == "VALID":
        first_err = report.first_error_step if report is not None else None
        if first_err is not None and step_num > first_err:
            return "tb-step-card tb-step-follow", "tb-badge tb-badge-follow", "Follows previous step"
        return "tb-step-card tb-step-valid", "tb-badge tb-badge-valid", "Correct step"
    if outcome == "INVALID":
        if report is not None and step_num == report.first_error_step:
            return "tb-step-card tb-step-error", "tb-badge tb-badge-error", "First mistake"
        return "tb-step-card tb-step-error", "tb-badge tb-badge-error", "Needs correction"
    return "tb-step-card tb-step-uncertain", "tb-badge tb-badge-amber", "Unable to verify"


def _render_workspace_screen() -> None:
    extraction: Optional[ExtractionResult] = st.session_state.extraction
    if extraction is None and st.session_state.image_bytes is None:
        _render_upload_screen()
        return

    # Workspace heading & subtitle
    subtitle_txt = _get_workspace_subtitle(st.session_state.active_demo_key)
    _render_html(
        f"""
        <h2 style="margin:0;">Your Learning Workspace</h2>
        <div class="tb-ws-sub">{html.escape(subtitle_txt)}</div>
        """
    )

    # Compact, consistently aligned workspace toolbar
    api_key_present = get_gemini_api_key() is not None
    has_demo_autorun = bool(
        st.session_state.active_demo_key and st.session_state.tutor_state is not None
    )
    if has_demo_autorun:
        tb1, tb2, tb3, _ = st.columns([1.35, 1.15, 1.15, 2.35], vertical_alignment="center")
    else:
        tb1, tb3, _ = st.columns([1.35, 1.15, 3.5], vertical_alignment="center")
        tb2 = None

    with tb1:
        st.session_state.use_llm = st.toggle(
            "AI Tutoring Text",
            value=bool(st.session_state.use_llm and api_key_present),
            disabled=not api_key_present,
            help="Symbolic math checking always runs locally in SymPy.",
        )
    if tb2 is not None:
        with tb2:
            demo = DEMO_CASES[st.session_state.active_demo_key]
            if st.button("Auto-Run Demo", key="ws_autorun", width="stretch"):
                with st.spinner("Running adaptive demo sequence..."):
                    _run_verification_and_init_tutor()
                    for reply in demo.student_replies:
                        _handle_student_reply(reply)
                st.rerun()
    with tb3:
        if st.button("New Problem", key="ws_new_problem", width="stretch"):
            _reset_for_new_problem(target_screen="upload")
            st.rerun()

    _render_html(
        f"<hr style='border:none;border-top:1px solid {BORDER};margin:0.45rem 0 0.85rem 0;'>"
    )

    col_left, col_right = st.columns([1.05, 1.15], gap="large")

    # ---------------- LEFT COLUMN: Question, Photo, Steps & Transitions ----------------
    with col_left:
        if extraction is not None and not extraction.in_scope:
            st.warning(
                f"**Outside Current Supported Scope:** "
                f"{extraction.out_of_scope_reason or 'This topic is not yet supported in this prototype.'}"
            )
            if st.session_state.image_bytes is not None:
                st.image(st.session_state.image_bytes, width="stretch")
            if st.button("Try Another Photo", key="oos_retry", type="primary", width="stretch"):
                _reset_for_new_problem(target_screen="upload")
                st.rerun()
            _render_under_the_hood()
            return

        # Original question card
        q_text = (
            extraction.problem_transcription
            if extraction and extraction.problem_transcription
            else st.session_state.editable_problem_expr
        )
        _render_html(
            f"""
            <div class="tb-card">
              <div style="font-size:0.78rem;font-weight:600;color:{SECONDARY};text-transform:uppercase;letter-spacing:0.04em;">
                Original Question
              </div>
              <div style="font-size:1.03rem;font-weight:600;color:{HEADING};margin-top:0.25rem;">
                {html.escape(q_text or "Check your question expression below")}
              </div>
            </div>
            """
        )

        # Uploaded photograph preview
        if st.session_state.image_bytes is not None:
            with st.expander("Uploaded Photograph Preview", expanded=True):
                st.image(
                    st.session_state.image_bytes,
                    caption=st.session_state.image_caption or "Handwritten attempt",
                    width="stretch",
                )
                if extraction and extraction.cache_hit:
                    st.caption(
                        f"Loaded from session cache in {extraction.extraction_ms or 0:.2f} ms."
                    )

        # Extracted steps & Verification Gate
        st.markdown("#### Your Mathematical Steps")
        st.caption(
            "Review or edit any extracted line below so it matches your handwriting, then verify."
        )

        st.session_state.editable_problem_expr = st.text_input(
            "Question equation / expression (optional)",
            value=st.session_state.editable_problem_expr,
            key="ws_problem_input",
        )
        if st.session_state.editable_problem_expr.strip():
            q_parsed = _cached_parse_step(st.session_state.editable_problem_expr, step_number=0)
            if q_parsed.parse_status == "parsed" and q_parsed.canonical_latex:
                st.latex(q_parsed.canonical_latex)
            elif q_parsed.parse_error:
                st.caption(f"Note: {q_parsed.parse_error}")

        report: Optional[VerificationReport] = st.session_state.verification_report
        transitions_by_step = (
            {t.to_step: t for t in report.transitions} if report is not None else {}
        )

        saw_follow_step = False
        for idx, step_item in enumerate(st.session_state.editable_steps):
            step_num = idx + 1
            trans = transitions_by_step.get(step_num)
            conf = step_item["confidence"]
            has_ambiguity = bool(step_item["ambiguous_portions"]) or conf in ("medium", "low")

            card_cls, badge_cls, badge_text = _get_step_status_meta(
                step_num, trans, report, has_ambiguity
            )
            if badge_text == "Follows previous step":
                saw_follow_step = True

            with st.container(border=True):
                _render_html(
                    f"""
                    <div class="{card_cls}">
                      <div style="display:flex;justify-content:space-between;align-items:center;">
                        <span style="font-weight:600;color:{HEADING};">Step {step_num}</span>
                        <span class="{badge_cls}">{badge_text}</span>
                      </div>
                    </div>
                    """
                )

                if step_item["ambiguous_portions"] and trans is None:
                    st.caption("Please check: " + "; ".join(step_item["ambiguous_portions"]))

                new_text = st.text_input(
                    f"Step {step_num} transcription",
                    value=step_item["extracted_expr_text"],
                    key=f"step_edit_{idx}",
                    label_visibility="collapsed",
                )
                st.session_state.editable_steps[idx]["extracted_expr_text"] = new_text
                preview = _cached_parse_step(new_text, step_number=step_num)
                if preview.parse_status == "parsed" and preview.canonical_latex:
                    st.latex(preview.canonical_latex)
                elif preview.parse_error:
                    st.caption(f"Check syntax: {preview.parse_error}")

                if trans is not None and trans.outcome == "UNABLE_TO_VERIFY":
                    st.caption(
                        f"{trans.limitation_note or trans.sympy_evidence} (Not marked wrong.)"
                    )

        if saw_follow_step:
            st.caption(
                "Note: Steps marked **Follows previous step** are valid relative to the line above "
                "them, even though the earlier mistake still affects the final answer."
            )

        b1, b2, b3 = st.columns([1, 1, 2])
        with b1:
            if st.button("+ Add Step", key="ws_add_step", width="stretch"):
                n = len(st.session_state.editable_steps) + 1
                st.session_state.editable_steps.append(
                    {
                        "step_number": n,
                        "extracted_expr_text": "",
                        "display_latex": "",
                        "confidence": "medium",
                        "ambiguous_portions": ["Manually added step"],
                    }
                )
                st.rerun()
        with b2:
            if (
                st.button("- Remove", key="ws_remove_step", width="stretch")
                and len(st.session_state.editable_steps) > 1
            ):
                st.session_state.editable_steps.pop()
                st.rerun()
        with b3:
            verify_label = "Re-Verify Steps" if report is not None else "Confirm & Verify Steps"
            if st.button(verify_label, key="ws_verify_btn", type="primary", width="stretch"):
                with st.spinner("Checking mathematical steps..."):
                    _run_verification_and_init_tutor()
                st.rerun()

    # ---------------- RIGHT COLUMN: Tutor Conversation, Progress & Completion ----------------
    with col_right:
        st.markdown("#### Guided Tutor")

        if report is None:
            _render_html(
                """
                <div class="tb-card">
                  <div class="tb-feature-title">Ready to check your work</div>
                  <div class="tb-feature-body">
                    Confirm your extracted steps on the left and click
                    <strong>Confirm &amp; Verify Steps</strong> to start guided feedback.
                  </div>
                </div>
                """
            )
        elif report.overall_status == "VALID":
            _render_html(
                """
                <div class="tb-completion-card">
                  <div style="font-size:1.15rem;font-weight:700;color:#193C35;">
                    Every step is valid!
                  </div>
                  <div style="margin-top:0.4rem;color:#193C35;font-size:0.95rem;">
                    All consecutive transformations in your solution are mathematically equivalent.
                  </div>
                </div>
                """
            )
            if st.button(
                "Start Another Problem",
                key="valid_next_problem",
                type="primary",
                width="stretch",
            ):
                _reset_for_new_problem(target_screen="upload")
                st.rerun()
        elif report.overall_status == "UNABLE_TO_VERIFY":
            _render_html(
                f"""
                <div class="tb-step-card tb-step-uncertain">
                  <div style="font-weight:600;color:{AMBER_TEXT};">Verification paused for clarification</div>
                  <div style="margin-top:0.3rem;font-size:0.92rem;color:{HEADING};">
                    Step {report.first_unable_step or ''} could not be verified automatically within the
                    current supported scope. Please check the expression on the left—this is not marked as a mistake.
                  </div>
                </div>
                """
            )
        else:
            diag: Optional[MisconceptionDiagnosis] = st.session_state.diagnosis
            tutor_state: Optional[TutorSessionState] = st.session_state.tutor_state

            if diag is None or tutor_state is None:
                st.error(
                    "Unable to start the tutoring session for this error. Please re-verify your steps or try another problem."
                )
            else:
                # Progress & Hint Level summary card
                filled = tutor_state.hint_level
                segs = "".join(
                    f'<div class="tb-progress-seg {"active" if i <= filled else ""}"></div>'
                    for i in range(1, 5)
                )
                latest_strategy = (
                    tutor_state.history[-1].strategy if tutor_state.history else "socratic_nudge"
                )
                strategy_label = _STRATEGY_FRIENDLY.get(latest_strategy or "", "Guiding Question")
                profile_label = _PROFILE_FRIENDLY.get(tutor_state.learner_profile, "Evaluating")

                _render_html(
                    f"""
                    <div class="tb-card" style="padding:1rem 1.2rem;">
                      <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:0.5rem;">
                        <div>
                          <div style="font-size:0.8rem;font-weight:600;color:{SECONDARY};">
                            Step {diag.error_step_number} &bull; Current Focus Area
                          </div>
                          <div style="font-size:1.05rem;font-weight:600;color:{HEADING};">
                            {html.escape(diag.misconception_label)}
                          </div>
                        </div>
                        <span class="tb-badge">{html.escape(profile_label)}</span>
                      </div>
                      <div class="tb-progress-bar">{segs}</div>
                      <div style="display:flex;justify-content:space-between;font-size:0.84rem;color:{SECONDARY};">
                        <span>{html.escape(strategy_label)}</span>
                        <span>Hint Level {tutor_state.hint_level} of 4</span>
                      </div>
                    </div>
                    """
                )

                last_out = st.session_state.last_turn_output
                if last_out and last_out.api_error:
                    if last_out.tutor_message:
                        _render_html(
                            f"""
                            <div class="tb-fallback-note">
                              Using built-in guided hints while live AI is temporarily unavailable ({html.escape(last_out.api_error)}).
                            </div>
                            """
                        )
                    else:
                        st.error(last_out.api_error)

                # Conversation bubbles
                for turn in tutor_state.history:
                    avatar = "🧑‍🎓" if turn.role == "student" else "📐"
                    with st.chat_message(turn.role, avatar=avatar):
                        st.markdown(turn.message)

                # SCREEN 4 — COMPLETION
                if tutor_state.is_completed:
                    _render_html(
                        f"""
                        <div class="tb-completion-card">
                          <div style="font-size:0.8rem;font-weight:700;color:{PRIMARY};text-transform:uppercase;letter-spacing:0.04em;">
                            Session Completed
                          </div>
                          <div style="font-size:1.25rem;font-weight:700;color:{HEADING};margin-top:0.2rem;">
                            Well done! You solved the problem.
                          </div>
                          <div style="margin-top:0.65rem;font-size:1rem;color:{HEADING};">
                            Final answer: <strong><code>{html.escape(tutor_state.final_answer or '')}</code></strong>
                          </div>
                          <div class="tb-sub-box">
                            <strong>Substitution Verification:</strong><br/>
                            {html.escape(tutor_state.substitution_check or '')}
                          </div>
                        </div>
                        """
                    )
                    c_done1, c_done2 = st.columns(2)
                    with c_done1:
                        if st.button(
                            "Start Another Problem",
                            key="completed_new_problem",
                            type="primary",
                            width="stretch",
                        ):
                            _reset_for_new_problem(target_screen="upload")
                            st.rerun()
                    with c_done2:
                        if st.button(
                            "Back to Home",
                            key="completed_home",
                            width="stretch",
                        ):
                            st.session_state.current_screen = "landing"
                            st.rerun()
                else:
                    # Demo quick-reply button if active
                    if st.session_state.active_demo_key and not tutor_state.is_step_corrected:
                        demo = DEMO_CASES[st.session_state.active_demo_key]
                        student_msgs_sent = sum(
                            1 for t in tutor_state.history if t.role == "student"
                        )
                        if student_msgs_sent < len(demo.student_replies):
                            next_reply = demo.student_replies[student_msgs_sent]
                            if st.button(
                                f"Send Demo Student Reply: \"{next_reply}\"",
                                key="ws_send_demo_reply",
                                width="stretch",
                            ):
                                with st.spinner("Evaluating your step..."):
                                    _handle_student_reply(next_reply)
                                st.rerun()

                    user_reply = st.chat_input(
                        "Write your corrected step (e.g., 2x - 6 + 4 = 12) or ask a question..."
                    )
                    if user_reply:
                        with st.spinner("Evaluating your response..."):
                            _handle_student_reply(user_reply)
                        st.rerun()

    _render_html("<div style='height:0.65rem;'></div>")
    _render_under_the_hood()


def main() -> None:
    _init_session_state()
    _inject_custom_css()
    _render_top_nav()

    screen = st.session_state.current_screen
    if screen == "upload":
        _render_upload_screen()
    elif screen == "workspace":
        _render_workspace_screen()
    else:
        _render_landing_screen()


if __name__ == "__main__":
    main()
