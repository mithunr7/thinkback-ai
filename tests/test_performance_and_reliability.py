"""Tests for image preprocessing, session extraction cache, client reuse, retries, and error sanitization."""

from __future__ import annotations

import io
import json
from pathlib import Path
from types import SimpleNamespace

from PIL import Image

from src.classifier import classify_error
from src.config import (
    DEFAULT_GEMINI_MODEL,
    EXTRACTION_RETRY_ATTEMPTS,
    EXTRACTION_RETRY_HTTP_CODES,
    EXTRACTION_TIMEOUT_MS,
    MAX_RETRY_ATTEMPTS,
    RETRY_MAX_DELAY_S,
    TEXT_TIMEOUT_MS,
    TRANSIENT_HTTP_CODES,
    classify_failure_category,
    clear_client_cache,
    generate_content_with_sdk_retry,
    get_gemini_model,
    get_genai_client,
    is_permanent_api_error,
    sanitize_api_error,
)
from src.extractor import (
    MAX_IMAGE_DIMENSION,
    MAX_IMAGE_UPLOAD_BYTES,
    MAX_SESSION_CACHE_ENTRIES,
    extract_from_image,
    preprocess_image,
)
from src.tutor import init_tutor_session, process_student_reply


class _FakeAPIError(Exception):
    def __init__(self, code: int, message: str) -> None:
        super().__init__(message)
        self.code = code


def test_default_model_and_env_override(monkeypatch):
    monkeypatch.delenv("GEMINI_MODEL", raising=False)
    assert DEFAULT_GEMINI_MODEL == "gemini-3.5-flash-lite"
    assert get_gemini_model() == "gemini-3.5-flash-lite"

    monkeypatch.setenv("GEMINI_MODEL", "   ")
    assert get_gemini_model() == "gemini-3.5-flash-lite"

    monkeypatch.setenv("GEMINI_MODEL", "gemini-custom-override")
    assert get_gemini_model() == "gemini-custom-override"


def test_client_reuse_and_http_options_config(monkeypatch):
    clear_client_cache()
    monkeypatch.setenv("GEMINI_API_KEY", "AIzaFakeKeyForUnitTest1234567890")
    c_ext_1 = get_genai_client(purpose="extraction")
    c_ext_2 = get_genai_client(purpose="extraction")
    c_txt_1 = get_genai_client(purpose="text")
    c_txt_2 = get_genai_client(purpose="text")

    assert c_ext_1 is not None
    assert c_ext_1 is c_ext_2
    assert c_txt_1 is not None
    assert c_txt_1 is c_txt_2
    assert c_ext_1 is not c_txt_1

    # Inspect SDK HttpOptions timeout (ms) & retry options
    ext_http = c_ext_1._api_client._http_options
    txt_http = c_txt_1._api_client._http_options
    assert ext_http.timeout == EXTRACTION_TIMEOUT_MS == 60_000
    assert ext_http.retry_options.attempts == EXTRACTION_RETRY_ATTEMPTS == 1
    assert ext_http.retry_options.http_status_codes == list(EXTRACTION_RETRY_HTTP_CODES) == [500, 502, 503]
    assert 504 not in ext_http.retry_options.http_status_codes
    assert 408 not in ext_http.retry_options.http_status_codes

    assert txt_http.timeout == TEXT_TIMEOUT_MS == 15_000
    assert txt_http.retry_options.attempts == MAX_RETRY_ATTEMPTS == 2
    assert txt_http.retry_options.max_delay == RETRY_MAX_DELAY_S == 1.5
    assert txt_http.retry_options.http_status_codes == list(TRANSIENT_HTTP_CODES) == [408, 500, 502, 503, 504]
    clear_client_cache()


def test_image_preprocessing_preserves_small_png_and_resizes_large_jpeg():
    # Small crisp sample PNG should be left unchanged
    sample_bytes = Path("assets/sample_problem.png").read_bytes()
    out_bytes, out_mime, stats = preprocess_image(sample_bytes, mime_type="image/png")
    assert out_mime == "image/png"
    assert out_bytes == sample_bytes
    assert stats.was_resized is False
    assert stats.was_reencoded is False

    # Oversized 3000x2400 JPEG should be resized proportionally to max 2000px
    large_img = Image.new("RGB", (3000, 2400), (245, 245, 240))
    buf = io.BytesIO()
    large_img.save(buf, format="JPEG", quality=95)
    proc_bytes, proc_mime, large_stats = preprocess_image(buf.getvalue(), mime_type="image/jpeg")
    assert proc_mime == "image/jpeg"
    assert large_stats.was_resized is True
    assert max(large_stats.processed_dimensions) == MAX_IMAGE_DIMENSION
    assert large_stats.processed_dimensions == (2000, 1600)
    assert len(proc_bytes) > 0

    # Too large (> 12 MB) rejected cleanly
    oversized = b"\x00" * (MAX_IMAGE_UPLOAD_BYTES + 1)
    res_big = extract_from_image(oversized, mime_type="image/png")
    assert res_big.api_error is not None
    assert "12 MB" in res_big.api_error


def test_image_preprocessing_handles_exif_orientation():
    img = Image.new("RGB", (400, 200), (255, 255, 255))
    exif = img.getexif()
    exif[274] = 6  # Rotate 90 CW / 270 CCW on display
    buf = io.BytesIO()
    img.save(buf, format="JPEG", exif=exif)

    _, _, stats = preprocess_image(buf.getvalue(), mime_type="image/jpeg")
    assert stats.processed_dimensions == (200, 400)


def test_successful_extraction_and_session_cache(monkeypatch):
    from google.genai import types

    clear_client_cache()
    monkeypatch.delenv("GEMINI_MODEL", raising=False)
    sample_bytes = Path("assets/sample_problem.png").read_bytes()
    payload = {
        "in_scope": True,
        "topic": "linear_equation_one_var",
        "problem_transcription": "Solve for x: 2(x - 3) + 4 = 12",
        "problem_expr_text": "2(x - 3) + 4 = 12",
        "problem_latex": "2(x - 3) + 4 = 12",
        "steps": [
            {
                "step_number": 1,
                "display_latex": "2(x - 3) + 4 = 12",
                "extracted_expr_text": "2(x - 3) + 4 = 12",
                "confidence": "high",
                "ambiguous_portions": [],
            }
        ],
    }

    calls = {"count": 0, "kwargs": []}

    class _FakeModels:
        def generate_content(self, **kwargs):
            calls["count"] += 1
            calls["kwargs"].append(kwargs)
            return SimpleNamespace(text=json.dumps(payload))

    fake_client = SimpleNamespace(models=_FakeModels())
    monkeypatch.setattr("src.extractor.get_genai_client", lambda purpose="extraction": fake_client)

    session_cache = {}
    first = extract_from_image(sample_bytes, mime_type="image/png", session_cache=session_cache)
    assert first.api_error is None
    assert first.cache_hit is False
    assert len(first.steps) == 1
    assert calls["count"] == 1

    first_call = calls["kwargs"][0]
    assert first_call["model"] == "gemini-3.5-flash-lite"
    cfg = first_call["config"]
    assert isinstance(cfg, types.GenerateContentConfig)
    assert cfg.thinking_config is not None
    assert cfg.thinking_config.thinking_level == types.ThinkingLevel.MINIMAL
    assert cfg.response_mime_type == "application/json"
    assert cfg.temperature == 0.1

    # Second call with same image uses session cache -> 0 API calls
    second = extract_from_image(sample_bytes, mime_type="image/png", session_cache=session_cache)
    assert second.api_error is None
    assert second.cache_hit is True
    assert calls["count"] == 1

    # Model change invalidates cache key
    monkeypatch.setenv("GEMINI_MODEL", "gemini-custom-test")
    third = extract_from_image(sample_bytes, mime_type="image/png", session_cache=session_cache)
    assert third.cache_hit is False
    assert calls["count"] == 2

    # Cache bound enforcement
    for idx in range(MAX_SESSION_CACHE_ENTRIES + 3):
        small_img = Image.new("RGB", (32, 32), (idx * 10 % 255, 20, 30))
        b = io.BytesIO()
        small_img.save(b, format="PNG")
        extract_from_image(b.getvalue(), mime_type="image/png", session_cache=session_cache)
    assert len(session_cache) <= MAX_SESSION_CACHE_ENTRIES


def test_failed_extraction_is_not_cached_and_sanitizes_errors(monkeypatch):
    sample_bytes = Path("assets/sample_problem.png").read_bytes()
    calls = {"count": 0}

    class _FailingModels:
        def generate_content(self, **kwargs):
            calls["count"] += 1
            raise _FakeAPIError(503, "503 Service Unavailable for key=AIzaSecretValue1234567890")

    monkeypatch.setattr(
        "src.extractor.get_genai_client",
        lambda purpose="extraction": SimpleNamespace(models=_FailingModels()),
    )

    session_cache = {}
    res = extract_from_image(sample_bytes, mime_type="image/png", session_cache=session_cache)
    assert res.api_error is not None
    assert "AIzaSecretValue" not in res.api_error
    assert "temporarily unavailable" in res.api_error.lower()
    assert len(session_cache) == 0
    assert calls["count"] == 1


def test_retry_distinguishes_permanent_vs_temporary_rate_limit(monkeypatch):
    # Permanent 401 / invalid key: never retried
    perm_exc = _FakeAPIError(401, "API key not valid")
    assert is_permanent_api_error(perm_exc) is True

    # Exhausted quota 429: treated as permanent, never retried
    quota_exc = _FakeAPIError(429, "You exceeded your current quota, please check plan and billing.")
    assert is_permanent_api_error(quota_exc) is True

    # Temporary rate limit 429: retried once by generate_content_with_sdk_retry
    monkeypatch.setattr("src.config.time.sleep", lambda _s: None)
    attempts = {"n": 0}

    class _RateLimitThenOK:
        def generate_content(self, **kwargs):
            attempts["n"] += 1
            if attempts["n"] == 1:
                raise _FakeAPIError(429, "Rate limit exceeded per minute, slow down")
            return SimpleNamespace(text="ok")

    out = generate_content_with_sdk_retry(
        SimpleNamespace(models=_RateLimitThenOK()),
        model="gemini-3.5-flash-lite",
        contents="hi",
    )
    assert out.text == "ok"
    assert attempts["n"] == 2

    # Permanent 403 fails on attempt 1 without retry
    perm_attempts = {"n": 0}

    class _Always403:
        def generate_content(self, **kwargs):
            perm_attempts["n"] += 1
            raise _FakeAPIError(403, "Permission denied")

    try:
        generate_content_with_sdk_retry(
            SimpleNamespace(models=_Always403()),
            model="gemini-3.5-flash-lite",
            contents="hi",
        )
        assert False, "Expected 403 to raise"
    except _FakeAPIError:
        assert perm_attempts["n"] == 1


def test_tutor_handles_timeout_and_503_gracefully_with_sanitized_fallback(monkeypatch):
    diag = classify_error(
        previous_expr="2(x - 3) + 4 = 12",
        erroneous_expr="2x - 3 + 4 = 12",
        sympy_evidence="Expected {7}, got {11/2}",
        error_step_number=2,
        use_llm_fallback=False,
    )

    class _TimeoutModels:
        def generate_content(self, **kwargs):
            raise TimeoutError("Read timed out while calling ?key=AIzaTopSecret1234567890")

    monkeypatch.setattr(
        "src.tutor.get_genai_client",
        lambda purpose="text": SimpleNamespace(models=_TimeoutModels()),
    )

    state, turn1 = init_tutor_session(diag, use_llm=True)
    assert turn1.used_fallback is True
    assert turn1.api_error is not None
    assert "AIzaTopSecret" not in turn1.api_error
    assert "timed out" in turn1.api_error.lower()
    assert len(turn1.tutor_message) > 10

    state2, turn2 = process_student_reply(state, diag, "2x - 6 + 4 = 12", use_llm=True)
    assert state2.is_step_corrected is True
    assert turn2.used_fallback is True
    assert turn2.total_turn_ms is not None


def test_sanitize_api_error_redacts_keys():
    err = Exception("Failed at https://example.com?key=AIzaAbCdEfGhIjKlMnOpQrStUvWxYz Authorization: Bearer secret123")
    cleaned = sanitize_api_error(err)
    assert "AIzaAbCdEf" not in cleaned
    assert "secret123" not in cleaned
    assert "[REDACTED" in cleaned


def test_real_sdk_text_503_retry_and_recovery(monkeypatch):
    clear_client_cache()
    monkeypatch.setenv("GEMINI_API_KEY", "AIzaFakeKeyForRetryTest1234567890")
    monkeypatch.setattr("time.sleep", lambda _s: None)
    client = get_genai_client(purpose="text")
    assert client is not None

    import httpx2

    gemini_ok_body = json.dumps(
        {
            "candidates": [
                {
                    "content": {
                        "parts": [{"text": "Take a look at Step 2 — what happens when you multiply 2 by -3?"}],
                        "role": "model",
                    }
                }
            ]
        }
    )

    send_calls = {"n": 0}

    def fake_send(request, stream=False):
        send_calls["n"] += 1
        if send_calls["n"] == 1:
            return httpx2.Response(
                503,
                json={"error": {"code": 503, "message": "Service Unavailable"}},
                request=request,
            )
        return httpx2.Response(200, text=gemini_ok_body, request=request)

    monkeypatch.setattr(client._api_client._httpx_client, "send", fake_send)
    diag = classify_error(
        previous_expr="2(x - 3) + 4 = 12",
        erroneous_expr="2x - 3 + 4 = 12",
        sympy_evidence="Expected {7}, got {11/2}",
        error_step_number=2,
        use_llm_fallback=False,
    )
    _, turn = init_tutor_session(diag, use_llm=True)
    assert turn.used_fallback is False
    assert send_calls["n"] == 2
    clear_client_cache()


def test_real_sdk_extraction_uses_single_attempt_and_classifies_504(monkeypatch):
    clear_client_cache()
    monkeypatch.setenv("GEMINI_API_KEY", "AIzaFakeKeyForRetryTest1234567890")
    monkeypatch.setattr("time.sleep", lambda _s: None)
    client = get_genai_client(purpose="extraction")
    assert client is not None

    import httpx2

    sample_bytes = Path("assets/sample_problem.png").read_bytes()

    # Case 1: 504 with "Gateway timeout" text -> 1 attempt only, classified as "504" (not "timeout")
    calls_504 = {"n": 0}

    def always_504(request, stream=False):
        calls_504["n"] += 1
        return httpx2.Response(
            504,
            json={"error": {"code": 504, "message": "Gateway timeout exceeded"}},
            request=request,
        )

    monkeypatch.setattr(client._api_client._httpx_client, "send", always_504)
    res_504 = extract_from_image(sample_bytes, mime_type="image/png", session_cache={})
    assert res_504.api_error is not None
    assert calls_504["n"] == 1
    assert res_504.attempts == 1
    assert len(res_504.attempt_durations_ms) == 1
    assert res_504.http_status == 504
    assert res_504.failure_category == "504"

    # Case 2: 503 during extraction -> 1 attempt only (attempts=1 avoids another 60s wait)
    calls_503 = {"n": 0}

    def always_503(request, stream=False):
        calls_503["n"] += 1
        return httpx2.Response(
            503,
            json={"error": {"code": 503, "message": "Overloaded"}},
            request=request,
        )

    monkeypatch.setattr(client._api_client._httpx_client, "send", always_503)
    res_503 = extract_from_image(sample_bytes, mime_type="image/png", session_cache={})
    assert res_503.api_error is not None
    assert calls_503["n"] == 1
    assert res_503.attempts == 1
    assert res_503.http_status == 503
    assert res_503.failure_category == "503"

    # Case 3: Client-side ReadTimeout -> 1 attempt only, classified as "timeout"
    calls_timeout = {"n": 0}

    def always_timeout(request, stream=False):
        calls_timeout["n"] += 1
        raise httpx2.ReadTimeout("Timed out", request=request)

    monkeypatch.setattr(client._api_client._httpx_client, "send", always_timeout)
    res_to = extract_from_image(sample_bytes, mime_type="image/png", session_cache={})
    assert res_to.api_error is not None
    assert calls_timeout["n"] == 1
    assert res_to.attempts == 1
    assert len(res_to.attempt_durations_ms) == 1
    assert res_to.failure_category == "timeout"

    # Case 4: Permanent 401 -> 1 attempt only, never retried
    calls_401 = {"n": 0}

    def always_401(request, stream=False):
        calls_401["n"] += 1
        return httpx2.Response(
            401,
            json={"error": {"code": 401, "message": "API key not valid"}},
            request=request,
        )

    monkeypatch.setattr(client._api_client._httpx_client, "send", always_401)
    res_401 = extract_from_image(sample_bytes, mime_type="image/png", session_cache={})
    assert res_401.api_error is not None
    assert calls_401["n"] == 1
    assert res_401.attempts == 1
    assert res_401.http_status == 401
    assert res_401.failure_category == "auth_error"

    # Direct classify_failure_category check for 504 with timeout wording
    assert classify_failure_category(_FakeAPIError(504, "Deadline timeout")) == "504"
    clear_client_cache()


def test_no_deprecated_use_container_width_in_project():
    for folder in (Path("."), Path("src"), Path("assets"), Path("tests")):
        for py_file in folder.glob("*.py"):
            if py_file.name == "test_performance_and_reliability.py":
                continue
            text = py_file.read_text(encoding="utf-8")
            assert "use_container_width" not in text, f"Deprecated use_container_width in {py_file}"


def test_app_html_blocks_pass_through_safe_unindented_helper(monkeypatch):
    app_text = Path("app.py").read_text(encoding="utf-8")
    assert app_text.count("unsafe_allow_html=True") == 1

    import app

    captured = []
    monkeypatch.setattr(app.st, "markdown", lambda body, unsafe_allow_html=False: captured.append((body, unsafe_allow_html)))
    app._render_landing_screen()
    assert len(captured) >= 5
    for body, is_html in captured:
        assert is_html is True
        for line in body.splitlines():
            assert line != "", "Blank lines inside HTML blocks break CommonMark HTML parsing"
            assert not line.startswith("    "), f"4+ space indent triggers code block: {line!r}"


def test_upload_size_config_matches_extractor_limit():
    import tomllib

    cfg = tomllib.loads(Path(".streamlit/config.toml").read_text(encoding="utf-8"))
    assert cfg["server"]["maxUploadSize"] == 12
    assert MAX_IMAGE_UPLOAD_BYTES == 12 * 1024 * 1024


def test_workspace_subtitle_and_step_status_labels_after_first_error():
    import app
    from assets.demo_scripts import STUDENT_A_DEMO
    from src.parser import parse_math_step
    from src.verifier import verify_solution

    assert app._get_workspace_subtitle("student_a") == "Student A · Quick Learner"
    assert app._get_workspace_subtitle("student_b") == "Student B · Needs More Guidance"
    assert app._get_workspace_subtitle(None) == "Uploaded Solution · Step-by-Step Review"

    ext = STUDENT_A_DEMO.extraction_fixture
    parsed = [parse_math_step(s.extracted_expr_text, s.step_number) for s in ext.steps]
    report = verify_solution(ext.problem_expr_text, parsed)
    by_step = {t.to_step: t for t in report.transitions}

    _, _, label_1 = app._get_step_status_meta(1, by_step[1], report, False)
    _, _, label_2 = app._get_step_status_meta(2, by_step[2], report, False)
    _, _, label_3 = app._get_step_status_meta(3, by_step[3], report, False)
    _, _, label_4 = app._get_step_status_meta(4, by_step[4], report, False)
    _, _, label_5 = app._get_step_status_meta(5, by_step[5], report, False)

    assert label_1 == "Correct step"
    assert label_2 == "First mistake"
    assert label_3 == "Follows previous step"
    assert label_4 == "Follows previous step"
    assert label_5 == "Follows previous step"

    # Unverified step
    unable_trans = type("T", (), {"outcome": "UNABLE_TO_VERIFY"})()
    _, _, label_u = app._get_step_status_meta(1, unable_trans, None, False)
    assert label_u == "Unable to verify"


def test_app_css_suppresses_stmain_focus_visible_overlay(monkeypatch):
    import app

    captured = []
    monkeypatch.setattr(app.st, "markdown", lambda body, unsafe_allow_html=False: captured.append(body))
    app._inject_custom_css()
    css = "\n".join(captured)
    assert '[data-testid="stMain"]:focus-visible::before' in css
    assert "content: none !important;" in css
    assert "box-shadow: none !important;" in css
