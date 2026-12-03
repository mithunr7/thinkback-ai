"""Configuration, cached Gemini clients, bounded timeouts/retries, and error sanitization."""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
import os
import random
import re
import threading
import time
from typing import Any, Literal, Optional

from dotenv import load_dotenv

load_dotenv()

DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"
MAX_HINT_LEVEL = 4
EXTRACTION_TIMEOUT_MS = 60_000
EXTRACTION_RETRY_ATTEMPTS = 1
EXTRACTION_RETRY_HTTP_CODES = (500, 502, 503)
TEXT_TIMEOUT_MS = 15_000
MAX_RETRY_ATTEMPTS = 2
RETRY_INITIAL_DELAY_S = 0.5
RETRY_MAX_DELAY_S = 1.5
RETRY_EXP_BASE = 2.0
RETRY_JITTER = 0.5
TRANSIENT_HTTP_CODES = (408, 500, 502, 503, 504)

SUPPORTED_TOPICS = (
    "linear_equation_one_var",
    "distributive_property",
    "polynomial_simplification",
    "basic_identities",
    "fraction_operations",
)

_KEY_PATTERN = re.compile(r"AIza[0-9A-Za-z_\-]{10,}")
_QUERY_KEY_PATTERN = re.compile(r"([?&]key=)[^&\s\"']+", re.IGNORECASE)
_BEARER_PATTERN = re.compile(r"(Bearer\s+)[A-Za-z0-9._\-]+", re.IGNORECASE)

_attempt_tls = threading.local()


@dataclass
class CallTelemetry:
    response: Any = None
    attempts: int = 0
    attempt_durations_ms: list[float] = field(default_factory=list)
    http_status: Optional[int] = None
    failure_category: Optional[str] = None
    total_elapsed_ms: float = 0.0


def get_gemini_api_key() -> Optional[str]:
    """Return GEMINI_API_KEY from environment, ignoring empty or placeholder values."""
    key = (os.getenv("GEMINI_API_KEY") or "").strip()
    if not key or key == "your_gemini_api_key_here":
        return None
    return key


def get_gemini_model() -> str:
    """Return configured Gemini model name, defaulting to gemini-3.5-flash-lite."""
    model = (os.getenv("GEMINI_MODEL") or "").strip()
    return model or DEFAULT_GEMINI_MODEL


def _attach_attempt_telemetry_hook(client: Any) -> None:
    """Instrument BaseApiClient._request_once to record per-attempt duration and count."""
    api_client = getattr(client, "_api_client", None)
    if api_client is None:
        return
    orig_request_once = getattr(api_client, "_request_once", None)
    if orig_request_once is None or getattr(orig_request_once, "_thinkback_wrapped", False):
        return

    def _tracked_request_once(http_request: Any, stream: bool = False) -> Any:
        t0 = time.perf_counter()
        try:
            resp = orig_request_once(http_request, stream=stream)
            elapsed = round((time.perf_counter() - t0) * 1000.0, 2)
            durations = getattr(_attempt_tls, "durations", None)
            if isinstance(durations, list):
                durations.append(elapsed)
            _attempt_tls.last_status = 200
            return resp
        except Exception as exc:
            elapsed = round((time.perf_counter() - t0) * 1000.0, 2)
            durations = getattr(_attempt_tls, "durations", None)
            if isinstance(durations, list):
                durations.append(elapsed)
            _attempt_tls.last_status = _extract_status_code(exc)
            raise

    _tracked_request_once._thinkback_wrapped = True  # type: ignore[attr-defined]
    api_client._request_once = _tracked_request_once


@lru_cache(maxsize=4)
def _build_cached_genai_client(
    api_key: str,
    timeout_ms: int,
    attempts: int,
    retry_codes: tuple[int, ...],
) -> Any:
    """Build and cache a google-genai Client configured with HttpOptions & HttpRetryOptions."""
    from google import genai
    from google.genai import types

    retry_opts = types.HttpRetryOptions(
        attempts=attempts,
        initial_delay=RETRY_INITIAL_DELAY_S,
        max_delay=RETRY_MAX_DELAY_S,
        exp_base=RETRY_EXP_BASE,
        jitter=RETRY_JITTER,
        http_status_codes=list(retry_codes),
    )
    http_opts = types.HttpOptions(
        timeout=timeout_ms,
        retry_options=retry_opts,
    )
    client = genai.Client(api_key=api_key, http_options=http_opts)
    _attach_attempt_telemetry_hook(client)
    return client


def get_genai_client(purpose: Literal["extraction", "text"] = "text") -> Optional[Any]:
    """Return a cached google-genai Client for the requested workload, or None if unconfigured."""
    api_key = get_gemini_api_key()
    if not api_key:
        return None
    if purpose == "extraction":
        timeout_ms = EXTRACTION_TIMEOUT_MS
        attempts = EXTRACTION_RETRY_ATTEMPTS
        retry_codes = EXTRACTION_RETRY_HTTP_CODES
    else:
        timeout_ms = TEXT_TIMEOUT_MS
        attempts = MAX_RETRY_ATTEMPTS
        retry_codes = TRANSIENT_HTTP_CODES
    try:
        return _build_cached_genai_client(api_key, timeout_ms, attempts, retry_codes)
    except Exception:
        return None


def clear_client_cache() -> None:
    """Clear cached Gemini clients (useful in tests when env changes)."""
    _build_cached_genai_client.cache_clear()


def _extract_status_code(exc: Exception) -> Optional[int]:
    code = getattr(exc, "code", None)
    if isinstance(code, int):
        return code
    status_code = getattr(exc, "status_code", None)
    if isinstance(status_code, int):
        return status_code
    msg = str(exc)
    for candidate in (400, 401, 403, 404, 408, 429, 500, 502, 503, 504):
        if re.search(rf"\b{candidate}\b", msg):
            return candidate
    return None


def is_exhausted_quota_error(exc: Exception) -> bool:
    """Distinguish permanent quota/billing exhaustion from temporary rate limiting."""
    msg = str(exc).lower()
    exhaustion_markers = (
        "exceeded your current quota",
        "quota exceeded",
        "billing",
        "limit: 0",
        "free_tier",
        "plan and billing",
        "insufficient quota",
    )
    return any(marker in msg for marker in exhaustion_markers)


def is_permanent_api_error(exc: Exception) -> bool:
    """Return True for non-retryable API errors (invalid keys, permissions, malformed input)."""
    code = _extract_status_code(exc)
    if code in (400, 401, 403, 404):
        return True
    if code == 429 and is_exhausted_quota_error(exc):
        return True
    msg = str(exc).lower()
    permanent_markers = (
        "api key not valid",
        "api_key_invalid",
        "invalid argument",
        "permission denied",
        "unauthenticated",
        "unauthorized",
        "forbidden",
    )
    return any(marker in msg for marker in permanent_markers)


def classify_failure_category(exc: Exception) -> str:
    """Categorize an API exception without exposing sensitive details."""
    code = _extract_status_code(exc)
    lowered = str(exc).lower()
    if code == 504:
        return "504"
    if code == 503:
        return "503"
    if code in (500, 502):
        return str(code)
    if code == 429:
        return "429_quota_exhausted" if is_exhausted_quota_error(exc) else "429"
    if isinstance(exc, TimeoutError) or "timeout" in lowered or "timed out" in lowered or code == 408:
        return "timeout"
    if code in (401, 403) or "api key" in lowered or "permission" in lowered:
        return "auth_error"
    if code == 400 or "invalid argument" in lowered:
        return "invalid_request"
    if code == 404 or "not found" in lowered:
        return "model_not_found"
    if isinstance(exc, ConnectionError) or "connect" in lowered or "getaddrinfo" in lowered:
        return "network_error"
    return "other"


def sanitize_api_error(exc: Exception) -> str:
    """Produce a concise, secret-free error message safe for UI display and diagnostics."""
    code = _extract_status_code(exc)
    raw = str(exc)
    raw = _KEY_PATTERN.sub("[REDACTED_KEY]", raw)
    raw = _QUERY_KEY_PATTERN.sub(r"\1[REDACTED]", raw)
    raw = _BEARER_PATTERN.sub(r"\1[REDACTED]", raw)
    lowered = raw.lower()

    if code in (401, 403) or "api key not valid" in lowered or "api_key_invalid" in lowered:
        return "Gemini authentication failed. Please check GEMINI_API_KEY in your .env file."
    if code == 400 or "invalid argument" in lowered:
        return "Gemini rejected the request payload as invalid (400)."
    if code == 404 or "not found" in lowered:
        return "Configured Gemini model was not found (404). Check GEMINI_MODEL in .env."
    if code == 429 or "429" in lowered or "resource_exhausted" in lowered:
        if is_exhausted_quota_error(exc):
            return "Gemini API quota or billing limit is exhausted (429)."
        return "Gemini rate limit reached temporarily (429). Please retry in a moment."
    if code == 503 or "503" in lowered:
        return "Gemini service is temporarily unavailable (503). Please try again shortly."
    if code in (500, 502, 504) or any(str(c) in lowered for c in (500, 502, 504)):
        return f"Gemini server error ({code or '5xx'}). Please try again shortly."
    if isinstance(exc, TimeoutError) or "timeout" in lowered or "timed out" in lowered:
        return "Gemini API request timed out."
    if isinstance(exc, ConnectionError) or "connection" in lowered or "getaddrinfo" in lowered:
        return "Network connection error while contacting Gemini API."
    return f"Gemini request error: {raw[:160]}"


def generate_content_with_telemetry(
    client: Any,
    *,
    model: str,
    contents: Any,
    config: Optional[Any] = None,
    allow_429_retry: bool = True,
) -> CallTelemetry:
    """Invoke client.models.generate_content and record attempts, per-attempt durations, and status.

    SDK HttpRetryOptions handles configured transient retries without stacking custom loops.
    For text calls (`allow_429_retry=True`), temporary 429 rate limits (not exhausted
    quota/billing) get one bounded retry. Extraction passes `allow_429_retry=False` with
    `attempts=1` so failed extraction returns immediately for manual retry.
    """
    _attempt_tls.durations = []
    _attempt_tls.last_status = None
    t_start = time.perf_counter()

    def _run_once() -> Any:
        # Fallback timing when _api_client._request_once is not present (e.g. mocked clients)
        has_hook = getattr(getattr(client, "_api_client", None), "_request_once", None) is not None
        t0 = time.perf_counter()
        try:
            resp = client.models.generate_content(
                model=model,
                contents=contents,
                config=config,
            )
            if not has_hook:
                _attempt_tls.durations.append(round((time.perf_counter() - t0) * 1000.0, 2))
                _attempt_tls.last_status = 200
            return resp
        except Exception as exc:
            if not has_hook:
                _attempt_tls.durations.append(round((time.perf_counter() - t0) * 1000.0, 2))
                _attempt_tls.last_status = _extract_status_code(exc)
            raise

    try:
        resp = _run_once()
        durations = list(_attempt_tls.durations)
        return CallTelemetry(
            response=resp,
            attempts=max(1, len(durations)),
            attempt_durations_ms=durations,
            http_status=_attempt_tls.last_status or 200,
            failure_category=None,
            total_elapsed_ms=round((time.perf_counter() - t_start) * 1000.0, 2),
        )
    except Exception as exc:
        code = _extract_status_code(exc)
        if (
            allow_429_retry
            and not is_permanent_api_error(exc)
            and code == 429
            and not is_exhausted_quota_error(exc)
        ):
            # Bounded single retry for temporary 429 only (SDK does not retry 429)
            time.sleep(min(RETRY_MAX_DELAY_S, RETRY_INITIAL_DELAY_S + random.uniform(0.0, RETRY_JITTER)))
            try:
                resp = _run_once()
                durations = list(_attempt_tls.durations)
                return CallTelemetry(
                    response=resp,
                    attempts=max(1, len(durations)),
                    attempt_durations_ms=durations,
                    http_status=_attempt_tls.last_status or 200,
                    failure_category=None,
                    total_elapsed_ms=round((time.perf_counter() - t_start) * 1000.0, 2),
                )
            except Exception as retry_exc:
                exc = retry_exc

        durations = list(_attempt_tls.durations)
        raise GeminiCallError(
            original_exc=exc,
            attempts=max(1, len(durations)),
            attempt_durations_ms=durations,
            http_status=_extract_status_code(exc) or _attempt_tls.last_status,
            failure_category=classify_failure_category(exc),
            total_elapsed_ms=round((time.perf_counter() - t_start) * 1000.0, 2),
        ) from exc
    finally:
        _attempt_tls.durations = None
        _attempt_tls.last_status = None


class GeminiCallError(Exception):
    """Carries attempt telemetry and sanitized failure category when Gemini fails."""

    def __init__(
        self,
        *,
        original_exc: Exception,
        attempts: int,
        attempt_durations_ms: list[float],
        http_status: Optional[int],
        failure_category: str,
        total_elapsed_ms: float,
    ) -> None:
        super().__init__(sanitize_api_error(original_exc))
        self.original_exc = original_exc
        self.attempts = attempts
        self.attempt_durations_ms = attempt_durations_ms
        self.http_status = http_status
        self.failure_category = failure_category
        self.total_elapsed_ms = total_elapsed_ms


def generate_content_with_sdk_retry(
    client: Any,
    *,
    model: str,
    contents: Any,
    config: Optional[Any] = None,
) -> Any:
    """Convenience wrapper returning just response.text holder, raising underlying error if failed."""
    try:
        return generate_content_with_telemetry(
            client, model=model, contents=contents, config=config
        ).response
    except GeminiCallError as err:
        raise err.original_exc from err
