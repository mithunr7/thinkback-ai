"""Multimodal handwriting extractor with safe preprocessing, session caching, and retries.

Never executes model-generated expressions. All extracted expression strings are
validated by the restricted parser before verification.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import io
import json
import time
from typing import Optional, Tuple

from PIL import Image, ImageOps

from src.config import (
    GeminiCallError,
    SUPPORTED_TOPICS,
    generate_content_with_telemetry,
    get_gemini_model,
    get_genai_client,
    sanitize_api_error,
)
from src.parser import parse_math_step
from src.schemas import ExtractedStep, ExtractionResult

EXTRACTION_PROMPT_VERSION = "v2"
MAX_IMAGE_UPLOAD_BYTES = 12 * 1024 * 1024  # 12 MB upload limit
MAX_IMAGE_DIMENSION = 2000
MIN_IMAGE_DIMENSION = 16
MAX_IMAGE_PIXELS = 40_000_000
JPEG_QUALITY = 88
SMALL_PNG_KEEP_BYTES = 1_500_000
SMALL_JPEG_KEEP_BYTES = 450_000
MAX_SESSION_CACHE_ENTRIES = 8

_EXTRACTION_PROMPT = (
    "Transcribe this Class 10 maths photo into JSON in one pass.\n"
    "MVP in_scope=true ONLY for: 1-var linear equations, distributive property, "
    "polynomial simplification/identities, and arithmetic/sign/basic fraction work.\n"
    "Set in_scope=false (with out_of_scope_reason) for quadratics, 2-var systems, AP, "
    "geometry, trigonometry, or word problems without written equations.\n"
    "Rules:\n"
    "- Copy `problem_transcription`, `problem_expr_text`, and `problem_latex`.\n"
    "- Extract every handwritten step in order (`display_latex`, plain ASCII `extracted_expr_text`).\n"
    "- Report qualitative `confidence` ('high'|'medium'|'low') and `ambiguous_portions`.\n"
    "- Preserve every step exactly as written: NEVER auto-correct mistakes and NEVER invent missing steps."
)

_EXTRACTION_SCHEMA = {
    "type": "object",
    "properties": {
        "in_scope": {"type": "boolean"},
        "out_of_scope_reason": {"type": "string", "nullable": True},
        "topic": {"type": "string"},
        "problem_transcription": {"type": "string"},
        "problem_expr_text": {"type": "string", "nullable": True},
        "problem_latex": {"type": "string", "nullable": True},
        "steps": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "step_number": {"type": "integer"},
                    "display_latex": {"type": "string"},
                    "extracted_expr_text": {"type": "string"},
                    "confidence": {"type": "string", "enum": ["high", "medium", "low"]},
                    "ambiguous_portions": {
                        "type": "array",
                        "items": {"type": "string"},
                    },
                },
                "required": [
                    "step_number",
                    "display_latex",
                    "extracted_expr_text",
                    "confidence",
                    "ambiguous_portions",
                ],
            },
        },
    },
    "required": [
        "in_scope",
        "topic",
        "problem_transcription",
        "steps",
    ],
}


@dataclass(frozen=True)
class ImagePreprocessStats:
    original_bytes: int
    processed_bytes: int
    original_dimensions: Tuple[int, int]
    processed_dimensions: Tuple[int, int]
    was_resized: bool
    was_reencoded: bool
    preprocessing_ms: float


def make_extraction_cache_key(image_bytes: bytes, model_name: Optional[str] = None) -> str:
    """Build a session cache key from image SHA256, active model, and prompt version."""
    digest = hashlib.sha256(image_bytes).hexdigest()
    model = model_name or get_gemini_model()
    return f"{digest}:{model}:{EXTRACTION_PROMPT_VERSION}"


def preprocess_image(
    image_bytes: bytes,
    mime_type: str = "image/png",
) -> Tuple[bytes, str, ImagePreprocessStats]:
    """Validate, EXIF-orient, and safely optimize image size without harming legibility."""
    t0 = time.perf_counter()
    orig_len = len(image_bytes)
    if orig_len == 0:
        raise ValueError("Uploaded image is empty.")
    if orig_len > MAX_IMAGE_UPLOAD_BYTES:
        raise ValueError(
            f"Uploaded image ({orig_len / (1024 * 1024):.1f} MB) exceeds the 12 MB size limit."
        )

    try:
        with Image.open(io.BytesIO(image_bytes)) as opened:
            orig_format = (opened.format or "").upper()
            exif_orientation = opened.getexif().get(274, 1)
            exif_changed = exif_orientation not in (1, None)
            img = ImageOps.exif_transpose(opened)
            img.load()
    except Exception as exc:
        raise ValueError(f"Could not decode uploaded image: {exc}") from exc

    orig_w, orig_h = img.size
    if orig_w < MIN_IMAGE_DIMENSION or orig_h < MIN_IMAGE_DIMENSION:
        raise ValueError(
            f"Image dimensions ({orig_w}x{orig_h}) are too small to read handwriting reliably."
        )
    if orig_w * orig_h > MAX_IMAGE_PIXELS:
        raise ValueError("Image resolution exceeds safe pixel limit.")

    was_resized = False
    max_dim = max(orig_w, orig_h)
    if max_dim > MAX_IMAGE_DIMENSION:
        scale = MAX_IMAGE_DIMENSION / float(max_dim)
        new_w = max(1, int(round(orig_w * scale)))
        new_h = max(1, int(round(orig_h * scale)))
        img = img.resize((new_w, new_h), Image.Resampling.LANCZOS)
        was_resized = True

    proc_w, proc_h = img.size
    is_png = mime_type.lower() == "image/png" or orig_format == "PNG"

    if is_png:
        # Preserve lossless PNG crispness for handwriting/diagrams; keep small PNGs unchanged.
        if not was_resized and not exif_changed and orig_len <= SMALL_PNG_KEEP_BYTES:
            elapsed = (time.perf_counter() - t0) * 1000.0
            return (
                image_bytes,
                "image/png",
                ImagePreprocessStats(
                    original_bytes=orig_len,
                    processed_bytes=orig_len,
                    original_dimensions=(orig_w, orig_h),
                    processed_dimensions=(proc_w, proc_h),
                    was_resized=False,
                    was_reencoded=False,
                    preprocessing_ms=round(elapsed, 2),
                ),
            )
        buf = io.BytesIO()
        img.save(buf, format="PNG", optimize=True)
        out_bytes = buf.getvalue()
        if not was_resized and not exif_changed and len(out_bytes) >= orig_len:
            out_bytes = image_bytes
            reencoded = False
        else:
            reencoded = True
        elapsed = (time.perf_counter() - t0) * 1000.0
        return (
            out_bytes,
            "image/png",
            ImagePreprocessStats(
                original_bytes=orig_len,
                processed_bytes=len(out_bytes),
                original_dimensions=(orig_w, orig_h),
                processed_dimensions=(proc_w, proc_h),
                was_resized=was_resized,
                was_reencoded=reencoded,
                preprocessing_ms=round(elapsed, 2),
            ),
        )

    # Photographic inputs (JPEG / WEBP): keep small crisp JPEGs unchanged, else quality=88 JPEG.
    if (
        not was_resized
        and not exif_changed
        and mime_type.lower() in ("image/jpeg", "image/jpg")
        and orig_len <= SMALL_JPEG_KEEP_BYTES
    ):
        elapsed = (time.perf_counter() - t0) * 1000.0
        return (
            image_bytes,
            "image/jpeg",
            ImagePreprocessStats(
                original_bytes=orig_len,
                processed_bytes=orig_len,
                original_dimensions=(orig_w, orig_h),
                processed_dimensions=(proc_w, proc_h),
                was_resized=False,
                was_reencoded=False,
                preprocessing_ms=round(elapsed, 2),
            ),
        )

    if img.mode in ("RGBA", "LA", "P"):
        bg = Image.new("RGB", img.size, (255, 255, 255))
        converted = img.convert("RGBA")
        bg.paste(converted, mask=converted.split()[-1])
        img = bg
    elif img.mode != "RGB":
        img = img.convert("RGB")

    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=JPEG_QUALITY, optimize=True)
    out_bytes = buf.getvalue()
    if (
        not was_resized
        and not exif_changed
        and mime_type.lower() in ("image/jpeg", "image/jpg")
        and len(out_bytes) >= orig_len
    ):
        out_bytes = image_bytes
        out_mime = "image/jpeg"
        reencoded = False
    else:
        out_mime = "image/jpeg"
        reencoded = True

    elapsed = (time.perf_counter() - t0) * 1000.0
    return (
        out_bytes,
        out_mime,
        ImagePreprocessStats(
            original_bytes=orig_len,
            processed_bytes=len(out_bytes),
            original_dimensions=(orig_w, orig_h),
            processed_dimensions=(proc_w, proc_h),
            was_resized=was_resized,
            was_reencoded=reencoded,
            preprocessing_ms=round(elapsed, 2),
        ),
    )


def validate_extracted_steps_with_parser(result: ExtractionResult) -> ExtractionResult:
    """Cross-check extracted_expr_text using the restricted parser (never trust blindly)."""
    validated_steps: list[ExtractedStep] = []
    for step in result.steps:
        parsed = parse_math_step(step.extracted_expr_text, step_number=step.step_number)
        notes = list(step.ambiguous_portions)
        conf = step.confidence
        if parsed.parse_status != "parsed":
            conf = "low" if conf == "high" else conf
            if parsed.parse_error:
                notes.append(f"Parser check needs confirmation: {parsed.parse_error}")
        validated_steps.append(
            ExtractedStep(
                step_number=step.step_number,
                display_latex=step.display_latex,
                extracted_expr_text=step.extracted_expr_text,
                confidence=conf,
                ambiguous_portions=notes,
            )
        )
    result.steps = validated_steps
    return result


def extract_from_image(
    image_bytes: bytes,
    mime_type: str = "image/png",
    session_cache: Optional[dict[str, ExtractionResult]] = None,
) -> ExtractionResult:
    """Extract question and handwritten steps from an image via Gemini API.

    Uses optional session-scoped caching keyed on SHA256(original bytes), model, and prompt version.
    """
    model_name = get_gemini_model()
    cache_key = make_extraction_cache_key(image_bytes, model_name=model_name)

    if session_cache is not None and cache_key in session_cache:
        t_cache = time.perf_counter()
        cached = session_cache[cache_key].model_copy(deep=True)
        cached.cache_hit = True
        cached.preprocessing_ms = 0.0
        cached.extraction_ms = round((time.perf_counter() - t_cache) * 1000.0, 2)
        return cached

    try:
        processed_bytes, out_mime, prep_stats = preprocess_image(image_bytes, mime_type=mime_type)
    except ValueError as exc:
        return ExtractionResult(
            in_scope=True,
            topic=SUPPORTED_TOPICS[0],
            problem_transcription="",
            steps=[],
            api_error=str(exc),
        )

    client = get_genai_client(purpose="extraction")
    if client is None:
        return ExtractionResult(
            in_scope=True,
            topic=SUPPORTED_TOPICS[0],
            problem_transcription="",
            steps=[],
            preprocessing_ms=prep_stats.preprocessing_ms,
            api_error=(
                "GEMINI_API_KEY is not configured. Add it to your .env file to extract "
                "from uploaded photos, or use the built-in Student A / Student B demo fixtures."
            ),
        )

    t_api = time.perf_counter()
    try:
        from google.genai import types

        image_part = types.Part.from_bytes(data=processed_bytes, mime_type=out_mime)
        telemetry = generate_content_with_telemetry(
            client,
            model=model_name,
            contents=[_EXTRACTION_PROMPT, image_part],
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=_EXTRACTION_SCHEMA,
                temperature=0.1,
                thinking_config=types.ThinkingConfig(
                    thinking_level=types.ThinkingLevel.MINIMAL,
                ),
            ),
            allow_429_retry=False,
        )
        raw_text = (telemetry.response.text or "").strip()
        if not raw_text:
            raise ValueError("Empty response from Gemini extraction model.")
        data = json.loads(raw_text)
        result = ExtractionResult.model_validate(data)
        result = validate_extracted_steps_with_parser(result)
        result.cache_hit = False
        result.preprocessing_ms = prep_stats.preprocessing_ms
        result.extraction_ms = telemetry.total_elapsed_ms
        result.attempts = telemetry.attempts
        result.attempt_durations_ms = telemetry.attempt_durations_ms
        result.http_status = telemetry.http_status
        result.failure_category = None

        if session_cache is not None and result.api_error is None:
            if len(session_cache) >= MAX_SESSION_CACHE_ENTRIES:
                oldest_key = next(iter(session_cache))
                session_cache.pop(oldest_key, None)
            session_cache[cache_key] = result.model_copy(deep=True)

        return result
    except GeminiCallError as call_err:
        return ExtractionResult(
            in_scope=True,
            topic=SUPPORTED_TOPICS[0],
            problem_transcription="",
            steps=[],
            preprocessing_ms=prep_stats.preprocessing_ms,
            extraction_ms=call_err.total_elapsed_ms,
            attempts=call_err.attempts,
            attempt_durations_ms=call_err.attempt_durations_ms,
            http_status=call_err.http_status,
            failure_category=call_err.failure_category,
            api_error=f"Image extraction failed safely: {call_err}",
        )
    except Exception as exc:
        return ExtractionResult(
            in_scope=True,
            topic=SUPPORTED_TOPICS[0],
            problem_transcription="",
            steps=[],
            preprocessing_ms=prep_stats.preprocessing_ms,
            extraction_ms=round((time.perf_counter() - t_api) * 1000.0, 2),
            attempts=1,
            attempt_durations_ms=[],
            http_status=None,
            failure_category="validation_error",
            api_error=f"Image extraction failed safely: {sanitize_api_error(exc)}",
        )
