"""Generate a shared synthetic notebook-style handwritten math image for A/B demos."""

from __future__ import annotations

import os
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ASSETS_DIR = Path(__file__).resolve().parent


def _load_handwriting_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """Pick a clean handwriting-like Windows font if available, else default."""
    candidates = [
        r"C:\Windows\Fonts\segoepr.ttf",   # Segoe Print
        r"C:\Windows\Fonts\segoesc.ttf",   # Segoe Script
        r"C:\Windows\Fonts\comic.ttf",     # Comic Sans MS
        r"C:\Windows\Fonts\arial.ttf",
    ]
    for path in candidates:
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, size)
            except Exception:
                continue
    return ImageFont.load_default()


def render_notebook_sample(
    output_path: Path,
    title: str,
    question_line: str,
    steps: list[str],
    note_tag: str,
) -> None:
    """Render a high-contrast ruled-notebook image simulating student handwriting."""
    width, height = 900, 620
    img = Image.new("RGB", (width, height), (252, 250, 242))
    draw = ImageDraw.Draw(img)

    # Notebook ruled horizontal lines
    for y in range(70, height - 30, 56):
        draw.line([(40, y), (width - 40, y)], fill=(205, 222, 240), width=2)
    # Left margin red line
    draw.line([(105, 25), (105, height - 25)], fill=(230, 145, 145), width=3)

    header_font = _load_handwriting_font(22)
    math_font = _load_handwriting_font(30)
    tag_font = _load_handwriting_font(18)

    ink_q = (25, 45, 95)
    ink_step = (32, 38, 68)
    ink_muted = (110, 115, 130)

    draw.text((125, 26), title, fill=ink_muted, font=header_font)
    draw.text((125, 78), question_line, fill=ink_q, font=math_font)

    y_pos = 148
    for idx, line in enumerate(steps, start=1):
        draw.text((125, y_pos), f"Step {idx}:  {line}", fill=ink_step, font=math_font)
        y_pos += 66

    draw.text((125, height - 52), note_tag, fill=ink_muted, font=tag_font)
    img.save(output_path, format="PNG")


def generate_all() -> None:
    """Generate the shared handwritten-style sample problem image for Student A & B."""
    render_notebook_sample(
        output_path=ASSETS_DIR / "sample_problem.png",
        title="Class 10 Maths Practice — Distributive Property",
        question_line="Q: Solve for x:  2(x - 3) + 4 = 12",
        steps=[
            "2(x - 3) + 4 = 12",
            "2x - 3 + 4 = 12",
            "2x + 1 = 12",
            "2x = 11",
            "x = 11/2",
        ],
        note_tag="Shared handwritten sample for Student A & Student B adaptive demos",
    )


if __name__ == "__main__":
    generate_all()
    print("Generated sample_problem.png in", ASSETS_DIR)
