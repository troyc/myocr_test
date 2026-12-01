"""Prompt construction and JSON extraction helpers."""

from __future__ import annotations

import json
import re
from typing import Any

from ocrbench.models import EvalMode

_FENCE_RE = re.compile(r"```(?:json)?\s*\n?(.*?)\n?\s*```", re.DOTALL | re.IGNORECASE)


def build_prompt(
    task_prompt: str,
    json_schema: dict[str, Any],
    image_filename: str,
    mode: EvalMode,
    *,
    uses_file_attachment: bool = False,
) -> str:
    """Build a consistent prompt with mode rules and embedded JSON schema."""
    schema_str = json.dumps(json_schema, indent=2)

    if mode == "vision-only":
        if uses_file_attachment:
            inspection_rule = (
                f"Inspect ONLY the attached document image ({image_filename}). "
                "Do NOT invoke any shell, Python, or file-editing tools."
            )
        else:
            inspection_rule = (
                f"Inspect ONLY the image file `{image_filename}` in the current working directory "
                "using a single file-read/view tool call. Do NOT run shell, bash, or Python commands, "
                "and do NOT modify or create files."
            )
    else:
        if uses_file_attachment:
            inspection_rule = (
                f"The document image `{image_filename}` is attached and also available in the "
                "current working directory. If any region is dense or faint, use Python (`PIL`/Pillow) "
                "to crop, zoom, rotate, or contrast-enhance regions and inspect the cropped images. "
                "Do NOT search for or install external OCR packages (tesseract, pytesseract, easyocr). "
                "Keep tool use concise (at most 1–3 crop/zoom steps) before answering."
            )
        else:
            inspection_rule = (
                f"The document image `{image_filename}` is in the current working directory. "
                "Read it first, and if any region is dense or faint, use Python (`PIL`/Pillow) "
                "to crop, zoom, rotate, or contrast-enhance regions and read the cropped images. "
                "Do NOT search for or install external OCR packages (tesseract, pytesseract, easyocr). "
                "Keep tool use concise (at most 1–3 crop/zoom steps) before answering."
            )

    return (
        f"{task_prompt.strip()}\n\n"
        f"Instructions:\n"
        f"- {inspection_rule}\n"
        f"- Read only what is visibly written on the document; do not guess from memory.\n"
        f"- Return ONLY a single valid JSON object (no surrounding prose or markdown) matching this JSON Schema:\n"
        f"{schema_str}\n"
    )


def extract_json_from_text(text: str) -> tuple[dict[str, Any] | None, str | None]:
    """Extract a JSON object from raw model text, markdown fences, or mixed prose."""
    cleaned = (text or "").strip()
    if not cleaned:
        return None, "Empty assistant output"

    # 1. Direct JSON parse
    try:
        obj = json.loads(cleaned)
        if isinstance(obj, dict):
            return obj, None
    except json.JSONDecodeError:
        pass

    # 2. Markdown ```json ... ``` blocks
    for match in _FENCE_RE.finditer(cleaned):
        candidate = match.group(1).strip()
        try:
            obj = json.loads(candidate)
            if isinstance(obj, dict):
                return obj, None
        except json.JSONDecodeError:
            continue

    # 3. Balanced outermost {...} scan (handles leading/trailing prose)
    decoder = json.JSONDecoder()
    for idx, ch in enumerate(cleaned):
        if ch == "{":
            try:
                obj, _ = decoder.raw_decode(cleaned[idx:])
                if isinstance(obj, dict):
                    return obj, None
            except json.JSONDecodeError:
                continue

    return None, "Could not parse a valid JSON object from assistant output"
