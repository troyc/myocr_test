"""Deterministic scoring package for ocrbench."""

from ocrbench.scoring.aggregate import aggregate_run, score_item
from ocrbench.scoring.fields import score_field_extraction, score_verification_negative
from ocrbench.scoring.normalize import expand_abbreviations, normalize_date, normalize_text, values_match
from ocrbench.scoring.table import score_record_list
from ocrbench.scoring.transcription import score_transcription

__all__ = [
    "aggregate_run",
    "expand_abbreviations",
    "normalize_date",
    "normalize_text",
    "score_field_extraction",
    "score_item",
    "score_record_list",
    "score_transcription",
    "score_verification_negative",
    "values_match",
]
