"""Core data models for ocrbench."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

Difficulty = Literal["easy", "medium", "hard", "extreme"]
Medium = Literal["handwritten", "printed", "photographic"]
Archetype = Literal[
    "field_extraction",
    "table_household",
    "needle_search",
    "transcription",
    "verification_negative",
]
EvalMode = Literal["vision-only", "agentic"]
RunnerName = Literal["pi", "omp", "claude", "agy"]


class TaskSpec(BaseModel):
    """Specification for a single benchmark task."""

    doc_id: str
    image_file: str
    difficulty: Difficulty
    medium: Medium
    archetype: Archetype
    prompt: str
    json_schema: dict[str, Any]
    notes: str | None = None


class GroundTruthSpec(BaseModel):
    """Verified reference answer for a benchmark task."""

    doc_id: str
    archetype: Archetype
    expected: dict[str, Any]
    acceptable_variants: dict[str, list[Any]] = Field(default_factory=dict)
    anchors: list[str] = Field(default_factory=list)
    case_sensitive: bool = False
    verified_by: str | None = None
    notes: str | None = None


class UsageStats(BaseModel):
    """Normalized token and cost telemetry from a runner CLI."""

    input_tokens: int | None = None
    output_tokens: int | None = None
    cache_read_tokens: int | None = None
    cache_write_tokens: int | None = None
    thinking_tokens: int | None = None
    total_tokens: int | None = None
    cost_usd: float | None = None


class RunResult(BaseModel):
    """Normalized output of executing one benchmark item through an agent CLI."""

    doc_id: str
    runner: RunnerName
    model: str
    effort: str | None = None
    mode: EvalMode
    exit_code: int
    latency_s: float
    assistant_text: str = ""
    parsed_json: dict[str, Any] | None = None
    parse_ok: bool = False
    parse_error: str | None = None
    tool_calls: list[str] = Field(default_factory=list)
    mode_violation: bool = False
    usage: UsageStats | None = None
    command: list[str] = Field(default_factory=list)
    raw_stdout: str = ""
    raw_stderr: str = ""


class ItemScore(BaseModel):
    """Score record for a single benchmark item (used in Phase 4)."""

    doc_id: str
    score: float
    submetrics: dict[str, float] = Field(default_factory=dict)
    details: dict[str, Any] = Field(default_factory=dict)
