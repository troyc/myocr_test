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


class DocManifestEntry(BaseModel):
    """Single anonymized document entry in docs/manifest.json."""

    doc_id: str
    image_file: str
    difficulty: Difficulty
    medium: Medium
    archetype: Archetype
    format: Literal["JPEG", "PNG"]
    width: int
    height: int
    bytes: int
    sha256: str


class DocManifest(BaseModel):
    """Top-level anonymized document manifest."""

    version: int = 1
    count: int
    documents: list[DocManifestEntry]


class ValidationReport(BaseModel):
    """Summary of dataset integrity and schema checks."""

    total_docs: int = 0
    tasks_count: int = 0
    ground_truth_count: int = 0
    by_difficulty: dict[str, int] = Field(default_factory=dict)
    by_medium: dict[str, int] = Field(default_factory=dict)
    by_archetype: dict[str, int] = Field(default_factory=dict)
    errors: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class ItemScore(BaseModel):
    """Score record for a single benchmark item."""

    doc_id: str
    archetype: Archetype
    difficulty: Difficulty
    medium: Medium
    score: float
    parse_ok: bool = True
    mode_violation: bool = False
    submetrics: dict[str, float] = Field(default_factory=dict)
    details: dict[str, Any] = Field(default_factory=dict)


class RunMeta(BaseModel):
    """Metadata describing a benchmark run."""

    run_id: str
    created_at: str
    runner: RunnerName
    model: str
    effort: str | None = None
    mode: EvalMode
    doc_ids: list[str]
    workers: int = 4
    timeout_s: int = 120
    retries: int = 1


class GroupMetric(BaseModel):
    """Aggregated score and parse rate for a subgroup."""

    count: int
    mean_score: float
    parse_rate: float


class RunSummary(BaseModel):
    """Aggregated scorecard and per-item results for a benchmark run."""

    run_id: str
    runner: RunnerName
    model: str
    effort: str | None = None
    mode: EvalMode
    total_items: int
    completed_items: int
    parse_ok_count: int
    parse_rate: float
    mode_violation_count: int
    overall_score: float
    handwritten_score: float | None = None
    printed_photo_score: float | None = None
    mean_latency_s: float
    median_latency_s: float
    total_latency_s: float
    total_tokens: int | None = None
    total_cost_usd: float | None = None
    by_difficulty: dict[str, GroupMetric] = Field(default_factory=dict)
    by_medium: dict[str, GroupMetric] = Field(default_factory=dict)
    by_archetype: dict[str, GroupMetric] = Field(default_factory=dict)
    items: dict[str, ItemScore] = Field(default_factory=dict)
