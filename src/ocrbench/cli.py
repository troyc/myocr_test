"""Typer CLI entrypoint for ocrbench."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional

import typer
from rich.console import Console
from rich.table import Table

from ocrbench.dataset import validate_dataset
from ocrbench.models import EvalMode, RunnerName
from ocrbench.runners import get_runner

app = typer.Typer(
    name="ocrbench",
    help="Historical OCR and document-reading benchmark across pi, omp, claude, and agy.",
    no_args_is_help=True,
)
console = Console()

FAMILY_TREE_CACHE = Path("/home/dev/repos/family-tree/data/cache")

DEFAULT_SMOKE_MODELS: dict[RunnerName, str | None] = {
    "pi": None,
    "omp": None,
    "claude": "haiku",
    "agy": "gemini-4-hydrogen-low",
}

SMOKE_TASKS: list[dict[str, Any]] = [
    {
        "doc_id": "smoke_01",
        "source_path": FAMILY_TREE_CACHE / "fg-photo-norman-dorothy-plaque.jpg",
        "prompt": (
            "Read the bronze cemetery plaque in this photograph. "
            "Extract the two full names inscribed on the plaque, the surname header, "
            "each person's birth/death years (use null if a year is not inscribed), "
            "and the marriage date if shown (null if not shown)."
        ),
        "json_schema": {
            "type": "object",
            "properties": {
                "surname": {"type": "string"},
                "names": {"type": "array", "items": {"type": "string"}},
                "years": {"type": "array", "items": {"type": "string"}},
                "marriage_date": {"type": ["string", "null"]},
            },
            "required": ["surname", "names", "years", "marriage_date"],
            "additionalProperties": False,
        },
    },
    {
        "doc_id": "smoke_02",
        "source_path": FAMILY_TREE_CACHE / "fs-1935-death-lockie-simmons.jpg",
        "prompt": (
            "Read this Tennessee Certificate of Death. "
            "Extract the deceased person's full name, date of death (YYYY-MM-DD), "
            "county/city of death, father's name, and mother's maiden name."
        ),
        "json_schema": {
            "type": "object",
            "properties": {
                "deceased_name": {"type": "string"},
                "date_of_death": {"type": "string"},
                "place_of_death": {"type": "string"},
                "father_name": {"type": "string"},
                "mother_name": {"type": "string"},
            },
            "required": [
                "deceased_name",
                "date_of_death",
                "place_of_death",
                "father_name",
                "mother_name",
            ],
            "additionalProperties": False,
        },
    },
]


@app.command()
def smoke(
    runner: RunnerName = typer.Option(..., "--runner", "-r", help="Agent CLI: pi, omp, claude, or agy"),
    model: Optional[str] = typer.Option(
        None,
        "--model",
        "-m",
        help="Model identifier passed to the runner CLI (defaults to CLI configured model for pi/omp, haiku for claude, gemini-4-hydrogen-low for agy)",
    ),
    effort: Optional[str] = typer.Option(None, "--effort", "-e", help="Thinking/effort level"),
    mode: EvalMode = typer.Option("vision-only", "--mode", help="vision-only or agentic"),
    timeout: Optional[int] = typer.Option(
        None,
        "--timeout",
        help="Per-document timeout in seconds (defaults to 120 for vision-only, 300 for agentic)",
    ),
    limit: int = typer.Option(2, "--limit", min=1, max=2, help="Number of smoke documents to run (1 or 2)"),
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Print full parsed JSON and errors"),
) -> None:
    """Run a 1–2 document end-to-end smoke test against a runner CLI and model."""
    effective_timeout = timeout if timeout is not None else (120 if mode == "vision-only" else 300)
    effective_model = model if model is not None else DEFAULT_SMOKE_MODELS[runner]
    adapter = get_runner(runner)
    tasks = SMOKE_TASKS[:limit]

    results = []
    failures = 0
    for item in tasks:
        src: Path = item["source_path"]
        if not src.exists():
            console.print(f"[red]Missing smoke image: {src}[/red]")
            raise typer.Exit(code=2)

        res = adapter.run_item(
            doc_id=item["doc_id"],
            image_path=src,
            task_prompt=item["prompt"],
            json_schema=item["json_schema"],
            model=effective_model,
            effort=effort,
            mode=mode,
            timeout_s=effective_timeout,
        )
        results.append(res)
        if res.exit_code != 0 or not res.parse_ok or res.mode_violation:
            failures += 1

    display_model = effective_model or (results[0].model if results else "default")
    table = Table(title=f"ocrbench smoke — {runner} ({display_model}) [{mode}]")
    table.add_column("doc_id", style="cyan")
    table.add_column("exit")
    table.add_column("parse_ok")
    table.add_column("latency")
    table.add_column("tools")
    table.add_column("violation")
    table.add_column("tokens")
    table.add_column("extracted_preview")

    for res in results:
        preview = (
            json.dumps(res.parsed_json, ensure_ascii=False)
            if res.parsed_json is not None
            else (res.parse_error or res.assistant_text or res.raw_stderr)
        )
        if len(preview) > 90 and not verbose:
            preview = preview[:87] + "..."

        tok = str(res.usage.total_tokens) if res.usage and res.usage.total_tokens is not None else "-"
        table.add_row(
            res.doc_id,
            str(res.exit_code),
            "[green]True[/green]" if res.parse_ok else "[red]False[/red]",
            f"{res.latency_s:.2f}s",
            ", ".join(res.tool_calls) if res.tool_calls else "-",
            "[red]True[/red]" if res.mode_violation else "False",
            tok,
            preview,
        )

        if verbose:
            console.print(f"\n[bold]{res.doc_id}[/bold] command: {' '.join(res.command[:-1])} <prompt>")
            if res.parsed_json is not None:
                console.print_json(data=res.parsed_json)
            else:
                console.print(f"[red]parse_error:[/red] {res.parse_error}")
                console.print(f"[dim]assistant_text:[/dim] {res.assistant_text[:500]}")
                if res.raw_stderr:
                    console.print(f"[dim]stderr:[/dim] {res.raw_stderr[:500]}")

    console.print(table)
    if failures:
        raise typer.Exit(code=1)


@app.command()
def validate(
    root: Path = typer.Option(Path("."), "--root", help="Benchmark repository root directory"),
    require_tasks: bool = typer.Option(
        False,
        "--require-tasks",
        help="Fail if any manifest document is missing a task or ground_truth JSON file",
    ),
) -> None:
    """Validate docs/, manifest.json, tasks/, and ground_truth/ datasets."""
    res = validate_dataset(root, require_tasks=require_tasks)

    table = Table(title="ocrbench dataset validation")
    table.add_column("Metric", style="cyan")
    table.add_column("Breakdown")

    table.add_row("Documents", str(res.total_docs))
    table.add_row("Tasks", str(res.tasks_count))
    table.add_row("Ground truths", str(res.ground_truth_count))
    table.add_row(
        "By difficulty",
        ", ".join(f"{k}: {v}" for k, v in res.by_difficulty.items()) or "-",
    )
    table.add_row(
        "By medium",
        ", ".join(f"{k}: {v}" for k, v in res.by_medium.items()) or "-",
    )
    table.add_row(
        "By archetype",
        ", ".join(f"{k}: {v}" for k, v in res.by_archetype.items()) or "-",
    )
    table.add_row("Warnings", str(len(res.warnings)))
    table.add_row("Errors", f"[red]{len(res.errors)}[/red]" if res.errors else "[green]0[/green]")
    console.print(table)

    for w in res.warnings:
        console.print(f"[yellow]warning:[/yellow] {w}")
    for err in res.errors:
        console.print(f"[red]error:[/red] {err}")

    if res.errors:
        raise typer.Exit(code=1)


@app.command()
def run() -> None:
    """Run the 40-document benchmark (Phase 4)."""
    console.print("[yellow]run is scheduled for Phase 4.[/yellow]")
    raise typer.Exit(code=0)


@app.command()
def score() -> None:
    """Re-score an existing benchmark run offline (Phase 4)."""
    console.print("[yellow]score is scheduled for Phase 4.[/yellow]")
    raise typer.Exit(code=0)


@app.command()
def report() -> None:
    """Print detailed report for a benchmark run (Phase 4)."""
    console.print("[yellow]report is scheduled for Phase 4.[/yellow]")
    raise typer.Exit(code=0)


@app.command()
def compare() -> None:
    """Compare multiple benchmark runs side-by-side (Phase 4)."""
    console.print("[yellow]compare is scheduled for Phase 4.[/yellow]")
    raise typer.Exit(code=0)
