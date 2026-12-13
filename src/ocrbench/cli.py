"""Typer CLI entrypoint for ocrbench."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional

import typer
from rich.console import Console
from rich.table import Table

from ocrbench.dataset import validate_dataset
from ocrbench.engine import (
    discover_runs,
    execute_benchmark,
    load_summary,
    rescore_run,
    resolve_run_dir,
)
from ocrbench.models import Difficulty, EvalMode, RunnerName
from ocrbench.report import (
    format_comparison_markdown,
    format_run_markdown,
    render_comparison,
    render_run_report,
    write_comparison_csv,
)
from ocrbench.runners import get_runner

app = typer.Typer(
    name="ocrbench",
    help="Historical OCR and document-reading benchmark across pi, omp, claude, and agy.",
    no_args_is_help=True,
)
console = Console()

FAMILY_TREE_CACHE = Path("/home/dev/repos/family-tree/data/cache")

DEFAULT_MODELS: dict[RunnerName, str | None] = {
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
    effective_model = model if model is not None else DEFAULT_MODELS[runner]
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
def run(
    runner: RunnerName = typer.Option(..., "--runner", "-r", help="Agent CLI: pi, omp, claude, or agy"),
    model: Optional[str] = typer.Option(
        None,
        "--model",
        "-m",
        help="Model identifier (defaults to CLI configured model for pi/omp, haiku for claude, gemini-4-hydrogen-low for agy)",
    ),
    effort: Optional[str] = typer.Option(None, "--effort", "-e", help="Thinking/effort level"),
    mode: EvalMode = typer.Option("vision-only", "--mode", help="vision-only or agentic"),
    workers: int = typer.Option(4, "--workers", "-w", min=1, help="Concurrent evaluation workers"),
    timeout: Optional[int] = typer.Option(
        None,
        "--timeout",
        help="Per-document timeout in seconds (defaults to 120 for vision-only, 300 for agentic)",
    ),
    retries: int = typer.Option(1, "--retries", min=0, help="Retries on failed/unparseable items"),
    run_id: Optional[str] = typer.Option(None, "--run-id", help="Custom run directory ID under results/"),
    resume: Optional[str] = typer.Option(None, "--resume", help="Resume an existing run_id under results/"),
    difficulty: Optional[list[str]] = typer.Option(
        None, "--difficulty", "-d", help="Filter by difficulty tier: easy, medium, hard, extreme (repeatable)"
    ),
    docs: Optional[str] = typer.Option(None, "--docs", help="Comma-separated doc_ids (e.g. doc_01,doc_05)"),
    limit: Optional[int] = typer.Option(None, "--limit", min=1, help="Maximum number of docs to run"),
    root: Path = typer.Option(Path("."), "--root", help="Benchmark repository root directory"),
) -> None:
    """Run the 40-document OCR benchmark and write scored results."""
    valid_diffs: set[str] = {"easy", "medium", "hard", "extreme"}
    typed_diffs: list[Difficulty] | None = None
    if difficulty:
        bad = [d for d in difficulty if d not in valid_diffs]
        if bad:
            raise typer.BadParameter(f"Invalid difficulty: {', '.join(bad)}")
        typed_diffs = difficulty  # type: ignore[assignment]

    effective_timeout = timeout if timeout is not None else (120 if mode == "vision-only" else 300)
    effective_model = model if model is not None else DEFAULT_MODELS[runner]
    doc_list = [d.strip() for d in docs.split(",") if d.strip()] if docs else None

    run_dir, summary = execute_benchmark(
        root_dir=root,
        runner_name=runner,
        model=effective_model,
        effort=effort,
        mode=mode,
        workers=workers,
        timeout_s=effective_timeout,
        retries=retries,
        run_id=run_id,
        resume_run_id=resume,
        difficulties=typed_diffs,
        doc_ids=doc_list,
        limit=limit,
        console=console,
    )
    console.print(f"[green]Saved run to:[/green] {run_dir}")
    render_run_report(summary, console, show_items=False)


@app.command()
def score(
    run_id: str = typer.Argument(..., help="Run ID under results/ or path to a run directory"),
    root: Path = typer.Option(Path("."), "--root", help="Benchmark repository root directory"),
    show_items: bool = typer.Option(False, "--show-items", help="Show per-document scores"),
) -> None:
    """Re-score an existing benchmark run offline against ground_truth/."""
    run_dir = resolve_run_dir(root, run_id)
    summary = rescore_run(root, run_dir)
    console.print(f"[green]Re-scored:[/green] {run_dir / 'summary.json'}")
    render_run_report(summary, console, show_items=show_items)


@app.command()
def report(
    run_id: str = typer.Argument(..., help="Run ID under results/ or path to a run directory"),
    root: Path = typer.Option(Path("."), "--root", help="Benchmark repository root directory"),
    show_items: bool = typer.Option(False, "--show-items", help="Include per-document breakdown"),
    out: Optional[Path] = typer.Option(None, "--out", help="Write Markdown report to this file"),
) -> None:
    """Print detailed report for a benchmark run."""
    run_dir = resolve_run_dir(root, run_id)
    summary = load_summary(run_dir)
    render_run_report(summary, console, show_items=show_items)
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(format_run_markdown(summary, show_items=show_items), encoding="utf-8")
        console.print(f"[green]Wrote Markdown report:[/green] {out}")


@app.command()
def compare(
    run_ids: list[str] = typer.Argument(..., help="Two or more (or 1+) run IDs or directories to compare"),
    root: Path = typer.Option(Path("."), "--root", help="Benchmark repository root directory"),
    out: Optional[Path] = typer.Option(None, "--out", help="Write Markdown leaderboard to this file"),
    csv_out: Optional[Path] = typer.Option(None, "--csv", help="Write CSV leaderboard to this file"),
) -> None:
    """Compare benchmark runs side-by-side."""
    summaries = [load_summary(resolve_run_dir(root, rid)) for rid in run_ids]
    render_comparison(summaries, console)
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(format_comparison_markdown(summaries), encoding="utf-8")
        console.print(f"[green]Wrote Markdown leaderboard:[/green] {out}")
    if csv_out is not None:
        write_comparison_csv(summaries, csv_out)
        console.print(f"[green]Wrote CSV leaderboard:[/green] {csv_out}")


@app.command()
def leaderboard(
    root: Path = typer.Option(Path("."), "--root", help="Benchmark repository root directory"),
    out: Path = typer.Option(
        Path("results/leaderboard.md"), "--out", help="Write Markdown leaderboard to this file"
    ),
    csv_out: Optional[Path] = typer.Option(None, "--csv", help="Also write a CSV leaderboard"),
) -> None:
    """Leaderboard of every scored run under results/ (no run IDs needed)."""
    scored, unscored = discover_runs(root)
    if not scored:
        console.print(f"[yellow]No scored runs found under {root / 'results'}[/yellow]")
        raise typer.Exit(1)
    summaries = [load_summary(d) for d in scored]
    render_comparison(summaries, console)
    if unscored:
        names = ", ".join(d.name for d in unscored)
        console.print(
            f"[yellow]Skipped {len(unscored)} run(s) with no summary.json "
            f"(unfinished, or run `ocrbench score <run_id>`):[/yellow] {names}"
        )
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(format_comparison_markdown(summaries), encoding="utf-8")
    console.print(f"[green]Wrote Markdown leaderboard:[/green] {out}")
    if csv_out is not None:
        write_comparison_csv(summaries, csv_out)
        console.print(f"[green]Wrote CSV leaderboard:[/green] {csv_out}")
