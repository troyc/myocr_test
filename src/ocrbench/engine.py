"""Concurrent, resumable benchmark execution and offline rescoring."""

from __future__ import annotations

import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

from rich.console import Console
from rich.progress import BarColumn, MofNCompleteColumn, Progress, SpinnerColumn, TextColumn, TimeElapsedColumn

from ocrbench.dataset import load_manifest
from ocrbench.models import (
    Difficulty,
    DocManifest,
    EvalMode,
    GroundTruthSpec,
    RunMeta,
    RunnerName,
    RunResult,
    RunSummary,
    TaskSpec,
)
from ocrbench.runners import get_runner
from ocrbench.scoring import aggregate_run


def load_tasks_and_gts(
    root_dir: Path,
) -> tuple[DocManifest, dict[str, TaskSpec], dict[str, GroundTruthSpec]]:
    """Load manifest, all TaskSpecs, and all GroundTruthSpecs."""
    manifest = load_manifest(root_dir / "docs")
    tasks: dict[str, TaskSpec] = {}
    gts: dict[str, GroundTruthSpec] = {}
    for entry in manifest.documents:
        tf = root_dir / "tasks" / f"{entry.doc_id}.json"
        gf = root_dir / "ground_truth" / f"{entry.doc_id}.json"
        if not tf.exists() or not gf.exists():
            raise FileNotFoundError(f"Missing task or ground truth for {entry.doc_id}")
        tasks[entry.doc_id] = TaskSpec.model_validate_json(tf.read_text(encoding="utf-8"))
        gts[entry.doc_id] = GroundTruthSpec.model_validate_json(gf.read_text(encoding="utf-8"))
    return manifest, tasks, gts


def resolve_run_dir(root_dir: Path, run_id_or_path: str) -> Path:
    """Resolve a run directory from either a run_id under results/ or a path."""
    candidate = Path(run_id_or_path)
    if candidate.exists() and (candidate / "meta.json").exists():
        return candidate
    under_results = root_dir / "results" / run_id_or_path
    if under_results.exists() and (under_results / "meta.json").exists():
        return under_results
    raise FileNotFoundError(f"Run directory not found for '{run_id_or_path}'")


def discover_runs(root_dir: Path) -> tuple[list[Path], list[Path]]:
    """Find run directories under results/.

    Returns (scored, unscored): runs with a summary.json, and runs that have
    meta.json but no summary.json yet (in progress, or never scored).
    """
    results = root_dir / "results"
    if not results.is_dir():
        return [], []
    scored: list[Path] = []
    unscored: list[Path] = []
    for d in sorted(p for p in results.iterdir() if p.is_dir()):
        if (d / "summary.json").exists():
            scored.append(d)
        elif (d / "meta.json").exists():
            unscored.append(d)
    return scored, unscored


def default_run_id(runner: RunnerName, model: str | None, mode: EvalMode) -> str:
    """Generate a filesystem-safe timestamped run_id."""
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    model_slug = (model or "default").replace("/", "_").replace(":", "_")
    return f"{ts}_{runner}_{model_slug}_{mode}"


def execute_benchmark(
    *,
    root_dir: Path,
    runner_name: RunnerName,
    model: str | None,
    effort: str | None,
    mode: EvalMode,
    workers: int,
    timeout_s: int,
    retries: int,
    run_id: str | None = None,
    resume_run_id: str | None = None,
    difficulties: list[Difficulty] | None = None,
    doc_ids: list[str] | None = None,
    limit: int | None = None,
    console: Console | None = None,
) -> tuple[Path, RunSummary]:
    """Run selected benchmark items concurrently with incremental save and resume."""
    manifest, tasks, gts = load_tasks_and_gts(root_dir)
    entries_by_id = {d.doc_id: d for d in manifest.documents}

    if resume_run_id:
        run_dir = resolve_run_dir(root_dir, resume_run_id)
        meta = RunMeta.model_validate_json((run_dir / "meta.json").read_text(encoding="utf-8"))
        selected_ids = list(meta.doc_ids)
        runner_name = meta.runner
        effective_model = None if meta.model == "default" else meta.model
        effort = meta.effort
        mode = meta.mode
    else:
        selected = list(manifest.documents)
        if difficulties:
            diff_set = set(difficulties)
            selected = [d for d in selected if d.difficulty in diff_set]
        if doc_ids:
            wanted = set(doc_ids)
            missing = sorted(wanted - set(entries_by_id))
            if missing:
                raise ValueError(f"Unknown doc_id(s): {', '.join(missing)}")
            selected = [d for d in selected if d.doc_id in wanted]
        if limit is not None:
            selected = selected[:limit]
        if not selected:
            raise ValueError("No documents selected for benchmark run")
        selected_ids = [d.doc_id for d in selected]
        rid = run_id or default_run_id(runner_name, model, mode)
        run_dir = root_dir / "results" / rid
        run_dir.mkdir(parents=True, exist_ok=True)
        meta = RunMeta(
            run_id=rid,
            created_at=datetime.now(timezone.utc).isoformat(),
            runner=runner_name,
            model=model or "default",
            effort=effort,
            mode=mode,
            doc_ids=selected_ids,
            workers=workers,
            timeout_s=timeout_s,
            retries=retries,
        )
        (run_dir / "meta.json").write_text(meta.model_dump_json(indent=2) + "\n", encoding="utf-8")
        effective_model = model

    items_dir = run_dir / "items"
    items_dir.mkdir(parents=True, exist_ok=True)

    results: dict[str, RunResult] = {}
    pending_ids: list[str] = []
    for doc_id in selected_ids:
        item_file = items_dir / f"{doc_id}.json"
        if resume_run_id and item_file.exists():
            try:
                existing = RunResult.model_validate_json(item_file.read_text(encoding="utf-8"))
                if existing.exit_code == 0 and existing.parse_ok:
                    results[doc_id] = existing
                    continue
            except Exception:
                pass
        pending_ids.append(doc_id)

    adapter = get_runner(runner_name)
    out_console = console or Console()

    def _run_one(doc_id: str) -> RunResult:
        task = tasks[doc_id]
        img_path = root_dir / "docs" / task.image_file
        last_res: RunResult | None = None
        for attempt in range(retries + 1):
            res = adapter.run_item(
                doc_id=doc_id,
                image_path=img_path,
                task_prompt=task.prompt,
                json_schema=task.json_schema,
                model=effective_model,
                effort=effort,
                mode=mode,
                timeout_s=timeout_s,
            )
            last_res = res
            if res.exit_code == 0 and res.parse_ok:
                return res
            if attempt < retries:
                time.sleep(min(2 ** (attempt + 1), 16))
        assert last_res is not None
        return last_res

    if pending_ids:
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            MofNCompleteColumn(),
            TimeElapsedColumn(),
            console=out_console,
        ) as progress:
            prog_task = progress.add_task(
                f"Running {runner_name} ({meta.model}) [{mode}]",
                total=len(pending_ids),
            )
            with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
                future_map = {pool.submit(_run_one, did): did for did in pending_ids}
                for fut in as_completed(future_map):
                    did = future_map[fut]
                    res = fut.result()
                    results[did] = res
                    (items_dir / f"{did}.json").write_text(
                        res.model_dump_json(indent=2) + "\n",
                        encoding="utf-8",
                    )
                    progress.advance(prog_task)

    # Update meta.model if CLI resolved a concrete default model name
    if meta.model == "default":
        for res in results.values():
            if res.model and res.model != "default":
                meta.model = res.model
                (run_dir / "meta.json").write_text(
                    meta.model_dump_json(indent=2) + "\n",
                    encoding="utf-8",
                )
                break

    summary = aggregate_run(meta, manifest, results, gts)
    (run_dir / "summary.json").write_text(summary.model_dump_json(indent=2) + "\n", encoding="utf-8")
    return run_dir, summary


def rescore_run(root_dir: Path, run_dir: Path) -> RunSummary:
    """Reload items/*.json and recompute summary.json offline against current ground_truth/."""
    manifest, _, gts = load_tasks_and_gts(root_dir)
    meta = RunMeta.model_validate_json((run_dir / "meta.json").read_text(encoding="utf-8"))
    items_dir = run_dir / "items"
    results: dict[str, RunResult] = {}
    for doc_id in meta.doc_ids:
        p = items_dir / f"{doc_id}.json"
        if p.exists():
            results[doc_id] = RunResult.model_validate_json(p.read_text(encoding="utf-8"))

    summary = aggregate_run(meta, manifest, results, gts)
    (run_dir / "summary.json").write_text(summary.model_dump_json(indent=2) + "\n", encoding="utf-8")
    return summary


def load_summary(run_dir: Path) -> RunSummary:
    """Load summary.json from a run directory."""
    p = run_dir / "summary.json"
    if not p.exists():
        raise FileNotFoundError(f"summary.json not found in {run_dir}")
    return RunSummary.model_validate_json(p.read_text(encoding="utf-8"))
