"""Rich terminal tables and Markdown/CSV leaderboard exporters."""

from __future__ import annotations

import csv
from datetime import datetime
from pathlib import Path

from rich import box
from rich.console import Console
from rich.table import Table

from ocrbench.models import RunSummary

_DIFF_ORDER = ["easy", "medium", "hard", "extreme"]
_MEDIUM_ORDER = ["handwritten", "printed", "photographic"]
_ARCH_ORDER = [
    "field_extraction",
    "table_household",
    "needle_search",
    "transcription",
    "verification_negative",
]


def _fmt_pct(v: float | None) -> str:
    return f"{v:.1f}%" if v is not None else "-"


def _ordered_keys(d: dict, preferred: list[str]) -> list[str]:
    seen = [k for k in preferred if k in d]
    rest = [k for k in sorted(d) if k not in seen]
    return seen + rest


def render_run_report(
    summary: RunSummary,
    console: Console,
    *,
    show_items: bool = False,
) -> None:
    """Print detailed Rich scorecards for a single benchmark run."""
    overview = Table(title=f"ocrbench report — {summary.run_id}")
    overview.add_column("Metric", style="cyan")
    overview.add_column("Value")

    overview.add_row("Runner / Model", f"{summary.runner} / {summary.model}")
    overview.add_row("Mode / Effort", f"{summary.mode} / {summary.effort or 'default'}")
    overview.add_row(
        "Items / Parse Rate",
        f"{summary.parse_ok_count}/{summary.total_items} ({summary.parse_rate:.1f}%)",
    )
    overview.add_row("Mode Violations", str(summary.mode_violation_count))
    overview.add_row("Overall Score", f"[bold]{summary.overall_score:.2f}[/bold]")
    overview.add_row("Handwritten Score", _fmt_pct(summary.handwritten_score))
    overview.add_row("Printed / Photo Score", _fmt_pct(summary.printed_photo_score))
    overview.add_row(
        "Latency (mean / median / total)",
        f"{summary.mean_latency_s:.2f}s / {summary.median_latency_s:.2f}s / {summary.total_latency_s:.1f}s",
    )
    overview.add_row(
        "Tokens / Cost",
        f"{summary.total_tokens if summary.total_tokens is not None else '-'} / "
        + (f"${summary.total_cost_usd:.4f}" if summary.total_cost_usd is not None else "-"),
    )
    console.print(overview)

    breakdown = Table(title="Breakdown by Difficulty, Medium, and Archetype")
    breakdown.add_column("Group Type", style="cyan")
    breakdown.add_column("Bucket")
    breakdown.add_column("Count", justify="right")
    breakdown.add_column("Mean Score", justify="right")
    breakdown.add_column("Parse Rate", justify="right")

    for label, group_map, order in (
        ("difficulty", summary.by_difficulty, _DIFF_ORDER),
        ("medium", summary.by_medium, _MEDIUM_ORDER),
        ("archetype", summary.by_archetype, _ARCH_ORDER),
    ):
        for key in _ordered_keys(group_map, order):
            gm = group_map[key]
            breakdown.add_row(
                label,
                key,
                str(gm.count),
                f"{gm.mean_score:.2f}",
                f"{gm.parse_rate:.1f}%",
            )
    console.print(breakdown)

    if show_items:
        items_tbl = Table(title="Per-Document Scores (lowest first)")
        items_tbl.add_column("doc_id", style="cyan")
        items_tbl.add_column("difficulty")
        items_tbl.add_column("medium")
        items_tbl.add_column("archetype")
        items_tbl.add_column("parse_ok")
        items_tbl.add_column("score", justify="right")
        items_tbl.add_column("submetrics")

        for item in sorted(summary.items.values(), key=lambda x: (x.score, x.doc_id)):
            subs = ", ".join(f"{k}={v:.3f}" for k, v in item.submetrics.items())
            items_tbl.add_row(
                item.doc_id,
                item.difficulty,
                item.medium,
                item.archetype,
                "True" if item.parse_ok else "[red]False[/red]",
                f"{item.score * 100:.1f}",
                subs,
            )
        console.print(items_tbl)


def format_run_markdown(summary: RunSummary, *, show_items: bool = False) -> str:
    """Format a single RunSummary as GitHub-flavored Markdown."""
    lines = [
        f"# ocrbench Report: `{summary.run_id}`",
        "",
        f"- **Runner / Model**: `{summary.runner}` / `{summary.model}`",
        f"- **Mode / Effort**: `{summary.mode}` / `{summary.effort or 'default'}`",
        f"- **Overall Score**: **{summary.overall_score:.2f}**",
        f"- **Handwritten**: {_fmt_pct(summary.handwritten_score)} | **Printed/Photo**: {_fmt_pct(summary.printed_photo_score)}",
        f"- **Parse Rate**: {summary.parse_ok_count}/{summary.total_items} ({summary.parse_rate:.1f}%)",
        f"- **Mode Violations**: {summary.mode_violation_count}",
        f"- **Latency (mean / median / total)**: {summary.mean_latency_s:.2f}s / {summary.median_latency_s:.2f}s / {summary.total_latency_s:.1f}s",
        "",
        "## Breakdown",
        "",
        "| Group | Bucket | Count | Mean Score | Parse Rate |",
        "|---|---|---:|---:|---:|",
    ]
    for label, group_map, order in (
        ("difficulty", summary.by_difficulty, _DIFF_ORDER),
        ("medium", summary.by_medium, _MEDIUM_ORDER),
        ("archetype", summary.by_archetype, _ARCH_ORDER),
    ):
        for key in _ordered_keys(group_map, order):
            gm = group_map[key]
            lines.append(
                f"| {label} | {key} | {gm.count} | {gm.mean_score:.2f} | {gm.parse_rate:.1f}% |"
            )

    if show_items:
        lines.extend(
            [
                "",
                "## Per-Document Scores",
                "",
                "| doc_id | difficulty | medium | archetype | parse_ok | score |",
                "|---|---|---|---|---|---:|",
            ]
        )
        for item in sorted(summary.items.values(), key=lambda x: (x.score, x.doc_id)):
            lines.append(
                f"| {item.doc_id} | {item.difficulty} | {item.medium} | {item.archetype} | "
                f"{item.parse_ok} | {item.score * 100:.1f} |"
            )
    lines.append("")
    return "\n".join(lines)


def _model_label(s: RunSummary) -> str:
    return f"{s.runner} · {s.model}" + (f" · {s.effort}" if s.effort else "")


def _diff(s: RunSummary, k: str) -> str:
    return f"{s.by_difficulty[k].mean_score:.1f}" if k in s.by_difficulty else "-"


def _opt(v: float | None) -> str:
    return f"{v:.1f}" if v is not None else "-"


def _ranked(summaries: list[RunSummary]) -> list[RunSummary]:
    return sorted(summaries, key=lambda x: x.overall_score, reverse=True)


_WIDE_LEADERBOARD_MIN_COLS = 140


def render_comparison(summaries: list[RunSummary], console: Console) -> None:
    """Print a side-by-side Rich leaderboard comparing multiple benchmark runs.

    Terminals narrower than _WIDE_LEADERBOARD_MIN_COLS get a compact layout:
    run ID and model stacked in one cell, per-difficulty columns left to the
    Markdown/CSV exports.
    """
    wide = console.width >= _WIDE_LEADERBOARD_MIN_COLS
    tbl = Table(title="ocrbench Leaderboard", box=box.SIMPLE_HEAVY, padding=(0, 1))
    tbl.add_column("#", justify="right", no_wrap=True)
    if wide:
        tbl.add_column("Run ID", style="cyan", overflow="fold")
        tbl.add_column("Runner · Model · Effort", overflow="fold")
        tbl.add_column("Mode", overflow="fold")
    else:
        tbl.add_column("Run / Model / Mode", overflow="fold")
    num_cols = ["Docs", "Overall", "Hand", "Print"]
    if wide:
        num_cols += ["Easy", "Med", "Hard", "Extr"]
    num_cols += ["Parse", "Lat"]
    for name in num_cols:
        tbl.add_column(name, justify="right", no_wrap=True, style="bold" if name == "Overall" else None)

    for rank, s in enumerate(_ranked(summaries), start=1):
        if wide:
            label = [s.run_id, _model_label(s), s.mode]
        else:
            label = [f"[cyan]{s.run_id}[/cyan]\n{_model_label(s)}\n[dim]{s.mode}[/dim]"]
        nums = [
            str(s.total_items),
            f"{s.overall_score:.2f}",
            _opt(s.handwritten_score),
            _opt(s.printed_photo_score),
        ]
        if wide:
            nums += [_diff(s, k) for k in _DIFF_ORDER]
        nums += [f"{s.parse_rate:.0f}%", f"{s.mean_latency_s:.1f}s"]
        tbl.add_row(str(rank), *label, *nums)
        if not wide:
            tbl.add_section()
    console.print(tbl)
    legend = (
        "Hand = handwritten, Print = printed + photographic, Parse = valid JSON rate, "
        "Lat = mean latency per doc. Runs with fewer Docs used filters and are not directly comparable."
    )
    if not wide:
        legend += (
            f" Easy/Medium/Hard/Extreme columns show at {_WIDE_LEADERBOARD_MIN_COLS}+ columns "
            "and in the Markdown/CSV export."
        )
    console.print(f"[dim]{legend}[/dim]")


def format_comparison_markdown(summaries: list[RunSummary]) -> str:
    """Format a multi-run comparison leaderboard as Markdown."""
    lines = [
        "# ocrbench Leaderboard",
        "",
        f"_Generated {datetime.now().strftime('%Y-%m-%d %H:%M')} from {len(summaries)} run(s). "
        "Runs with fewer than the full set of docs used filters and are not directly comparable._",
        "",
        "| # | Run ID | Runner | Model | Effort | Mode | Docs | Overall | Handwritten | Printed/Photo "
        "| Easy | Medium | Hard | Extreme | Parse% | Mean Latency |",
        "|---:|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for rank, s in enumerate(_ranked(summaries), start=1):
        lines.append(
            f"| {rank} | `{s.run_id}` | {s.runner} | {s.model} | {s.effort or 'default'} | {s.mode} | "
            f"{s.total_items} | **{s.overall_score:.2f}** | {_opt(s.handwritten_score)} | "
            f"{_opt(s.printed_photo_score)} | {_diff(s, 'easy')} | {_diff(s, 'medium')} | "
            f"{_diff(s, 'hard')} | {_diff(s, 'extreme')} | {s.parse_rate:.1f}% | {s.mean_latency_s:.1f}s |"
        )
    lines.append("")
    return "\n".join(lines)


def write_comparison_csv(summaries: list[RunSummary], path: Path) -> None:
    """Write a multi-run leaderboard comparison to CSV."""
    fieldnames = [
        "run_id",
        "runner",
        "model",
        "effort",
        "mode",
        "total_items",
        "parse_ok_count",
        "parse_rate",
        "mode_violation_count",
        "overall_score",
        "handwritten_score",
        "printed_photo_score",
        "easy",
        "medium",
        "hard",
        "extreme",
        "mean_latency_s",
        "median_latency_s",
        "total_latency_s",
        "total_tokens",
        "total_cost_usd",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for s in sorted(summaries, key=lambda x: x.overall_score, reverse=True):
            writer.writerow(
                {
                    "run_id": s.run_id,
                    "runner": s.runner,
                    "model": s.model,
                    "effort": s.effort or "",
                    "mode": s.mode,
                    "total_items": s.total_items,
                    "parse_ok_count": s.parse_ok_count,
                    "parse_rate": s.parse_rate,
                    "mode_violation_count": s.mode_violation_count,
                    "overall_score": s.overall_score,
                    "handwritten_score": s.handwritten_score if s.handwritten_score is not None else "",
                    "printed_photo_score": s.printed_photo_score if s.printed_photo_score is not None else "",
                    "easy": s.by_difficulty["easy"].mean_score if "easy" in s.by_difficulty else "",
                    "medium": s.by_difficulty["medium"].mean_score if "medium" in s.by_difficulty else "",
                    "hard": s.by_difficulty["hard"].mean_score if "hard" in s.by_difficulty else "",
                    "extreme": s.by_difficulty["extreme"].mean_score if "extreme" in s.by_difficulty else "",
                    "mean_latency_s": s.mean_latency_s,
                    "median_latency_s": s.median_latency_s,
                    "total_latency_s": s.total_latency_s,
                    "total_tokens": s.total_tokens if s.total_tokens is not None else "",
                    "total_cost_usd": s.total_cost_usd if s.total_cost_usd is not None else "",
                }
            )
