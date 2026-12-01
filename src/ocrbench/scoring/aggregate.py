"""Item-level dispatch and run-level aggregation."""

from __future__ import annotations

from collections import defaultdict
from statistics import median

from ocrbench.models import (
    DocManifest,
    DocManifestEntry,
    GroundTruthSpec,
    GroupMetric,
    ItemScore,
    RunMeta,
    RunResult,
    RunSummary,
)
from ocrbench.scoring.fields import score_field_extraction, score_verification_negative
from ocrbench.scoring.table import score_record_list
from ocrbench.scoring.transcription import score_transcription


def score_item(
    result: RunResult,
    gt: GroundTruthSpec,
    meta: DocManifestEntry,
) -> ItemScore:
    """Score a single RunResult against its verified GroundTruthSpec."""
    pred = result.parsed_json if (result.parse_ok and result.parsed_json is not None) else None

    if meta.archetype == "field_extraction":
        scored = score_field_extraction(pred, gt, meta)
    elif meta.archetype == "verification_negative":
        scored = score_verification_negative(pred, gt, meta)
    elif meta.archetype == "table_household":
        scored = score_record_list(pred, gt, meta, list_key="rows")
    elif meta.archetype == "needle_search":
        scored = score_record_list(pred, gt, meta, list_key="entries")
    elif meta.archetype == "transcription":
        scored = score_transcription(pred, gt, meta)
    else:
        raise ValueError(f"Unsupported archetype: {meta.archetype}")

    scored.mode_violation = result.mode_violation
    if not result.parse_ok:
        scored.parse_ok = False
    return scored


def _group_metrics(items: list[ItemScore], key_fn) -> dict[str, GroupMetric]:
    buckets: dict[str, list[ItemScore]] = defaultdict(list)
    for item in items:
        buckets[key_fn(item)].append(item)
    out: dict[str, GroupMetric] = {}
    for k, group in sorted(buckets.items()):
        out[k] = GroupMetric(
            count=len(group),
            mean_score=round(100.0 * sum(i.score for i in group) / len(group), 2),
            parse_rate=round(100.0 * sum(1 for i in group if i.parse_ok) / len(group), 2),
        )
    return out


def aggregate_run(
    meta: RunMeta,
    manifest: DocManifest,
    results: dict[str, RunResult],
    gts: dict[str, GroundTruthSpec],
) -> RunSummary:
    """Score all docs in meta.doc_ids and compute RunSummary."""
    entries_by_id = {d.doc_id: d for d in manifest.documents}
    item_scores: dict[str, ItemScore] = {}
    latencies: list[float] = []
    tokens_list: list[int] = []
    costs_list: list[float] = []
    violations = 0

    for doc_id in meta.doc_ids:
        entry = entries_by_id[doc_id]
        gt = gts[doc_id]
        res = results.get(doc_id)
        if res is None:
            scored = ItemScore(
                doc_id=doc_id,
                archetype=entry.archetype,
                difficulty=entry.difficulty,
                medium=entry.medium,
                score=0.0,
                parse_ok=False,
                details={"error": "Missing result"},
            )
        else:
            scored = score_item(res, gt, entry)
            latencies.append(res.latency_s)
            if res.mode_violation:
                violations += 1
            if res.usage:
                if res.usage.total_tokens is not None:
                    tokens_list.append(res.usage.total_tokens)
                if res.usage.cost_usd is not None:
                    costs_list.append(res.usage.cost_usd)
        item_scores[doc_id] = scored

    all_items = list(item_scores.values())
    n = len(all_items)
    parse_ok_count = sum(1 for i in all_items if i.parse_ok)
    overall = round(100.0 * sum(i.score for i in all_items) / n, 2) if n else 0.0
    parse_rate = round(100.0 * parse_ok_count / n, 2) if n else 0.0

    hw = [i for i in all_items if i.medium == "handwritten"]
    pr = [i for i in all_items if i.medium in ("printed", "photographic")]
    hw_score = round(100.0 * sum(i.score for i in hw) / len(hw), 2) if hw else None
    pr_score = round(100.0 * sum(i.score for i in pr) / len(pr), 2) if pr else None

    mean_lat = round(sum(latencies) / len(latencies), 2) if latencies else 0.0
    med_lat = round(median(latencies), 2) if latencies else 0.0
    tot_lat = round(sum(latencies), 2)

    return RunSummary(
        run_id=meta.run_id,
        runner=meta.runner,
        model=meta.model,
        effort=meta.effort,
        mode=meta.mode,
        total_items=n,
        completed_items=len(results),
        parse_ok_count=parse_ok_count,
        parse_rate=parse_rate,
        mode_violation_count=violations,
        overall_score=overall,
        handwritten_score=hw_score,
        printed_photo_score=pr_score,
        mean_latency_s=mean_lat,
        median_latency_s=med_lat,
        total_latency_s=tot_lat,
        total_tokens=sum(tokens_list) if tokens_list else None,
        total_cost_usd=round(sum(costs_list), 6) if costs_list else None,
        by_difficulty=_group_metrics(all_items, lambda i: i.difficulty),
        by_medium=_group_metrics(all_items, lambda i: i.medium),
        by_archetype=_group_metrics(all_items, lambda i: i.archetype),
        items=item_scores,
    )
