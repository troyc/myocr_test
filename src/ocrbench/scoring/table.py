"""Optimal row alignment and cell-level F1 scoring for table_household & needle_search."""

from __future__ import annotations

from typing import Any

from ocrbench.models import DocManifestEntry, GroundTruthSpec, ItemScore
from ocrbench.scoring.normalize import values_match


def _hungarian_max_weight(weights: list[list[float]]) -> list[tuple[int, int]]:
    """Solve rectangular maximum-weight bipartite matching via Jonker-Volgenant/Kuhn-Munkres."""
    n_rows = len(weights)
    n_cols = len(weights[0]) if n_rows else 0
    if n_rows == 0 or n_cols == 0:
        return []

    transposed = False
    if n_rows > n_cols:
        weights = [[weights[r][c] for r in range(n_rows)] for c in range(n_cols)]
        n_rows, n_cols = n_cols, n_rows
        transposed = True

    max_w = max(max(row) for row in weights) if weights else 0.0
    cost = [[max_w - w for w in row] for row in weights]

    u = [0.0] * (n_rows + 1)
    v = [0.0] * (n_cols + 1)
    p = [0] * (n_cols + 1)
    way = [0] * (n_cols + 1)

    for i in range(1, n_rows + 1):
        p[0] = i
        j0 = 0
        minv = [float("inf")] * (n_cols + 1)
        used = [False] * (n_cols + 1)
        while True:
            used[j0] = True
            i0 = p[j0]
            delta = float("inf")
            j1 = 0
            for j in range(1, n_cols + 1):
                if not used[j]:
                    cur = cost[i0 - 1][j - 1] - u[i0] - v[j]
                    if cur < minv[j]:
                        minv[j] = cur
                        way[j] = j0
                    if minv[j] < delta:
                        delta = minv[j]
                        j1 = j
            for j in range(n_cols + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break

    pairs: list[tuple[int, int]] = []
    for j in range(1, n_cols + 1):
        if p[j] != 0:
            r_idx, c_idx = p[j] - 1, j - 1
            if transposed:
                pairs.append((c_idx, r_idx))
            else:
                pairs.append((r_idx, c_idx))
    pairs.sort()
    return pairs


def _row_similarity(
    pred_row: dict[str, Any],
    gt_row: dict[str, Any],
    gt_idx: int,
    list_key: str,
    pk: str,
    acceptable_variants: dict[str, list[Any]],
    case_sensitive: bool,
) -> float:
    cols = list(gt_row.keys())
    if not cols:
        return 0.0
    _, pk_sim = values_match(
        pred_row.get(pk),
        gt_row.get(pk),
        acceptable_variants.get(f"{list_key}[{gt_idx}].{pk}"),
        case_sensitive=case_sensitive,
    )
    other_cols = [c for c in cols if c != pk]
    if not other_cols:
        return pk_sim
    other_sims = []
    for col in other_cols:
        if col in pred_row:
            _, sim = values_match(
                pred_row.get(col),
                gt_row.get(col),
                acceptable_variants.get(f"{list_key}[{gt_idx}].{col}"),
                case_sensitive=case_sensitive,
            )
        else:
            sim = 0.0
        other_sims.append(sim)
    other_avg = sum(other_sims) / len(other_sims)
    return 0.65 * pk_sim + 0.35 * other_avg


def score_record_list(
    pred: dict[str, Any] | None,
    gt: GroundTruthSpec,
    meta: DocManifestEntry,
    *,
    list_key: str,
) -> ItemScore:
    """Score table_household ('rows') or needle_search ('entries') via optimal row alignment & cell F1."""
    gt_rows: list[dict[str, Any]] = list(gt.expected.get(list_key) or [])
    if not gt_rows:
        raise ValueError(f"{gt.doc_id}: expected.{list_key} cannot be empty")

    if pred is None:
        return ItemScore(
            doc_id=meta.doc_id,
            archetype=meta.archetype,
            difficulty=meta.difficulty,
            medium=meta.medium,
            score=0.0,
            parse_ok=False,
            submetrics={"cell_precision": 0.0, "cell_recall": 0.0, "cell_f1": 0.0},
            details={"error": "No parsed JSON"},
        )

    raw_pred_rows = pred.get(list_key)
    pred_rows: list[dict[str, Any]] = (
        [r for r in raw_pred_rows if isinstance(r, dict)]
        if isinstance(raw_pred_rows, list)
        else []
    )

    cols = list(gt_rows[0].keys())
    pk = "name" if "name" in cols else ("item" if "item" in cols else cols[0])

    total_gt_cells = sum(len(r) for r in gt_rows)
    total_pred_cells = sum(len(cols) for _ in pred_rows)

    if not pred_rows:
        return ItemScore(
            doc_id=meta.doc_id,
            archetype=meta.archetype,
            difficulty=meta.difficulty,
            medium=meta.medium,
            score=0.0,
            parse_ok=True,
            submetrics={
                "cell_precision": 0.0,
                "cell_recall": 0.0,
                "cell_f1": 0.0,
                "row_recall": 0.0,
            },
            details={"gt_rows": len(gt_rows), "pred_rows": 0, "matched_cells": 0},
        )

    weights = [
        [
            _row_similarity(
                pred_rows[p_i],
                gt_rows[g_i],
                g_i,
                list_key,
                pk,
                gt.acceptable_variants,
                gt.case_sensitive,
            )
            for p_i in range(len(pred_rows))
        ]
        for g_i in range(len(gt_rows))
    ]
    assignments = _hungarian_max_weight(weights)

    matched_cells = 0
    matched_rows = 0
    row_details: list[dict[str, Any]] = []

    for g_i, p_i in assignments:
        gt_r = gt_rows[g_i]
        pred_r = pred_rows[p_i]
        row_matches = 0
        mismatches: dict[str, Any] = {}
        for col, exp_val in gt_r.items():
            has_col = col in pred_r
            pred_val = pred_r.get(col)
            ok, _ = (
                values_match(
                    pred_val,
                    exp_val,
                    gt.acceptable_variants.get(f"{list_key}[{g_i}].{col}"),
                    case_sensitive=gt.case_sensitive,
                )
                if has_col
                else (False, 0.0)
            )
            if ok:
                row_matches += 1
            else:
                mismatches[col] = {"expected": exp_val, "predicted": pred_val if has_col else "<missing>"}
        if row_matches > 0:
            matched_rows += 1
        matched_cells += row_matches
        row_details.append(
            {
                "gt_index": g_i,
                "pred_index": p_i,
                "pk_expected": gt_r.get(pk),
                "pk_predicted": pred_r.get(pk),
                "matched_cells": row_matches,
                "total_cells": len(gt_r),
                "mismatches": mismatches,
            }
        )

    precision = matched_cells / total_pred_cells if total_pred_cells > 0 else 0.0
    recall = matched_cells / total_gt_cells if total_gt_cells > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    return ItemScore(
        doc_id=meta.doc_id,
        archetype=meta.archetype,
        difficulty=meta.difficulty,
        medium=meta.medium,
        score=round(f1, 4),
        parse_ok=True,
        submetrics={
            "cell_precision": round(precision, 4),
            "cell_recall": round(recall, 4),
            "cell_f1": round(f1, 4),
            "row_recall": round(matched_rows / len(gt_rows), 4),
        },
        details={
            "gt_rows": len(gt_rows),
            "pred_rows": len(pred_rows),
            "matched_cells": matched_cells,
            "total_gt_cells": total_gt_cells,
            "total_pred_cells": total_pred_cells,
            "aligned_rows": row_details,
        },
    )
