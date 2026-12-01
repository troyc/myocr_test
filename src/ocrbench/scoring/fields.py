"""Scoring for flat field_extraction and verification_negative archetypes."""

from __future__ import annotations

from typing import Any

from ocrbench.models import DocManifestEntry, GroundTruthSpec, ItemScore
from ocrbench.scoring.normalize import values_match


def score_field_extraction(
    pred: dict[str, Any] | None,
    gt: GroundTruthSpec,
    meta: DocManifestEntry,
) -> ItemScore:
    """Score flat key-value extraction by mean normalized exact field accuracy."""
    expected = gt.expected
    if not expected:
        raise ValueError(f"{gt.doc_id}: expected dict cannot be empty")

    if pred is None:
        return ItemScore(
            doc_id=meta.doc_id,
            archetype=meta.archetype,
            difficulty=meta.difficulty,
            medium=meta.medium,
            score=0.0,
            parse_ok=False,
            submetrics={"field_accuracy": 0.0, "mean_similarity": 0.0},
            details={"error": "No parsed JSON"},
        )

    matched_count = 0
    sim_sum = 0.0
    field_details: dict[str, Any] = {}

    for key, exp_val in expected.items():
        has_key = key in pred
        pred_val = pred.get(key)
        variants = gt.acceptable_variants.get(key)
        if has_key:
            ok, sim = values_match(pred_val, exp_val, variants, case_sensitive=gt.case_sensitive)
        else:
            ok, sim = False, 0.0
        if ok:
            matched_count += 1
        sim_sum += sim
        field_details[key] = {
            "expected": exp_val,
            "predicted": pred_val if has_key else "<missing>",
            "match": ok,
            "similarity": sim,
        }

    total = len(expected)
    acc = round(matched_count / total, 4)
    mean_sim = round(sim_sum / total, 4)

    return ItemScore(
        doc_id=meta.doc_id,
        archetype=meta.archetype,
        difficulty=meta.difficulty,
        medium=meta.medium,
        score=acc,
        parse_ok=True,
        submetrics={"field_accuracy": acc, "mean_similarity": mean_sim},
        details={"matched": matched_count, "total": total, "fields": field_details},
    )


def score_verification_negative(
    pred: dict[str, Any] | None,
    gt: GroundTruthSpec,
    meta: DocManifestEntry,
) -> ItemScore:
    """Score verification_negative: 50% target_present + 50% observed_entry field accuracy."""
    if pred is None:
        return ItemScore(
            doc_id=meta.doc_id,
            archetype=meta.archetype,
            difficulty=meta.difficulty,
            medium=meta.medium,
            score=0.0,
            parse_ok=False,
            submetrics={"decision_accuracy": 0.0, "observed_field_accuracy": 0.0},
            details={"error": "No parsed JSON"},
        )

    exp_present = gt.expected.get("target_present")
    pred_present = pred.get("target_present")
    decision_ok, _ = values_match(pred_present, exp_present)
    decision_score = 1.0 if decision_ok else 0.0

    exp_obs = gt.expected.get("observed_entry") or {}
    pred_obs = pred.get("observed_entry") if isinstance(pred.get("observed_entry"), dict) else {}

    matched = 0
    sim_sum = 0.0
    obs_details: dict[str, Any] = {}
    for key, exp_val in exp_obs.items():
        has_key = key in pred_obs
        pred_val = pred_obs.get(key)
        variants = gt.acceptable_variants.get(f"observed_entry.{key}")
        if has_key:
            ok, sim = values_match(pred_val, exp_val, variants, case_sensitive=gt.case_sensitive)
        else:
            ok, sim = False, 0.0
        if ok:
            matched += 1
        sim_sum += sim
        obs_details[key] = {
            "expected": exp_val,
            "predicted": pred_val if has_key else "<missing>",
            "match": ok,
            "similarity": sim,
        }

    obs_acc = round(matched / len(exp_obs), 4) if exp_obs else 1.0
    total_score = round(0.50 * decision_score + 0.50 * obs_acc, 4)

    return ItemScore(
        doc_id=meta.doc_id,
        archetype=meta.archetype,
        difficulty=meta.difficulty,
        medium=meta.medium,
        score=total_score,
        parse_ok=True,
        submetrics={
            "decision_accuracy": decision_score,
            "observed_field_accuracy": obs_acc,
            "observed_mean_similarity": round(sim_sum / len(exp_obs), 4) if exp_obs else 1.0,
        },
        details={
            "expected_target_present": exp_present,
            "predicted_target_present": pred_present,
            "observed_fields": obs_details,
        },
    )
