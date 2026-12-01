"""Scoring for transcription archetype (CER, WER, and anchor recall)."""

from __future__ import annotations

from typing import Any

from rapidfuzz.distance import Levenshtein

from ocrbench.models import DocManifestEntry, GroundTruthSpec, ItemScore
from ocrbench.scoring.normalize import normalize_text, values_match


def _compute_wer(pred_norm: str, ref_norm: str) -> float:
    ref_words = ref_norm.split()
    pred_words = pred_norm.split()
    if not ref_words:
        return 0.0 if not pred_words else 1.0
    return Levenshtein.distance(pred_words, ref_words) / len(ref_words)


def score_transcription(
    pred: dict[str, Any] | None,
    gt: GroundTruthSpec,
    meta: DocManifestEntry,
) -> ItemScore:
    """Score transcription via normalized CER/WER (70%) + anchor accuracy (30%)."""
    if pred is None:
        return ItemScore(
            doc_id=meta.doc_id,
            archetype=meta.archetype,
            difficulty=meta.difficulty,
            medium=meta.medium,
            score=0.0,
            parse_ok=False,
            submetrics={"cer": 1.0, "wer": 1.0, "anchor_accuracy": 0.0, "anchor_in_text_recall": 0.0},
            details={"error": "No parsed JSON"},
        )

    ref_text = str(gt.expected.get("transcription") or "")
    pred_text = str(pred.get("transcription") or "")

    ref_norm = normalize_text(ref_text, case_sensitive=gt.case_sensitive, strip_punct=False)
    pred_norm = normalize_text(pred_text, case_sensitive=gt.case_sensitive, strip_punct=False)

    if not ref_norm:
        cer = 0.0 if not pred_norm else 1.0
    else:
        cer = Levenshtein.distance(pred_norm, ref_norm) / len(ref_norm)
    wer = _compute_wer(pred_norm, ref_norm)

    text_score = max(0.0, 1.0 - cer)

    # Structured anchors dict accuracy
    exp_anchors = gt.expected.get("anchors") or {}
    pred_anchors = pred.get("anchors") if isinstance(pred.get("anchors"), dict) else {}
    anchor_hits = 0
    anchor_details: dict[str, Any] = {}
    for key, exp_val in exp_anchors.items():
        has_key = key in pred_anchors
        pred_val = pred_anchors.get(key)
        variants = gt.acceptable_variants.get(f"anchors.{key}")
        if has_key:
            ok, sim = values_match(pred_val, exp_val, variants, case_sensitive=gt.case_sensitive)
        else:
            ok, sim = False, 0.0
        if ok:
            anchor_hits += 1
        anchor_details[key] = {
            "expected": exp_val,
            "predicted": pred_val if has_key else "<missing>",
            "match": ok,
            "similarity": sim,
        }

    anchor_acc = (anchor_hits / len(exp_anchors)) if exp_anchors else 1.0

    # In-text anchor recall (from gt.anchors list)
    pred_loose = normalize_text(pred_text, case_sensitive=False, strip_punct=True)
    in_text_hits = 0
    for anchor_str in gt.anchors:
        a_loose = normalize_text(anchor_str, case_sensitive=False, strip_punct=True)
        if a_loose and a_loose in pred_loose:
            in_text_hits += 1
    in_text_recall = (in_text_hits / len(gt.anchors)) if gt.anchors else 1.0

    final_score = round(0.70 * text_score + 0.30 * anchor_acc, 4)

    return ItemScore(
        doc_id=meta.doc_id,
        archetype=meta.archetype,
        difficulty=meta.difficulty,
        medium=meta.medium,
        score=final_score,
        parse_ok=True,
        submetrics={
            "cer": round(cer, 4),
            "wer": round(wer, 4),
            "text_accuracy": round(text_score, 4),
            "anchor_accuracy": round(anchor_acc, 4),
            "anchor_in_text_recall": round(in_text_recall, 4),
        },
        details={
            "ref_len": len(ref_norm),
            "pred_len": len(pred_norm),
            "anchors": anchor_details,
        },
    )
