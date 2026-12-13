"""Unit tests for deterministic scoring, aggregation, rescoring, and reporting."""

from __future__ import annotations

import csv
import json
import tempfile
import unittest
from pathlib import Path

from ocrbench.engine import discover_runs, load_tasks_and_gts, rescore_run
from ocrbench.models import RunMeta, RunResult
from ocrbench.report import (
    format_comparison_markdown,
    format_run_markdown,
    write_comparison_csv,
)
from ocrbench.scoring import (
    aggregate_run,
    normalize_date,
    normalize_text,
    score_item,
    values_match,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


class TestNormalization(unittest.TestCase):
    def test_unicode_fractions_and_long_s(self) -> None:
        self.assertEqual(normalize_text("3728½ Kahlrt"), normalize_text("3728 1/2 Kahlrt"))
        self.assertEqual(normalize_text("Abel Croſley"), normalize_text("Abel Crosley"))

    def test_dates(self) -> None:
        self.assertEqual(normalize_date("19 Dec 1917"), "1917-12-19")
        self.assertEqual(normalize_date("April 19, 1907"), "1907-04-19")
        self.assertEqual(normalize_date("Sept. 18, 1893"), "1893-09-18")
        self.assertEqual(normalize_date("Jun 1895"), "1895-06")
        self.assertEqual(normalize_date("1935-06-22"), "1935-06-22")

    def test_abbreviations_and_types(self) -> None:
        ok, _ = values_match("219 Avenue G, Redondo Beach, California", "219 Ave G, Redondo Beach, Calif.")
        self.assertTrue(ok)
        ok, _ = values_match("75", 75)
        self.assertTrue(ok)
        ok, _ = values_match(None, None)
        self.assertTrue(ok)
        ok, _ = values_match(False, False)
        self.assertTrue(ok)


class TestArchetypeScoring(unittest.TestCase):
    def setUp(self) -> None:
        self.manifest, self.tasks, self.gts = load_tasks_and_gts(REPO_ROOT)
        self.entries = {d.doc_id: d for d in self.manifest.documents}

    def test_all_40_real_ground_truths_self_score_perfect(self) -> None:
        for doc_id, entry in self.entries.items():
            gt = self.gts[doc_id]
            res = RunResult(
                doc_id=doc_id,
                runner="agy",
                model="test-perfect",
                mode="vision-only",
                exit_code=0,
                latency_s=1.0,
                parsed_json=gt.expected,
                parse_ok=True,
            )
            item = score_item(res, gt, entry)
            self.assertEqual(item.score, 1.0, f"{doc_id} ({entry.archetype}) failed perfect self-score: {item}")

    def test_parse_failure_scores_zero(self) -> None:
        entry = self.entries["doc_04"]
        res = RunResult(
            doc_id="doc_04",
            runner="pi",
            model="test",
            mode="vision-only",
            exit_code=1,
            latency_s=1.0,
            parsed_json=None,
            parse_ok=False,
        )
        item = score_item(res, self.gts["doc_04"], entry)
        self.assertEqual(item.score, 0.0)
        self.assertFalse(item.parse_ok)

    def test_table_out_of_order_and_extra_row_penalty(self) -> None:
        # doc_08 is a 4-row 1880 census household
        entry = self.entries["doc_08"]
        gt = self.gts["doc_08"]
        reversed_rows = list(reversed(gt.expected["rows"]))

        res_reordered = RunResult(
            doc_id="doc_08",
            runner="claude",
            model="test",
            mode="vision-only",
            exit_code=0,
            latency_s=1.0,
            parsed_json={"rows": reversed_rows},
            parse_ok=True,
        )
        scored_reordered = score_item(res_reordered, gt, entry)
        self.assertEqual(scored_reordered.score, 1.0)

        spurious = {k: "X" for k in reversed_rows[0].keys()}
        res_extra = RunResult(
            doc_id="doc_08",
            runner="claude",
            model="test",
            mode="vision-only",
            exit_code=0,
            latency_s=1.0,
            parsed_json={"rows": [*reversed_rows, spurious]},
            parse_ok=True,
        )
        scored_extra = score_item(res_extra, gt, entry)
        self.assertLess(scored_extra.score, 1.0)
        self.assertEqual(scored_extra.submetrics["cell_recall"], 1.0)
        self.assertAlmostEqual(scored_extra.submetrics["cell_precision"], 0.8, places=4)

    def test_verification_negative_partial_credit(self) -> None:
        entry = self.entries["doc_12"]
        gt = self.gts["doc_12"]
        wrong_decision = {
            "target_present": True,
            "observed_entry": gt.expected["observed_entry"],
        }
        res = RunResult(
            doc_id="doc_12",
            runner="agy",
            model="test",
            mode="vision-only",
            exit_code=0,
            latency_s=1.0,
            parsed_json=wrong_decision,
            parse_ok=True,
        )
        scored = score_item(res, gt, entry)
        self.assertAlmostEqual(scored.score, 0.5, places=4)

    def test_transcription_cer_wer_and_anchors(self) -> None:
        entry = self.entries["doc_31"]
        gt = self.gts["doc_31"]
        # Slightly altered text with exact anchors
        perturbed = {
            "transcription": gt.expected["transcription"].replace("Ordered", "Orderd"),
            "anchors": gt.expected["anchors"],
        }
        res = RunResult(
            doc_id="doc_31",
            runner="omp",
            model="test",
            mode="vision-only",
            exit_code=0,
            latency_s=1.0,
            parsed_json=perturbed,
            parse_ok=True,
        )
        scored = score_item(res, gt, entry)
        self.assertGreater(scored.score, 0.98)
        self.assertLess(scored.score, 1.0)
        self.assertGreater(scored.submetrics["cer"], 0.0)
        self.assertGreater(scored.submetrics["wer"], 0.0)
        self.assertEqual(scored.submetrics["anchor_accuracy"], 1.0)

    def test_aggregate_rescore_and_reporting(self) -> None:
        meta = RunMeta(
            run_id="unit_test_run",
            created_at="2026-12-01T00:00:00Z",
            runner="agy",
            model="gemini-4-hydrogen-low",
            mode="vision-only",
            doc_ids=["doc_04", "doc_14"],
        )
        results = {
            did: RunResult(
                doc_id=did,
                runner="agy",
                model="gemini-4-hydrogen-low",
                mode="vision-only",
                exit_code=0,
                latency_s=2.5,
                parsed_json=self.gts[did].expected,
                parse_ok=True,
            )
            for did in meta.doc_ids
        }
        summary = aggregate_run(meta, self.manifest, results, self.gts)
        self.assertEqual(summary.overall_score, 100.0)
        self.assertEqual(summary.parse_rate, 100.0)

        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "unit_test_run"
            items_dir = run_dir / "items"
            items_dir.mkdir(parents=True)
            (run_dir / "meta.json").write_text(meta.model_dump_json(indent=2))
            for did, res in results.items():
                (items_dir / f"{did}.json").write_text(res.model_dump_json(indent=2))
            rescored = rescore_run(REPO_ROOT, run_dir)
            self.assertEqual(rescored.overall_score, 100.0)
            self.assertTrue((run_dir / "summary.json").exists())

            md_single = format_run_markdown(rescored, show_items=True)
            self.assertIn("unit_test_run", md_single)
            self.assertIn("doc_04", md_single)

            md_cmp = format_comparison_markdown([rescored])
            self.assertIn("Leaderboard", md_cmp)
            self.assertIn("| 1 | `unit_test_run` |", md_cmp)

            unscored_dir = Path(tmp) / "results" / "in_progress_run"
            unscored_dir.mkdir(parents=True)
            (unscored_dir / "meta.json").write_text("{}")
            (Path(tmp) / "results" / "not_a_run").mkdir()
            run_dir.rename(Path(tmp) / "results" / "unit_test_run")
            scored, unscored = discover_runs(Path(tmp))
            self.assertEqual([d.name for d in scored], ["unit_test_run"])
            self.assertEqual([d.name for d in unscored], ["in_progress_run"])
            self.assertEqual(discover_runs(Path(tmp) / "missing"), ([], []))

            csv_path = Path(tmp) / "board.csv"
            write_comparison_csv([rescored], csv_path)
            with csv_path.open(encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 1)
            self.assertEqual(float(rows[0]["overall_score"]), 100.0)


if __name__ == "__main__":
    unittest.main()
