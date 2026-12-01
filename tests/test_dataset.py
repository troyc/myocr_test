"""Unit and integrity tests for the curated 40-document dataset."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

from PIL import Image

from ocrbench.dataset import LEAKY_IMAGE_INFO_KEYS, load_manifest, validate_dataset

REPO_ROOT = Path(__file__).resolve().parents[1]


class TestDatasetIntegrity(unittest.TestCase):
    def test_validate_dataset_zero_errors(self) -> None:
        report = validate_dataset(REPO_ROOT, require_tasks=True)
        self.assertEqual(report.errors, [])
        self.assertEqual(report.warnings, [])
        self.assertEqual(report.total_docs, 40)
        self.assertEqual(report.tasks_count, 40)
        self.assertEqual(report.ground_truth_count, 40)
        self.assertEqual(
            report.by_difficulty,
            {"easy": 8, "extreme": 8, "hard": 12, "medium": 12},
        )
        self.assertEqual(
            report.by_medium,
            {"handwritten": 28, "photographic": 3, "printed": 9},
        )
        self.assertEqual(
            report.by_archetype,
            {
                "field_extraction": 16,
                "needle_search": 6,
                "table_household": 9,
                "transcription": 6,
                "verification_negative": 3,
            },
        )

    def test_manifest_is_anonymized(self) -> None:
        manifest_raw = json.loads((REPO_ROOT / "docs" / "manifest.json").read_text(encoding="utf-8"))
        for doc in manifest_raw["documents"]:
            self.assertNotIn("source_id", doc)
            self.assertNotIn("original_cache_path", doc)
            self.assertNotIn("title", doc)
            self.assertRegex(doc["doc_id"], r"^doc_\d{2}$")
            self.assertTrue(doc["image_file"].startswith(doc["doc_id"]))

    def test_all_images_have_no_leaky_metadata(self) -> None:
        manifest = load_manifest(REPO_ROOT / "docs")
        for entry in manifest.documents:
            with Image.open(REPO_ROOT / "docs" / entry.image_file) as im:
                self.assertIn(im.format, ("JPEG", "PNG"))
                self.assertEqual(len(im.getexif()), 0)
                leaky = [k for k in im.info if k.lower() in LEAKY_IMAGE_INFO_KEYS]
                self.assertEqual(leaky, [])


if __name__ == "__main__":
    unittest.main()
