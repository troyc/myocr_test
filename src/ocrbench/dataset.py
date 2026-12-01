"""Dataset manifest loading and validation helpers."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path

from PIL import Image
from pydantic import ValidationError

from ocrbench.models import (
    DocManifest,
    DocManifestEntry,
    GroundTruthSpec,
    TaskSpec,
    ValidationReport,
)

LEAKY_IMAGE_INFO_KEYS = frozenset({"exif", "xmp", "photoshop", "comment", "adobe", "adobe_transform"})


def load_manifest(docs_dir: Path) -> DocManifest:
    """Load and validate docs/manifest.json."""
    manifest_path = docs_dir / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Manifest not found: {manifest_path}")
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    return DocManifest.model_validate(data)


def validate_dataset(root_dir: Path, require_tasks: bool = False) -> ValidationReport:
    """Validate docs/, manifest.json, tasks/, and ground_truth/ integrity."""
    docs_dir = root_dir / "docs"
    tasks_dir = root_dir / "tasks"
    gt_dir = root_dir / "ground_truth"

    report = ValidationReport()

    try:
        manifest = load_manifest(docs_dir)
    except (FileNotFoundError, json.JSONDecodeError, ValidationError) as exc:
        report.errors.append(f"Failed to load docs/manifest.json: {exc}")
        return report

    report.total_docs = len(manifest.documents)
    if manifest.count != len(manifest.documents):
        report.errors.append(
            f"manifest.count ({manifest.count}) != len(documents) ({len(manifest.documents)})"
        )

    seen_ids: set[str] = set()
    seen_files: set[str] = set()
    entries_by_id: dict[str, DocManifestEntry] = {}

    diff_counts: Counter[str] = Counter()
    med_counts: Counter[str] = Counter()
    arch_counts: Counter[str] = Counter()

    for idx, entry in enumerate(manifest.documents, 1):
        expected_id = f"doc_{idx:02d}"
        if entry.doc_id != expected_id:
            report.errors.append(
                f"Expected sequential doc_id '{expected_id}' at index {idx}, got '{entry.doc_id}'"
            )
        if entry.doc_id in seen_ids:
            report.errors.append(f"Duplicate doc_id in manifest: '{entry.doc_id}'")
        seen_ids.add(entry.doc_id)

        if entry.image_file in seen_files:
            report.errors.append(f"Duplicate image_file in manifest: '{entry.image_file}'")
        seen_files.add(entry.image_file)
        entries_by_id[entry.doc_id] = entry

        diff_counts[entry.difficulty] += 1
        med_counts[entry.medium] += 1
        arch_counts[entry.archetype] += 1

        img_path = docs_dir / entry.image_file
        if not img_path.exists():
            report.errors.append(f"Missing image file: {img_path}")
            continue

        raw = img_path.read_bytes()
        if len(raw) != entry.bytes:
            report.errors.append(
                f"{entry.doc_id}: byte size {len(raw)} != manifest bytes {entry.bytes}"
            )
        sha = hashlib.sha256(raw).hexdigest()
        if sha != entry.sha256:
            report.errors.append(f"{entry.doc_id}: sha256 {sha} != manifest {entry.sha256}")

        try:
            with Image.open(img_path) as im:
                im.verify()
            with Image.open(img_path) as im:
                fmt = (im.format or "").upper()
                if fmt not in ("JPEG", "PNG"):
                    report.errors.append(f"{entry.doc_id}: unsupported image format '{fmt}'")
                elif fmt != entry.format:
                    report.errors.append(
                        f"{entry.doc_id}: format '{fmt}' != manifest '{entry.format}'"
                    )
                if im.size != (entry.width, entry.height):
                    report.errors.append(
                        f"{entry.doc_id}: dimensions {im.size} != manifest {(entry.width, entry.height)}"
                    )
                if len(im.getexif()) > 0:
                    report.errors.append(f"{entry.doc_id}: EXIF metadata present")
                leaky = [k for k in im.info.keys() if k.lower() in LEAKY_IMAGE_INFO_KEYS]
                if leaky:
                    report.errors.append(f"{entry.doc_id}: leaky image metadata keys {leaky}")
        except Exception as exc:
            report.errors.append(f"{entry.doc_id}: Pillow failed to open/verify {img_path}: {exc}")

    # Check for untracked files in docs/
    if docs_dir.exists():
        for p in sorted(docs_dir.iterdir()):
            if p.name in ("manifest.json", ".gitkeep"):
                continue
            if p.name not in seen_files:
                report.errors.append(f"Untracked file in docs/: {p.name}")

    # Validate tasks/ and ground_truth/ if present
    task_files = sorted(tasks_dir.glob("*.json")) if tasks_dir.exists() else []
    gt_files = sorted(gt_dir.glob("*.json")) if gt_dir.exists() else []
    report.tasks_count = len(task_files)
    report.ground_truth_count = len(gt_files)

    tasks_by_id: dict[str, TaskSpec] = {}
    for tf in task_files:
        try:
            task = TaskSpec.model_validate_json(tf.read_text(encoding="utf-8"))
        except (OSError, ValidationError) as exc:
            report.errors.append(f"Invalid task file {tf.name}: {exc}")
            continue
        tasks_by_id[task.doc_id] = task
        entry = entries_by_id.get(task.doc_id)
        if entry is None:
            report.errors.append(f"Task {tf.name} references unknown doc_id '{task.doc_id}'")
        else:
            if task.image_file != entry.image_file:
                report.errors.append(
                    f"Task {tf.name} image_file '{task.image_file}' != manifest '{entry.image_file}'"
                )
            if task.difficulty != entry.difficulty:
                report.errors.append(
                    f"Task {tf.name} difficulty '{task.difficulty}' != manifest '{entry.difficulty}'"
                )
            if task.medium != entry.medium:
                report.errors.append(
                    f"Task {tf.name} medium '{task.medium}' != manifest '{entry.medium}'"
                )
            if task.archetype != entry.archetype:
                report.errors.append(
                    f"Task {tf.name} archetype '{task.archetype}' != manifest '{entry.archetype}'"
                )

    gts_by_id: dict[str, GroundTruthSpec] = {}
    for gf in gt_files:
        try:
            gt = GroundTruthSpec.model_validate_json(gf.read_text(encoding="utf-8"))
        except (OSError, ValidationError) as exc:
            report.errors.append(f"Invalid ground truth file {gf.name}: {exc}")
            continue
        gts_by_id[gt.doc_id] = gt
        entry = entries_by_id.get(gt.doc_id)
        if entry is None:
            report.errors.append(f"Ground truth {gf.name} references unknown doc_id '{gt.doc_id}'")
        elif gt.archetype != entry.archetype:
            report.errors.append(
                f"Ground truth {gf.name} archetype '{gt.archetype}' != manifest '{entry.archetype}'"
            )

    # Anti-leakage check against mapping.local.json (when present) and raw cache terms
    leak_terms = ["family-tree", ".txt"]
    mapping_path = root_dir / "mapping.local.json"
    if mapping_path.exists():
        try:
            mappings = json.loads(mapping_path.read_text(encoding="utf-8")).get("mappings", [])
            for m in mappings:
                if m.get("source_id"):
                    leak_terms.append(str(m["source_id"]))
                if m.get("original_cache_path"):
                    leak_terms.append(Path(str(m["original_cache_path"])).name)
        except (OSError, json.JSONDecodeError):
            pass

    for doc_id, task in tasks_by_id.items():
        raw_task = (tasks_dir / f"{doc_id}.json").read_text(encoding="utf-8")
        raw_lower = raw_task.lower()
        for term in leak_terms:
            if term.lower() in raw_lower:
                report.errors.append(f"Task {doc_id}.json leaks forbidden reference '{term}'")
        gt = gts_by_id.get(doc_id)
        if gt is not None:
            _validate_archetype_contract(task, gt, report.errors)
            _validate_schema_value(gt.expected, task.json_schema, f"{doc_id}.expected", report.errors)

    if require_tasks:
        missing_tasks = sorted(set(entries_by_id) - set(tasks_by_id))
        if missing_tasks:
            report.errors.append(f"Missing task specs for: {', '.join(missing_tasks)}")
        gt_ids = {p.stem for p in gt_files}
        missing_gt = sorted(set(entries_by_id) - gt_ids)
        if missing_gt:
            report.errors.append(f"Missing ground truth files for: {', '.join(missing_gt)}")
    elif report.tasks_count == 0 or report.ground_truth_count == 0:
        report.warnings.append(
            "tasks/ and/or ground_truth/ are not yet populated (scheduled for Phase 3)."
        )

    report.by_difficulty = dict(sorted(diff_counts.items()))
    report.by_medium = dict(sorted(med_counts.items()))
    report.by_archetype = dict(sorted(arch_counts.items()))
    return report


def _validate_archetype_contract(task: TaskSpec, gt: GroundTruthSpec, errors: list[str]) -> None:
    props = task.json_schema.get("properties", {})
    req = set(task.json_schema.get("required", []))
    arch = task.archetype

    if arch == "table_household":
        if "rows" not in props or "rows" not in req:
            errors.append(f"{task.doc_id}: table_household schema must require 'rows'")
        else:
            item_props = props["rows"].get("items", {}).get("properties", {})
            if "name" not in item_props and "item" not in item_props:
                errors.append(f"{task.doc_id}: table_household row must include 'name' or 'item'")
        if not gt.expected.get("rows"):
            errors.append(f"{task.doc_id}: table_household ground truth 'rows' must be non-empty")
    elif arch == "needle_search":
        if "entries" not in props or "entries" not in req:
            errors.append(f"{task.doc_id}: needle_search schema must require 'entries'")
        else:
            item_props = props["entries"].get("items", {}).get("properties", {})
            if "name" not in item_props:
                errors.append(f"{task.doc_id}: needle_search entry must include 'name'")
        if not gt.expected.get("entries"):
            errors.append(f"{task.doc_id}: needle_search ground truth 'entries' must be non-empty")
    elif arch == "transcription":
        if {"transcription", "anchors"} - req:
            errors.append(f"{task.doc_id}: transcription schema must require 'transcription' and 'anchors'")
        if not gt.anchors:
            errors.append(f"{task.doc_id}: transcription ground truth 'anchors' list must be non-empty")
    elif arch == "verification_negative":
        if {"target_present", "observed_entry"} - req:
            errors.append(
                f"{task.doc_id}: verification_negative schema must require 'target_present' and 'observed_entry'"
            )


def _validate_schema_value(val: object, schema: dict, path: str, errors: list[str]) -> None:
    t = schema.get("type")
    allowed = t if isinstance(t, list) else ([t] if t is not None else [])
    if val is None:
        if "null" not in allowed:
            errors.append(f"{path}: None not allowed by schema type {allowed}")
        return
    if "boolean" in allowed and isinstance(val, bool):
        return
    if "integer" in allowed and isinstance(val, int) and not isinstance(val, bool):
        return
    if "number" in allowed and isinstance(val, (int, float)) and not isinstance(val, bool):
        return
    if "string" in allowed and isinstance(val, str):
        return
    if "array" in allowed and isinstance(val, list):
        item_schema = schema.get("items", {})
        for idx, item in enumerate(val):
            _validate_schema_value(item, item_schema, f"{path}[{idx}]", errors)
        return
    if "object" in allowed and isinstance(val, dict):
        props = schema.get("properties", {})
        req = set(schema.get("required", []))
        missing = sorted(req - set(val.keys()))
        if missing:
            errors.append(f"{path}: missing required keys {missing}")
        if schema.get("additionalProperties") is False:
            extra = sorted(set(val.keys()) - set(props.keys()))
            if extra:
                errors.append(f"{path}: unexpected extra keys {extra}")
        for k, v in val.items():
            if k in props:
                _validate_schema_value(v, props[k], f"{path}.{k}", errors)
        return
    errors.append(f"{path}: value {val!r} ({type(val).__name__}) does not match {allowed}")
