# ocrbench (`myocr_test`)

A 40-document historical OCR and archival document-reading benchmark built from real genealogical records (1776–1967), runnable across `pi`, `omp`, `claude`, and `agy` in both `vision-only` and `agentic` modes.

## Quick Cheat Sheet

### See the Scores

```bash
# Ranked leaderboard of every scored run in results/ (also writes results/leaderboard.md)
uv run ocrbench leaderboard
```

### Run the Benchmark (40 Documents)

```bash
# pi (uses default configured model: ~deepseek/deepseek-flash-latest)
uv run ocrbench run --runner pi

# omp (uses default configured local model: llama.cpp/qwen3.8-flash-next-iq3_s; use 1 worker locally)
uv run ocrbench run --runner omp --workers 1

# claude (defaults to haiku; pass opus/sonnet + --effort as needed)
uv run ocrbench run --runner claude --model opus --effort medium

# agy (defaults to gemini-4-hydrogen-low)
uv run ocrbench run --runner agy
uv run ocrbench run --runner agy --model gemini-4-hydrogen-medium
```

### Modes, Filters & Resuming

```bash
# Agentic mode (allows Python/PIL crop, zoom, rotate, contrast inside isolated temp dir)
uv run ocrbench run --runner agy --model gemini-4-hydrogen-medium --mode agentic

# Filter by difficulty tier or specific doc IDs
uv run ocrbench run --runner claude --model sonnet --difficulty hard --difficulty extreme
uv run ocrbench run --runner pi --docs doc_05,doc_13,doc_29 --workers 3

# Resume an interrupted or partially failed run (skips items with exit=0 & parse_ok=True)
uv run ocrbench run --runner agy --resume <run_id> --workers 2
```

### Smoke Test, Score, Report & Compare

```bash
# Quick 1–2 doc sanity check before running all 40
uv run ocrbench smoke --runner pi --limit 1 --verbose
uv run ocrbench smoke --runner omp --limit 1 --verbose
uv run ocrbench smoke --runner claude --verbose
uv run ocrbench smoke --runner agy --verbose

# Inspect a completed run (or export Markdown)
uv run ocrbench report <run_id> --show-items
uv run ocrbench report <run_id> --show-items --out results/<run_id>/report.md

# Re-score an existing run offline after tuning ground truth or normalizers
uv run ocrbench score <run_id> --show-items

# Leaderboard with an extra CSV export
uv run ocrbench leaderboard --csv results/leaderboard.csv

# Side-by-side leaderboard of specific runs (+ Markdown & CSV export)
uv run ocrbench compare <run_1> <run_2> ... --out leaderboard.md --csv leaderboard.csv

# Validate docs/, manifest.json, tasks/, ground_truth/, and anti-leakage rules
uv run ocrbench validate --require-tasks
```

---

## Dataset Composition (`v1.0`)

All 40 documents are deceased-only / historical scans (`docs/doc_01.*`–`docs/doc_40.*`), shuffled and anonymized with EXIF/XMP/comment metadata stripped:

- **By medium**: `handwritten`: **28 (70%)**, `printed`: **9**, `photographic`: **3**
- **By difficulty**: `easy`: **8**, `medium`: **12**, `hard`: **12**, `extreme`: **8**
- **By task archetype**:
  - `field_extraction` (16): flat JSON key-value fields (certificates, draft cards, grave markers, org chart, obituary)
  - `table_household` (9): multi-row census schedules, tax lists, saltworks ledger, cemetery compilation, 1793 inventory
  - `needle_search` (6): targeted entries in city directories, phone book, yearbooks, newspaper
  - `transcription` (6): verbatim paleography + structured anchors (1788 court minutes, 1794/1809/1840/1866/1917 deeds, bonds, probate, pension)
  - `verification_negative` (3): lookalike/paleography disambiguation (`target_present` + `observed_entry`)

## Anti-Leakage & Isolation

- Every evaluation item runs inside a fresh `tempfile.TemporaryDirectory` containing **only** a copy of that single `doc_XX.<ext>` image.
- `mapping.local.json` (provenance back to `../family-tree`) and `results/` are gitignored and never exposed inside an agent's working directory.
- `vision-only` runs disable tools (`pi`/`omp` `--no-tools`, `claude` `Read`-only, `agy` `read_file`-only prompt) and audit tool telemetry to flag `mode_violation=True` if disallowed tools are called.

## Deterministic Scoring

- **Normalization** (`ocrbench.scoring.normalize`): NFKC, vulgar fractions (`½` ↔ `1/2`), long-s (`ſ` → `s`), ISO/English date parsing, US state & address abbreviation expansion, and `acceptable_variants` support.
- **Metrics**:
  - `field_extraction`: mean normalized field accuracy
  - `table_household` / `needle_search`: optimal Hungarian row alignment + cell-level F1
  - `transcription`: `0.70 * max(0, 1 - CER) + 0.30 * anchor_accuracy` (also reports CER, WER, and in-text anchor recall)
  - `verification_negative`: `0.50 * decision_accuracy + 0.50 * observed_field_accuracy`

## `v1.0` Calibration Baseline (`vision-only`, 40 docs)

| Runner | Model | Overall | Handwritten | Printed/Photo | Easy | Medium | Hard | Extreme | Parse% | Mean Latency |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `claude` | `opus` (`--effort medium`) | **97.69** | 97.6% | 97.9% | 96.9 | 98.2 | 97.9 | 97.5 | 100.0% | 6.6s |
| `agy` | `gemini-4-hydrogen-medium` | **95.62** | 95.3% | 96.3% | 98.4 | 92.8 | 95.2 | 97.8 | 100.0% | 19.2s |

## Repository Layout

```text
myocr_test/
├── README.md
├── plan.md
├── pyproject.toml
├── docs/              # 40 anonymized .jpg/.png images + manifest.json
├── tasks/             # 40 TaskSpec JSON prompts & JSON Schemas
├── ground_truth/      # 40 visually verified GroundTruthSpec JSONs
├── src/ocrbench/      # CLI, runners (pi/omp/claude/agy), engine, scoring, reporting
└── tests/             # Unit & dataset integrity tests
```
