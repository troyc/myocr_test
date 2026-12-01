# Historical OCR & Document Reading Benchmark Plan (`myocr_test`)

## 1. Overview & Goals

This project builds a **40-document OCR and historical document-reading benchmark** grounded in real archival documents and genealogical extraction tasks from [`../family-tree`](../family-tree/README.md) (524 cached media files spanning 1776–1975).

Key design goals:
- **Real archival tasks, not synthetic OCR**: Tasks mirror the actual extraction, household parsing, directory lookup, paleography transcription, and lookalike disambiguation challenges encountered while researching the family tree.
- **Heavy handwritten focus with an Easy → Extreme curve**: **28 handwritten documents (70%)** and **12 printed/photographic documents (30%)**, split across 4 difficulty tiers (`easy`, `medium`, `hard`, `extreme`).
- **Deceased-only / historical scope**: All 40 documents cover deceased individuals and historical records (avoiding living-person PII).
- **Multi-agent CLI testing**: Evaluate any vision-capable model through the four agent CLIs available on this machine: `pi`, `omp`, `claude`, and `agy`.
- **Two evaluation modes**:
  - `vision-only` *(default)*: pure visual reading with no shell/cropping tools.
  - `agentic` *(optional)*: allows bash/python in an isolated single-document working directory so agents can crop, zoom, rotate, or contrast-enhance dense/faint scans.
- **Deterministic, zero-cost scoring**: Normalized JSON field matching, table F1, and Character/Word Error Rate (CER/WER) with no LLM-as-judge dependency.
- **Python + `uv`**: Single clean Python package and CLI managed with `uv`.

---

## 2. Anti-Leakage & Dataset Hygiene

The raw cache in `../family-tree/data/cache/` cannot be exposed directly to models during benchmarking because:
1. **Filenames leak answers** (e.g., `fs-1935-death-lockie-simmons.jpg`, `fs-1792-deed-hampshire-simkins-tipton.jpg`).
2. **Companion `.txt` files and `sources.json`** sit beside the images and contain transcripts and research notes.

Hygiene rules:
- **Copy & anonymize**: Copy the 40 selected documents into `docs/doc_01.<ext>` through `docs/doc_40.<ext>` (sequential randomized/shuffled IDs so difficulty and year aren't trivially predictable from the number).
- **Normalize formats for uniform VLM compatibility**:
  - Convert West Virginia Vital Research Records `.gif` scans to `.png` via Pillow.
  - Rasterize any selected `.pdf` page to 300-DPI `.png` so every runner/model receives standard `.jpg` or `.png` images without PDF-parser disparities.
- **Separate provenance mapping**: Store the mapping (`doc_id` → `family-tree` `source_id`, `title`, original cache path, rationale) in `mapping.local.json`, separate from `tasks/` and `docs/`.
- **Per-item sandboxed execution**: When invoking `pi`, `omp`, `claude`, or `agy`, create a fresh temporary working directory (`tempfile.TemporaryDirectory`) containing **only** a copy of `doc_XX.<ext>`. The agent's working directory never contains `ground_truth/`, `mapping.local.json`, other `docs/`, or `../family-tree/`.

---

## 3. Dataset Composition (40 Documents)

### Distribution by Medium & Difficulty

| Difficulty | Count | Handwritten | Printed / Photo | Primary Challenges |
|---|---:|---:|---:|---|
| **Easy** | 8 | 0 | 8 | Clean gravestones, yearbooks, modern/typed print, clear newspaper obituary |
| **Medium** | 12 | 8 | 4 | 1900s–1950s handwritten vital forms, draft cards, dense city directories, 1919 newsprint |
| **Hard** | 12 | 12 *(or 11 + 1792 print)* | 0 *(or 1)* | 40-line census sheets, mis-indexed handwriting, low-res WV registers, 1860s–1910s cursive, negative lookalikes |
| **Extreme** | 8 | 8 | 0 | 1776–1817 colonial/early-Republic court hands, archaic `£/s/d` accounting, long-form wills & deeds |
| **Total** | **40** | **28 (70%)** | **12 (30%)** | — |

*(Note: If `edwards-1792-nj-baptists-p69` — 1792 printed long-ſ book — is kept in Hard, swap one Medium printed directory or newspaper with an 1850s/1880s handwritten vital/census record so the final 28 handwritten / 12 printed split stays exact.)*

### Candidate Document Roster (40 Selected + Alternates)

#### Easy (8 documents — printed & photographic)
1. `fg-photo-norman-dorothy-plaque` — Companion bronze cemetery plaque (names, birth/death years, marriage date).
2. `fg-photo-bertha-crosley-marker` — Flat grave marker photo.
3. `fg-photo-david-crosley-marker` — Flat grave marker photo.
4. `yearbook-1956-butler-high-gast` — High school yearbook page (portrait captions & activities).
5. `morehead-yearbook-1962-gast` — College yearbook page (senior profile / athletics).
6. `afsc-1967-skybolt-history-crosley` — Typed 1967 Air Force Systems Command historical report page.
7. `payson-new-cemetery-1963-elliott` — Typed 1963 cemetery inscription compilation.
8. `lbpt-1951-12-30-david-crosley-obit` — Clean 1951 *Long Beach Press-Telegram* printed obituary.

#### Medium (12 documents — 8 handwritten forms, 4 degraded print/columns)
9. `fs-1935-death-lockie-simmons` — 1935 Tennessee handwritten death certificate (dates, parents, cause, burial).
10. `fs-1920-death-wiley-simmons` — 1920 Tennessee handwritten death certificate.
11. `fs-1940-marriage-fred-vertrees` — 1940 Kentucky handwritten marriage record.
12. `fs-1949-death-joshua-myers` — 1949 Kentucky death certificate.
13. `fs-1950-marriage-norman-dorothy` — 1950 Jefferson Co., KY marriage certificate.
14. `fs-1918-wwi-draft-fred-simmons` — WWI draft registration card (mix of printed form + cursive).
15. `fs-1917-wwi-draft-david-crosley` — 1917 WWI draft registration card.
16. `fs-1942-wwii-draft-david-crosley` — 1942 WWII "Old Man's Draft" card.
17. `caron-1926-dir-david-myers` — Multi-column 1926 Caron's Louisville City Directory (abbreviations, occupation, address).
18. `fs-1951-dir-louisville-gast` — 1951 Caron's Louisville City Directory (extract all Gast entries).
19. `lou-phone-1956-crosley` — 1956 Louisville telephone directory page (fine print needle search).
20. `tn-greeneville-sun-1919-10-24-vertrees-accident` — 1919 small-print newspaper clipping.

#### Hard (12 documents — dense tables, faint registers, paleography traps, lookalikes)
21. `fs-1930-census-knoxville-simmons` — 1930 US Census sheet where FamilySearch mis-indexed `Simmons` as `Simon` and `Norma` (daughter) as `Norman` (son).
22. `fs-1900-census-greene-lovell` — Dense 1900 US Census (month/year of birth, years married, children born/living).
23. `fs-1870-census-louisville-gast` — 1870 handwritten US Census schedule (German origins, occupations, property values).
24. `census-1880-adams-il-elliott` — 1880 handwritten US Census table.
25. `census-1950-long-beach-crosley` — 1950 US Census large-format sheet (rotated/wide columns, line numbers, sample lines).
26. `fs-1924-marriage-myers-bishop` — High-zoom handwriting trap from `research-log.md`: reads `"April 19 1907"` (not `1909`) and `"Mother Present Consent Given"` (not `"Personal"`).
27. `wvvrr-1928-death-emma-haught` — WV VRR death certificate (converted `.gif` → `.png`, lower contrast cursive).
28. `wvvrr-1917-death-annie-davis` — 1917 WV VRR death certificate (converted `.gif` → `.png`).
29. `fs-1866-marriage-bond-stephen-susan` — 1866 Nelson Co., KY handwritten marriage bond & surety.
30. `fs-1917-pension-masterson` — 1917 Kentucky Confederate Widow's Pension application (dense cursive).
31. `census-1950-crossley-leroy-p-rejected` — Negative/lookalike verification (verify whether the target household matches a specified person and extract what is actually on the target lines).
32. `rejected-1950-ky-simmons-norma-leads` — Negative/lookalike verification on 1950 Kentucky census leads.

*(Alternate Hard printed candidate: `edwards-1792-nj-baptists-p69` — 1792 printed book with archaic long-ſ `ſ` typography; if included, move one Medium print doc or swap with one Hard census.)*

#### Extreme (8 documents — 1776–1840 paleography, court hands, colonial ledgers)
33. `fs-1776-pa-saltworks-abel-crossly` — 1776 Pennsylvania Saltworks account book (`20 1/2 d @ 4/6`, pounds/shillings/pence columns).
34. `fs-1788-minutes-hampshire-abel-crosley-overseer` — 1788 Hampshire Co., VA Court Minute Book (18th-century secretary/court cursive).
35. `fs-1790-tax-hampshire-abel-crosley` — 1790 Hampshire Co., VA Personal Property Tax List (columnar archaic ledger).
36. `fs-1792-deed-hampshire-simkins-tipton` — 1792 Hampshire Co. lease witness paleography test: reads **Sylvester Tipton** (disproving machine-read "Tilton").
37. `fs-1840-probate-abraham-good-hampshire` — 1840 Hampshire Co., VA probate court order for Abraham Good's will (replaced typed WPA copy `fs-1793-will-abel-crosley` so Extreme remains 100% real handwritten archival scans).
38. `fs-1793-inventory-abel-crosley` — 1793 estate inventory & appraisement (itemized archaic terms + `£/s/d` values).
39. `fs-1794-deed-hampshire-campbell-heirs-taylor` — 1794 Hampshire Co. deed indenture (heirs list + bounds/dates).
40. `wvvrr-1809-marriage-halbert-evans` — 1809 Harrison Co., VA Marriage Bond Book 2, p. 311 (replaced low-res viewer screenshot `fs-1796-will-michael-holbert-loudoun` with 5520×5075 archival scan).

*(Phase 3 image hygiene note: `payson-new-cemetery-1963-elliott`, `fs-1917-wwi-draft-david-crosley`, and `fs-1942-wwii-draft-david-crosley` were cropped to remove FamilySearch viewer chrome and transcription sidebars.)*

### Task Archetypes (5 Types Across the 40 Docs)

| Archetype | Count | Output Shape | Example Task |
|---|---:|---|---|
| `field_extraction` | 16 | Flat JSON object of typed fields | Extract deceased name, DOD, DOB, birthplace, father, mother, informant, cause of death from a certificate. |
| `table_household` | 9 | JSON `{ "rows": [...] }` | Extract every member of the target household or ledger/inventory rows from a dense census, tax list, or account book. |
| `needle_search` | 6 | JSON `{ "entries": [...] }` | Find all entries matching a target surname in a city directory, phone book, newspaper, or yearbook. |
| `transcription` | 6 | JSON `{ "transcription": "...", "anchors": {...} }` | Transcribe verbatim a targeted will/probate order, deed, marriage bond, court minute, or pension page, plus key anchor fields. |
| `verification_negative` | 3 | JSON `{ "target_present": bool, "observed_entry": {...} }` | Check whether a claimed person/spelling appears on the page, and report the actual text/person written there (prevents blind `false` guessing). |

---

## 4. Repository Structure (Python + `uv`)

```text
myocr_test/
├── pyproject.toml                  # uv project metadata & dependencies
├── uv.lock
├── README.md
├── plan.md
├── mapping.local.json              # Private provenance: doc_XX -> family-tree source_id & original path
├── docs/                           # 40 anonymized images (doc_01.jpg .. doc_40.png)
├── tasks/                          # 40 task specs (doc_01.json .. doc_40.json: prompt, schema, metadata)
├── ground_truth/                   # 40 verified reference answers (doc_01.json .. doc_40.json)
├── results/                        # Timestamped run outputs (raw responses, scores, summaries)
│   └── <run_id>/
│       ├── meta.json
│       ├── items/doc_01.json ...
│       └── summary.json
└── src/ocrbench/
    ├── __init__.py
    ├── cli.py                      # Typer CLI: smoke, run, score, report, compare, validate
    ├── models.py                   # Pydantic models for Task, GroundTruth, RunResult, ItemScore
    ├── prompts.py                  # Shared system/instruction formatting & JSON schema injection
    ├── runners/
    │   ├── __init__.py
    │   ├── base.py                 # Abstract Runner + isolated temp-dir sandbox + retry/timeout
    │   ├── pi.py                   # pi CLI adapter
    │   ├── omp.py                  # omp CLI adapter
    │   ├── claude.py               # claude CLI adapter
    │   └── agy.py                  # agy CLI adapter
    ├── scoring/
    │   ├── __init__.py
    │   ├── normalize.py            # NFKC, dates, states, £/s/d, punctuation/case normalization
    │   ├── fields.py               # Field-level exact/variant matching + rapidfuzz similarity
    │   ├── table.py                # Optimal/greedy row matching + cell F1 + row-count penalty
    │   ├── transcription.py        # Normalized CER, WER, and key-anchor recall
    │   └── aggregate.py            # Per-tier, per-medium, per-archetype & overall aggregation
    └── report.py                   # Rich terminal tables + Markdown/CSV leaderboard export
```

Core dependencies in `pyproject.toml`:
- `pillow` (image format conversion `.gif`→`.png`, validation, dimensions)
- `pypdfium2` or `pymupdf` *(only if a PDF doc is selected during dataset prep)*
- `rapidfuzz` (Levenshtein / CER / WER / similarity metrics)
- `pydantic` (strict schema validation for tasks, ground truths, and run logs)
- `typer` & `rich` (clean CLI & terminal scorecards)

---

## 5. Agent Runner Adapters (`pi`, `omp`, `claude`, `agy`)

### Unified Runner Interface

Every adapter implements:
```python
def run_item(
    image_path: Path,
    prompt: str,
    json_schema: dict,
    model: str,
    effort: str | None,
    mode: Literal["vision-only", "agentic"],
    timeout_s: int,
) -> RunResult
```
Each invocation runs inside a fresh `tempfile.TemporaryDirectory()` containing **only** a copy of `doc_XX.<ext>` (`cwd = tmp_dir`), returning:
- `raw_output`: raw stdout / final assistant message
- `parsed_json`: extracted JSON dict (via native schema output or fence/brace fallback parser)
- `parse_ok`: bool
- `latency_s`: float
- `exit_code`: int
- `tool_calls`: list of observed tool names (so `vision-only` runs can be audited for compliance)
- `usage`: token/cost fields when reported by the CLI's JSON output

### Exact CLI Invocations (Verified Against Installed CLIs in Phase 1)

1. **`pi`** (emits NDJSON event stream under `--mode json`; attaches `@doc_XX.<ext>` even with `--no-tools`; parser detects `stopReason == "error"` even when `pi` exits 0)
   - `vision-only`:
     ```bash
     pi -p --no-session --no-extensions --no-skills --no-context-files \
        --mode json --model <model> [--thinking <level>] --no-tools \
        -- @doc_XX.<ext> "<prompt_with_schema>"
     ```
   - `agentic`:
     ```bash
     pi -p --no-session --no-extensions --no-skills --no-context-files \
        --mode json --model <model> [--thinking <level>] --tools read,bash \
        -- @doc_XX.<ext> "<agentic_prompt_with_schema>"
     ```

2. **`omp`** (emits NDJSON event stream under `--mode json`; attaches `@doc_XX.<ext>` even with `--no-tools`)
   - `vision-only`:
     ```bash
     omp -p --no-session --no-extensions --no-skills --no-lsp \
         --mode json --cwd <tmp_dir> --model <model> [--thinking <level>] \
         --no-tools @doc_XX.<ext> "<prompt_with_schema>"
     ```
   - `agentic`:
     ```bash
     omp -p --no-session --no-extensions --no-skills --no-lsp \
         --mode json --cwd <tmp_dir> --model <model> [--thinking <level>] \
         --tools read,bash --auto-approve @doc_XX.<ext> "<agentic_prompt_with_schema>"
     ```

3. **`claude`** (uses `--verbose --output-format stream-json` inside `cwd=<tmp_dir>`, exposing both `tool_use` call telemetry for mode auditing and `structured_output` in the final `result` event)
   - `vision-only`:
     ```bash
     claude -p --no-session-persistence --verbose --output-format stream-json \
            --model <model> [--effort <level>] --tools Read --allowedTools Read \
            --json-schema '<schema>' --dangerously-skip-permissions "<prompt>"
     ```
   - `agentic`:
     ```bash
     claude -p --no-session-persistence --verbose --output-format stream-json \
            --model <model> [--effort <level>] --tools Read,Bash --allowedTools Read,Bash \
            --json-schema '<schema>' --dangerously-skip-permissions "<agentic_prompt>"
     ```

4. **`agy`** (requires `-p <prompt>` as a flag value, uses `--output-format stream-json` inside `cwd=<tmp_dir>` to expose `step_update` tool telemetry + `structured_output`; `--mode auto` is omitted as unavailable on this account while `--dangerously-skip-permissions` sets `permission_mode: always-proceed`)
   - `vision-only`:
     ```bash
     agy --output-format stream-json --model <model> [--effort <level>] \
         --json-schema '<schema>' --dangerously-skip-permissions \
         --disable-slash-commands -p "<prompt>"
     ```
     Instructs the model to inspect only `doc_XX.<ext>` with `read_file` (no shell commands), and flags `mode_violation=True` if any tool other than `read_file` / `view_file` / `finish` appears in `step_update`.
   - `agentic`:
     Same CLI flags with the `agentic` prompt allowing `read_file` and Python/Pillow crop/zoom/contrast commands inside `<tmp_dir>`.

### Operational Reliability Features
- **Smoke test command**: `uv run ocrbench smoke --runner <cli> --model <model>` tests 2 docs (1 easy print, 1 hard handwritten) before spending quota on all 40.
- **Incremental resume**: Each item writes `results/<run_id>/items/doc_XX.json` immediately; re-running with `--resume <run_id>` skips already-succeeded items and retries failed/timed-out ones.
- **Retries & timeouts**: Configurable `--timeout` (default 120s `vision-only`, 300s `agentic`), `--workers` concurrency, and exponential backoff on transient rate-limit/network failures.
- **Deterministic JSON recovery**: When `--json-schema` is not natively enforced (`pi`, `omp`), strip markdown fences and extract the outermost valid JSON object; record `parse_ok=False` cleanly if unparseable (scores 0.0 without crashing the benchmark).

---

## 6. Ground-Truth Authoring & Verification Protocol

A critical finding from inspecting `../family-tree`: **companion `.txt` files in `data/cache/` are NOT safe to treat as ground truth.** Many are FamilySearch machine transcripts containing real OCR errors (e.g., `Fred J Simon` / `Norman Simon` instead of `Simmons` / `Norma`), or partial manual notes.

Every one of the 40 ground-truth files will follow this curation workflow:
1. **Verify deceased-only status**: Cross-check subjects against `../family-tree/data/people.json` so no living person's PII enters the benchmark.
2. **Inspect the actual image directly**: View every selected image at full resolution (and cropped/zoomed regions for dense census sheets and 18th-century cursive).
3. **Cross-reference `sources.json` and `research-log.md`**: Leverage already-audited paleography findings (such as `April 19 1907` + `Mother Present Consent Given` on `fs-1924-marriage-myers-bishop`, and `Sylvester Tipton` on `fs-1792-deed-hampshire-simkins-tipton`).
4. **Write unambiguous prompts**:
   - Explicitly specify which person, line number, column range, or region to read (so errors measure reading accuracy, not guessing which person on a 40-line page you meant).
   - Explicitly specify formatting rules in every prompt: ISO dates (`YYYY-MM-DD` or `YYYY-MM`), `null` for blank/missing cells, `"[illegible]"` for truly unreadable glyphs, and verbatim spelling vs. expanded abbreviations.
5. **Encode `acceptable_variants`**: Where genuine historical spelling ambiguity exists (e.g., `Crossly` vs `Crosly` or `20 1/2` vs `20.5`), allow a list of human-verified acceptable variants in `ground_truth/doc_XX.json` so deterministic grading stays fair.
6. **Pre-freeze calibration**: Run 2 strong models on all 40 tasks once authored, manually inspect every item where both models disagree with the ground truth, fix any ambiguous prompts or ground-truth typos, and tag the dataset `v1.0`.

---

## 7. Deterministic Scoring & Reporting

All scores map to `[0.0, 1.0]` per item and are displayed as `0.0–100.0` percentages in reports.

### Normalization Pipeline (`scoring/normalize.py`)
- Unicode NFKC normalization, collapse whitespace, strip outer punctuation/quotes.
- Case-insensitive comparison by default (with an optional `case_sensitive: true` flag on specific transcription tasks if needed).
- Date canonicalization (`19 Dec 1924` / `Dec. 19, 1924` / `1924-12-19` → `1924-12-19`).
- State & common genealogical abbreviations (`Ky.` / `Kentucky` → `KY`, `Tenn.` → `TN`, `Va.` → `VA`, `Co.` → `County`, `b.`/`d.`/`m.`/`dau.` handling where appropriate).
- Numeric/currency cleanup (strip commas, `$`, normalize fractions `1/2` ↔ `.5` when configured).

### Scoring by Task Archetype

1. **`field_extraction` & `needle_search`**:
   - Primary score: **Mean Field Exact Accuracy** (1.0 if normalized prediction matches canonical ground truth or any entry in `acceptable_variants`; 0.0 otherwise).
   - Secondary diagnostic metric: mean `rapidfuzz` normalized similarity (helps distinguish near-misses like 1-character surname typos from total hallucinations).
   - For `needle_search` returning a list of records: match predicted entries to reference entries using optimal/greedy bipartite matching on the primary key (`name` + `address`), then compute cell-level F1.

2. **`table_household`**:
   - Align predicted rows to ground-truth rows by best fuzzy match on `name` (falling back to row order if names are blank/similar).
   - Compute **Cell F1** across all aligned `(row, column)` cells, penalized softly for missing or extra spurious rows.

3. **`transcription`**:
   - Primary score: `0.70 * max(0.0, 1.0 - normalized_CER) + 0.30 * anchor_recall`
   - `normalized_CER`: Levenshtein character edit distance over normalized text divided by reference length.
   - `anchor_recall`: fraction of critical ground-truth names, dates, and amounts present in the transcription.
   - Also record raw **CER** and **WER** separately in `summary.json`.

4. **`verification_negative`**:
   - Primary score: `0.50 * (pred.target_present == gt.target_present) + 0.50 * observed_entry_field_accuracy`
   - Requires the model to both make the right match/reject decision **and** accurately transcribe what is actually written on the target line.

### CLI & Reports

- `uv run ocrbench validate` — verifies all 40 `docs/`, `tasks/`, `ground_truth/` files match schemas and have no missing images.
- `uv run ocrbench smoke --runner <cli> --model <model>` — runs 2 docs end-to-end.
- `uv run ocrbench run --runner <cli> --model <model> [--effort high] [--mode vision-only|agentic] [--workers 4]` — executes the 40-doc benchmark and writes `results/<run_id>/`.
- `uv run ocrbench score <run_id>` — re-runs deterministic scoring offline (useful when tuning normalizers without re-calling models).
- `uv run ocrbench report <run_id>` — prints Rich tables: overall score, score by difficulty (`easy`/`medium`/`hard`/`extreme`), handwritten vs. printed breakdown, score by task archetype, JSON parse rate, and mean/total latency.
- `uv run ocrbench compare <run_id_1> <run_id_2> ... [--out leaderboard.md]` — side-by-side comparison table across models, runners, and `vision-only` vs. `agentic` modes, exported to Markdown and CSV.

---

## 8. Phased Implementation Roadmap

1. **Phase 1 — Scaffold & CLI Smoke Tests**:
   - Initialize `pyproject.toml` with `uv`, create `src/ocrbench/` skeleton, and verify exact image-attachment + JSON-output invocation on `pi`, `omp`, `claude`, and `agy` using 2 sample images from `../family-tree`.
2. **Phase 2 — Select, Anonymize & Normalize the 40 Documents**:
   - Finalize the 40-doc list, verify deceased-only status against `people.json`, convert `.gif` (and any `.pdf`) to `.png`, copy into `docs/doc_01..40`, and generate `mapping.local.json`.
3. **Phase 3 — Author & Verify Tasks and Ground Truth**:
   - Visually inspect all 40 images, cross-check `sources.json` & `research-log.md`, author `tasks/doc_XX.json` and `ground_truth/doc_XX.json`, and pass `ocrbench validate`.
4. **Phase 4 — Scoring Engine, Orchestrator & Reporting**:
   - Implement normalization, the 4 archetype scorers, incremental run/resume execution, and Rich/Markdown/CSV reporting.
5. **Phase 5 — Calibration & Benchmark Freeze (`v1.0`)**:
   - Run 2 reference models across all 40 tasks, inspect every discrepancy to eliminate prompt ambiguities or ground-truth errors, and lock `v1.0`.

---

## 9. Optional Final Tweaks Before Starting

Before executing Phase 1, confirm if you have preferences on any of these minor details:
1. **Specific must-include documents**: Are there any particular "boss fight" documents from `../family-tree` (beyond the 40 candidates above, e.g., `pike-il-guardianship-1874-elliott`, `adams-chancery-1889-sturgess-p371`, or `edwards-1792-nj-baptists-p69`) you definitely want swapped into the 40?
2. **`.gitignore` policy**: Should `mapping.local.json` and `results/` be gitignored by default (keeping `docs/`, `tasks/`, and `ground_truth/` tracked, or keeping `ground_truth/` private too)?
3. **Multi-page / PDF handling**: Should we keep all 40 items as single-page images (converting any selected PDF page to `.png`), or include 1–2 multi-page documents in the 40?
