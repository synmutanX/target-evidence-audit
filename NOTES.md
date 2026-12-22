# NOTES

## Log

- Task 1: initialised the repository skeleton. Created `pyproject.toml`, the
  package layout (`agent/`, `mcp_server/`, `service/`, `configs/`, `docs/`,
  `data/snapshot/`, `results/`, `traces/example/`), `.gitignore`,
  `.env.example`, `configs/default.yaml`, `.githooks/pre-commit`, and the
  supporting skeleton files. No model calls were made.
- Task 2: built the pinned snapshot `platform2609` (data release 26/09,
  API 26.9.0) from the live GraphQL API at 2026-12-22T23:08:42Z. Disease ids
  resolved by API search: `MONDO_0005148` (`type 2 diabetes mellitus`) and
  `MONDO_0008383` (`rheumatoid arthritis`). Each disease has 50 targets:
  20 high, 15 medium, 15 low. `SNAPSHOT.json` records the queries, counts,
  SHA256 checksums, CC0 1.0 licence and Buniello et al. (2025) citation.

### Task 2 snapshot evidence coverage

Counts are targets whose `association.datatypeScores` contains the evidence
type; each disease has 50 selected targets.

| Evidence type | type 2 diabetes | rheumatoid arthritis |
|---|---:|---:|
| `animal_model` | 18 | 1 |
| `clinical` | 9 | 20 |
| `genetic_association` | 50 | 37 |
| `genetic_literature` | 15 | 5 |
| `literature` | 39 | 45 |
| `rna_expression` | 1 | 9 |
| `somatic_mutation` | 6 | 0 |
- Task 3: implemented the snapshot-only MCP server on the official MCP SDK
  2.4 (`MCPServer`) with nine tools, BM25 passage retrieval, alias resolution,
  trace logging and offline tests. `mcp>=2.4,<3` is declared in
  `pyproject.toml`.
- Task 5: generated 120 deterministic questions in code from the snapshot
  (12 per category per disease; 70 dev / 50 test; question-set hash
  `84a44b0420c4d4a018052b519abeb79414a3f886e3632b7a3c5056feff3171bb`).
  Evidence plans live in `configs/default.yaml` under
  `question_generation.evidence_plans`, not in generator code.

### Task 5 question counts

| Category | type 2 diabetes | rheumatoid arthritis | Below 8 flag |
|---|---:|---:|---|
| `lookup` | 12 | 12 | none |
| `comparison` | 12 | 12 | none |
| `multi-hop` | 12 | 12 | none |
| `evidence-limits` | 12 | 12 | none |
| `not-in-snapshot` | 12 | 12 | none |

Dense cells feed lookup and comparison: type 2 diabetes
`genetic_association`; rheumatoid arthritis `literature` and `clinical`.
Sparse/empty cells feed evidence-limits and not-in-snapshot: type 2
diabetes missing `rna_expression`, `somatic_mutation` or `animal_model`;
rheumatoid arthritis missing `genetic_association` (4 questions use the 13
targets without it), `animal_model` or `somatic_mutation`; not-in-snapshot
asks for type 2 diabetes RNA expression levels and rheumatoid arthritis
somatic mutation evidence.

### Task 5 well-studied threshold check

The configured rule is `literature_record_count`:
`literatureEvidence.availableCount >= 5`. It does not rest on genetic
evidence. It separates both diseases: type 2 diabetes has 26 well-studied
and 24 little-studied targets; rheumatoid arthritis has 40 and 10. The
baseline is therefore kept; a genetic-evidence basis would have put all
50 type 2 diabetes targets in the same class.
- Task 6: implemented correctness scoring (`correct`, `wrong`, `overclaim`,
  `hallucination`, `refused`) and the evidence audit (claim coverage,
  evidence support, unsupported and misattributed counts) against fixture
  claims, traces and records. The audit uses the union of record ids returned
  in the trace and is independent of correctness scoring.

## Decisions for Sofyan

- Default provider is `google` with model `gemini-2.5-flash`, as the cheapest
  capable starting point; the key name is `GEMINI_API_KEY` and the value lives
  only in the gitignored `.env`.
- `rheumatoid arthritis` (`rheumatoid-arthritis`) is the second disease,
  alongside `type 2 diabetes` (`type-2-diabetes`).
- Targets are selected per disease by `stratified_association_bands`: 50 per
  disease across three association-score bands, 20 high `[0.5, 1]`, 15 medium
  `[0.2, 0.5)` and 15 low `[0, 0.2)`.
- A target counts as well studied when it has at least 5 literature records
  (`literature_record_count`, `min_records: 5`).
- `scripts/check_secrets.py` scans the working tree and optionally git history
  for credential patterns, skips the local `.env` file, and never prints a
  matched value.
- Budget caps per run are 500 model calls, 1,000,000 tokens and $5.00; a run
  that hits a cap stops cleanly and records that it stopped.
- Within each score band, target selection takes the highest-scoring targets
  first; selection uses `Disease.associatedTargets` with `enableIndirect: false`.
- Literature snapshot rows are capped at 3 per target-disease pair and 5 unique
  `textMiningSentences` per row; `availableCount` preserves the API total.
  Association scores and evidence-type counts use the full association rows.
- Disease resolution uses an exact case-insensitive search-name match when
  present, otherwise the top search hit; the chosen hit is recorded in
  `SNAPSHOT.json`.
- The official MCP SDK 2.x renamed `FastMCP` to `MCPServer`; the server uses
  `from mcp.server.mcpserver import MCPServer` and pins `mcp>=2.4,<3`.
- Tool responses use `status` (`ok`, `no_record`, `not_found`, `invalid`) and
  `record_ids`; every call appends a trace entry with `tool`, `arguments`,
  `status`, `record_ids` and `result_count`.
- Question evidence plans are declared per configured disease in
  `configs/default.yaml` under `question_generation.evidence_plans`, so
  `evals/questions.py` contains no disease-specific evidence table.
- Questions split 7 dev / 5 test per disease-category cell with the configured
  seed; the manifest records the full, dev and test canonical hashes.
- Checkable claim vocabulary: `association_score`,
  `literature_evidence_count`, `ranking`, `tractability`,
  `safety_liability_count` and `drug_stage_present`. Other claim types count
  toward total claims and coverage only.
- Audit classification: unsupported when `evidence_ids` is empty or any cited
  record was not returned in the trace; misattributed when all cited records
  were retrieved but at least one does not bear out the claim; otherwise
  supported. Coverage and support are computed independently of correctness.

## Spend log

- Tasks 1–3 and 5–6: no model calls. Task 2 used the public Open Targets API
  only. Total spend: $0.00.
