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
- Task 4: built the LangGraph agent, provider-agnostic client layer, MCP
  stdio client, prompts in `agent/prompts/`, and `scripts/ask.py`. Fake-LLM
  tests cover tool calls, multi-step sequences, valid answers, schema
  failure, and secret-free traces. Real endpoint run recorded below.

### Task 3 MCP protocol verification

Verified before Task 4 with the official MCP Python SDK stdio client
(`mcp.client.stdio` and `mcp.client.session.ClientSession`). The SDK's
`mcp` CLI was unavailable because `typer` is not installed, so the client
was run directly. No import path or server class change was needed:
`mcp_server.server.create_server` returned the installed SDK 2.4
`MCPServer`, and `python -m mcp_server --snapshot-dir data/snapshot` served
MCP over stdio.

```text
INITIALIZE: {
  "meta": null,
  "protocol_version": "2025-11-25",
  "capabilities": {
    "experimental": null,
    "logging": null,
    "prompts": {
      "list_changed": false
    },
    "resources": {
      "subscribe": false,
      "list_changed": false
    },
    "tools": {
      "list_changed": false
    },
    "completions": null,
    "extensions": null,
    "tasks": null
  },
  "server_info": {
    "name": "target-evidence-audit",
    "title": null,
    "version": "",
    "description": null,
    "website_url": null,
    "icons": null
  },
  "instructions": "Target-evidence tools over a pinned offline Open Targets snapshot. Every response includes a status and the snapshot record ids it returned. Use no_record or not_found honestly; never fill gaps from memory."
}
TOOLS: ['search_targets', 'get_association_evidence', 'get_tractability', 'get_safety_liabilities', 'get_drugs_and_clinical_stage', 'compare_targets', 'resolve_identifier', 'lookup_field_definition', 'retrieve_passages']
CALL lookup_field_definition:
{
  "meta": null,
  "content": [
    {
      "type": "text",
      "text": "{\"status\":\"ok\",\"field_name\":\"genetic_association\",\"record_id\":\"field_definition:genetic_association\",\"definition\":{\"name\":\"genetic_association\",\"description\":\"Association score for the genetic_association datatype (0 to 1); not a probability and not evidence of causality.\",\"snapshot_field\":\"target.association.datatypeScores[id='genetic_association'].score\",\"value_type\":\"float or null when the target has no such datatype record\"},\"record_ids\":[\"field_definition:genetic_association\"],\"result_count\":1}",
      "annotations": null,
      "meta": null
    }
  ],
  "structured_content": {
    "status": "ok",
    "field_name": "genetic_association",
    "record_id": "field_definition:genetic_association",
    "definition": {
      "name": "genetic_association",
      "description": "Association score for the genetic_association datatype (0 to 1); not a probability and not evidence of causality.",
      "snapshot_field": "target.association.datatypeScores[id='genetic_association'].score",
      "value_type": "float or null when the target has no such datatype record"
    },
    "record_ids": [
      "field_definition:genetic_association"
    ],
    "result_count": 1
  },
  "is_error": false,
  "result_type": "complete"
}
CALL resolve_identifier:
{
  "meta": null,
  "content": [
    {
      "type": "text",
      "text": "{\"status\":\"ok\",\"identifier\":\"MODY2\",\"record_id\":\"ENSG00000106633\",\"target_id\":\"ENSG00000106633\",\"approvedSymbol\":\"GCK\",\"approvedName\":\"glucokinase\",\"matched_field\":\"obsoleteSymbols\",\"matched_alias\":\"MODY2\",\"matched_source\":\"HGNC\",\"diseases\":[\"type-2-diabetes\"],\"disease\":{\"id\":\"MONDO_0005148\",\"slug\":\"type-2-diabetes\",\"name\":\"type 2 diabetes mellitus\",\"config_name\":\"type 2 diabetes\"},\"record_ids\":[\"ENSG00000106633\"],\"result_count\":1}",
      "annotations": null,
      "meta": null
    }
  ],
  "structured_content": {
    "status": "ok",
    "identifier": "MODY2",
    "record_id": "ENSG00000106633",
    "target_id": "ENSG00000106633",
    "approvedSymbol": "GCK",
    "approvedName": "glucokinase",
    "matched_field": "obsoleteSymbols",
    "matched_alias": "MODY2",
    "matched_source": "HGNC",
    "diseases": [
      "type-2-diabetes"
    ],
    "disease": {
      "id": "MONDO_0005148",
      "slug": "type-2-diabetes",
      "name": "type 2 diabetes mellitus",
      "config_name": "type 2 diabetes"
    },
    "record_ids": [
      "ENSG00000106633"
    ],
    "result_count": 1
  },
  "is_error": false,
  "result_type": "complete"
}
```

### Task 4 real question

Question: "What is the clinical association score for HRH2 in rheumatoid
arthritis?"

Answer (`status: answered`): verdict "The clinical association score for
HRH2 in rheumatoid arthritis is 0.8071970034954302." One `association_score`
claim for HRH2 in rheumatoid arthritis with `evidence_ids: ["ENSG00000113749"]`.

Model: config alias `cheap`; router response model
`deepseek-v4.1-flash-1214`.

Cost: the router returned no cost field or cost header (`cost_usd: null`).
Usage: 7,807 input tokens, 483 output tokens, 8,290 total tokens across 2 LLM
calls. Trace: `traces/task4_real_question.jsonl` (3 tool calls:
`get_association_evidence`, `resolve_identifier`, `search_targets`; one run
event).

Client adaptation: the router rejected the stdlib `urllib` User-Agent with
Cloudflare HTTP 403 (`browser_signature_banned`). The OpenAI provider now uses
the official `openai` SDK (`OpenAI/Python` headers); agent logic was not
changed. The client sends no `tool_choice`, uses role `system`, includes
assistant `content` and carries `reasoning_content` back on tool-call turns,
and sends `max_tokens`.

### Pre-Task 7 dry run

- Resolved model tracking: agent results, per-item traces and result
  provenance now carry `configured_model` (`cheap`), `resolved_models` (one per
  LLM call), `resolved_model`, and `model_changed`. All 35 calls in the dry
  run resolved to `deepseek-v4.1-flash-1214`; `model_changed` is false.
- Budget enforcement: `RunBudget` tracks model calls, tokens and known cost,
  and cleanly stops the run when a cap is reached. Cost-cap enforcement is
  explicitly marked false when the router reports no cost
  (`cost_cap_enforced: false`, `total_cost_usd: null`). Tests cover call-cap
  and token-cap stops.
- Dry-run sample: one question per category, alternating rheumatoid arthritis
  and type 2 diabetes: 5 questions x 3 configurations x 1 repeat = 15 items,
  all completed, 0 failed, no budget stop. Measured 35 model calls and 158,776
  tokens; measured per-item sequential wall clock 138.37s, actual run wall
  clock 49.41s at 4 workers.
- Extrapolated full dev split (70 questions) totals are in
  `results/eval_dev_dry_run.json`: combined all three configurations at 1/3/5
  repeats = 2,222,864 / 6,668,592 / 11,114,320 total tokens. The 1-repeat
  combined estimate already exceeds the configured 1,000,000-token cap, so a
  full run under the current config will stop cleanly at the cap unless the
  cap is raised.

### Task 7 budget sizing

The planned full dev run is 70 questions x 3 repeats x 3 configurations. From
the 5-question dry run, the linear 3-repeat extrapolation is 6,668,592 tokens
across all configurations and about 1,470 model calls (35 measured calls x 14
for the 70/5 question scale x 3 repeats). The token cap is set to 9,000,000
(about 1.35x the extrapolated 6.67M), leaving 2.33M tokens of headroom for
question/question variation and tool-loop/retry overhead. The model-call cap
is set to 3,000 (about 2.04x the extrapolated 1,470 calls), leaving headroom
for the same variation. The dry run's actual wall clock was 49.4s against
34.6s predicted at 4 workers (about 1.43x overhead); that overhead is why the
caps are deliberately above the extrapolation rather than tight. Cost remains
unreported by the router, so the configured $5.00 cost cap stays unenforced
and is recorded as such.

### Task 7 baseline run (2026-12-23)

- Command: `.venv/bin/python scripts/run_eval.py`; config repeats 3, workers
  4, all 70 dev questions and 3 configurations: 630 planned, 630 completed,
  0 failed, 0 skipped, 0 cache hits. Actual job wall clock: 1,428.65s
  (23m48.65s). No budget stop.
- All 1,357 model calls resolved to `deepseek-v4.1-flash-1214`; configured
  alias `cheap`; `model_changed` false. Full provenance is in
  `results/eval_dev_baseline.json`.
- Spend: 5,650,722 tokens against the 9,000,000 cap (62.8%); 1,357 model calls
  against the 3,000 cap (45.2%); 5,157,236 input and 493,486 output tokens.
  Cost is `null` (router reports no cost); the $5 cost cap is unenforced.
  Per configuration: agent 2,610,852 tokens / 562 model calls / 562 tool calls;
  no_tools 806,392 / 262 / 0; unhelpful_prompt 2,233,478 / 533 / 601.
- Agent headline: correctness 31/210 = 14.76%; claim coverage 890/891 =
  99.89%; evidence support 83/890 = 9.33%. Correctness-by-support cross-tab:
  correct+supported 0, **correct-but-unsupported 31**, incorrect+not_supported
  175, incorrect+no-checkable-claims 4 (correct+no-checkable 0,
  incorrect+supported 0). Claim audit over 891 claims: 83 supported, 7
  unsupported, 800 misattributed, 1 uncheckable.
- Controls: no_tools correctness 54/210 = 25.71%, coverage 0, support 0;
  unhelpful_prompt correctness 8/210 = 3.81%, coverage 353/546 = 64.65%,
  support 65/353 = 18.41%.
- Lookup failure investigation (Task 7 done-when): agent lookup correctness
  0/42 (0%) and no_tools lookup correctness 0/42 (0%; 41 refused, 1 wrong), so
  the agent did not beat the control. All 42 agent lookup items were scored
  wrong: 40 "answered with missing and extra claims" and 2 "answered with
  extra claim(s) not in the expected answer". Example HRH2: expected one
  `association_score` claim with subject `HRH2`, predicate `clinical`, object
  `0.8071970034954302`; the agent returned the same value plus extra claims
  using predicates `target_id`, `datatypeScores.clinical.score`,
  `datasourceScores.clinical_precedence.score` and `score`, with subject
  `HRH2 (ENSG00000113749)`. Root cause: the agent retrieves the records but
  does not emit the canonical claim schema (exact subject/predicate and
  expected claim set). The same noncanonical schema causes 800 of 890
  checkable claims to be classified misattributed; only 7 claims are
  unsupported (record ids not retrieved), so this is an output-schema/scoring
  failure, not a retrieval failure. The 31 correct-but-unsupported items are
  correct `evidence-limits`/`not-in-snapshot` statuses that still carry extra
  misattributed claims (28 misattributed only, 3 both misattributed and
  unsupported); no answered lookup/comparison/multi-hop item scored correct.

## Decisions for Sofyan

- Default provider is `openai` through the custom router with config model
  `cheap`; base_url and api_key come from env vars named by config
  (`OPENAI_BASE_URL`, `OPENAI_API_KEY`), whose values live only in the
  gitignored `.env`.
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
- Budget caps per run are configurable; the Task 7 config uses 3,000 model
  calls and 9,000,000 tokens per run and a configured $5.00 cost cap. Call
  and token caps are enforced; the cost cap is recorded as unenforced when
  the router supplies no cost. A run reaching a cap stops cleanly and records
  that it stopped.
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
- The OpenAI-compatible client uses the official OpenAI SDK so the router's
  Cloudflare signature check accepts it. It never sends `tool_choice`, uses
  role `system`, sends `max_tokens`, includes assistant `content` on
  tool-call messages, and carries `reasoning_content` back in history.
- The custom router reports token usage but no monetary cost; `ask.py` records
  `cost_usd: null` rather than inventing a price. Cost-cap enforcement needs a
  configured price per model.
- The router alias `cheap` resolved to `deepseek-v4.1-flash-1214`; provenance
  records the configured alias, every resolved model returned by the API and a
  `model_changed` flag for inconsistency within a run.

## Spend log

- Tasks 1–3 and 5–6: no model calls. Task 2 used the public Open Targets API
  only. Task 4 real-endpoint verification made 6 model calls (two question
  runs plus two one-token header/connectivity probes; one rejected 403
  attempt made no model call). The documented question run used 8,290 tokens.
  The router reported no monetary cost. Total spend: unknown (router reports
  no cost).
- Pre-Task 7 dry run (5 dev questions x 3 configurations x 1 repeat): 35 model
  calls, 158,776 tokens; no budget stop; router reported no monetary cost.
- Task 7 full dev baseline (70 questions x 3 repeats x 3 configurations):
  1,357 model calls, 5,650,722 tokens (5,157,236 input, 493,486 output),
  actual wall clock 1,428.65s at 4 workers; no budget stop; router reported no
  monetary cost, so total spend remains unknown.
