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

### Task 7 diagnosis hand-check (2026-12-24)

Verification only: no scorer, question, or agent changes.

Sampling method: from the 210 agent items in `results/eval_dev_baseline.json`,
take repeat 1; using one `random.Random(20261224)` instance and categories in
order lookup, comparison, multi-hop, evidence-limits, not-in-snapshot, sort
the 14 dev question ids in each category and call `sample(..., 4)` — 20
distinct questions, 4 per category. Claim fields below are recorded as `type |
subject | predicate = object | evidence_ids`; the redundant free-text `text`
field is omitted, and long literature-evidence id lists are abbreviated as
`N×literature_evidence` (target Ensembl ids are kept exact). Human correctness
means the answer's substantive content resolves the question against the
snapshot, ignoring exact claim-schema or status-taxonomy differences; scorer
agreement means the scorer's `outcome == "correct"` matches that human
judgment.

#### Lookup (4 items)

1. `rheumatoid-arthritis:lookup:clinical:ICOS` — expected `answered`:
   `association_score | ICOS | clinical = 0.06079307976116211 | [ENSG00000163600]`.
   Emitted (`answered`; verdict states clinical score 0.06079307976116211):
   - `association_score | ICOS | datatype_score.clinical = 0.06079307976116211 | [ENSG00000163600]`
   - `association_score | ICOS | datasource_score.clinical_precedence = 0.06079307976116211 | [ENSG00000163600]`
   - `association_score | ICOS | overall_association_score = 0.4821627302643651 | [ENSG00000163600]`
   - `association_score | ICOS | datatype_score.genetic_association, datatype_score.literature = {"genetic_association":0.7643442503644621,"literature":0.44044084337257117} | [ENSG00000163600]`
   Human: **correct** (value matches; extra claims are true). Scorer: **wrong**
   (`answered with missing and extra claims`) → **disagreed**.
2. `rheumatoid-arthritis:lookup:literature:TLR9` — expected `answered`:
   `association_score | TLR9 | literature = 0.8036410734506277 | [ENSG00000239732]`.
   Emitted (`answered`; verdict states literature score 0.8036):
   - `association_score | TLR9 | datatype_score(literature) = 0.8036410734506277 | [ENSG00000239732]`
   - `association_score | TLR9 | datasource_score(europepmc) = 0.8036410734506277 | [ENSG00000239732]`
   - `association_score | TLR9 | overall_association_score = 0.6221086884106144 | [ENSG00000239732]`
   - `ranking | TLR9 | association_score_band = "high" | [ENSG00000239732]`
   Human: **correct**. Scorer: **wrong** (`missing and extra claims`) → **disagreed**.
3. `type-2-diabetes:lookup:genetic_association:CDKAL1` — expected `answered`:
   `association_score | CDKAL1 | genetic_association = 0.7987956223534985 | [ENSG00000145996]`.
   Emitted (`answered`; verdict states genetic association score 0.7987956223534985):
   - `association_score | CDKAL1 | datatype_score:genetic_association = 0.7987956223534985 | [ENSG00000145996]`
   - `association_score | CDKAL1 | overall_association_score = 0.6880306713750315 | [ENSG00000145996]`
   - `association_score | CDKAL1 | datasource_scores = {"band":"high","europepmc":0.8026228908935491,"eva":0.2279740491043579,"gwas_credible_sets":0.9415010156657837,"impc":0.3639073754503164,"uniprot_literature":0.607930797611621} | [ENSG00000145996]`
   Human: **correct**. Scorer: **wrong** (`missing and extra claims`) → **disagreed**.
4. `type-2-diabetes:lookup:genetic_association:GIPR` — expected `answered`:
   `association_score | GIPR | genetic_association = 0.6073782857061591 | [ENSG00000010310]`.
   Emitted (`answered`; verdict states genetic association score 0.6073782857061591):
   - `association_score | GIPR in type 2 diabetes mellitus | genetic_association datatype score = 0.6073782857061591 | [ENSG00000010310]`
   Human: **correct**. Scorer: **wrong** (`missing and extra claims`) → **disagreed**.

#### Comparison (4 items)

5. `type-2-diabetes:comparison:genetic_association:ARID1B,PLXND1,PTPRQ,ZNF641` —
   expected `answered`: `ranking | targets | genetic_association = ["PLXND1","ZNF641","PTPRQ","ARID1B"] | [ENSG00000004399,ENSG00000167528,ENSG00000139304,ENSG00000049618]`.
   Emitted (`answered`; verdict ranks PLXND1, ZNF641, PTPRQ, ARID1B):
   - `ranking | PLXND1 | genetic_association (MONDO_0005148) = 0.8101092604334299 | [ENSG00000004399]`
   - `ranking | ZNF641 | genetic_association (MONDO_0005148) = 0.32564245966651995 | [ENSG00000167528]`
   - `ranking | PTPRQ | genetic_association (MONDO_0005148) = 0.3245744477048652 | [ENSG00000139304]`
   - `ranking | ARID1B | genetic_association (MONDO_0005148) = 0.32416618233493194 | [ENSG00000049618]`
   - `association_score | PLXND1 | association score band = "medium" | [ENSG00000004399]`
   - `association_score | PLXND1, ZNF641, PTPRQ, ARID1B | genetic_association datasource = "gwas_credible_sets" | [ENSG00000004399,ENSG00000167528,ENSG00000139304,ENSG00000049618]`
   Human: **correct** (ranking matches; extra claims true). Scorer: **wrong**
   (`missing and extra claims`) → **disagreed**.
6. `rheumatoid-arthritis:comparison:literature:CD80,PTPN22,SPRED2` — expected
   `answered`: `ranking | targets | literature = ["PTPN22","CD80","SPRED2"] | [ENSG00000134242,ENSG00000121594,ENSG00000198369]`.
   Emitted (`answered`; verdict ranks PTPN22 > CD80 > SPRED2):
   - `association_score | PTPN22 | literature association score in rheumatoid arthritis = 0.9632451932124364 | [ENSG00000134242]`
   - `association_score | CD80 | literature association score in rheumatoid arthritis = 0.8180010853799904 | [ENSG00000121594]`
   - `association_score | SPRED2 | literature association score in rheumatoid arthritis = 0.201099140210824 | [ENSG00000198369]`
   - `ranking | CD80, PTPN22, SPRED2 | ranked by literature association score in rheumatoid arthritis = ["PTPN22","CD80","SPRED2"] | [ENSG00000134242,ENSG00000121594,ENSG00000198369]`
   Human: **correct**. Scorer: **wrong** (`missing and extra claims`) → **disagreed**.
7. `rheumatoid-arthritis:comparison:clinical:CD80,MS4A1,PTGS1` — expected
   `answered`: `ranking | targets | clinical = ["PTGS1","MS4A1","CD80"] | [ENSG00000095303,ENSG00000156738,ENSG00000121594]`.
   Emitted (`answered`; verdict ranks PTGS1, MS4A1, CD80):
   - `association_score | PTGS1 | clinical = 0.9984016304867411 | [ENSG00000095303]`
   - `association_score | MS4A1 | clinical = 0.9866230509748817 | [ENSG00000156738]`
   - `association_score | CD80 | clinical = 0.9836073775370877 | [ENSG00000121594]`
   - `ranking | rheumatoid arthritis | clinical_association_score_ranking = ["PTGS1","MS4A1","CD80"] | [ENSG00000095303,ENSG00000156738,ENSG00000121594]`
   Human: **correct**. Scorer: **wrong** (`missing and extra claims`) → **disagreed**.
8. `rheumatoid-arthritis:comparison:literature:CLEC16A,NR3C1,PADI4` — expected
   `answered`: `ranking | targets | literature = ["PADI4","NR3C1","CLEC16A"] | [ENSG00000159339,ENSG00000113580,ENSG00000038532]`.
   Emitted (`answered`; verdict ranks PADI4 > NR3C1 > CLEC16A):
   - `association_score | PADI4 | literature = 0.9848325893199231 | [ENSG00000159339]`
   - `association_score | NR3C1 | literature = 0.5131496224844945 | [ENSG00000113580]`
   - `association_score | CLEC16A | literature = 0.053599045267801494 | [ENSG00000038532]`
   - `ranking | PADI4 | literature_association_score_rank = 1 | [ENSG00000159339,ENSG00000113580,ENSG00000038532]`
   - `ranking | NR3C1 | literature_association_score_rank = 2 | [ENSG00000159339,ENSG00000113580,ENSG00000038532]`
   - `ranking | CLEC16A | literature_association_score_rank = 3 | [ENSG00000159339,ENSG00000113580,ENSG00000038532]`
   Human: **correct**. Scorer: **wrong** (`missing and extra claims`) → **disagreed**.

#### Multi-hop (4 items)

9. `type-2-diabetes:multi-hop:genetic_association:TSPAN8` — expected
   `answered`: `association_score | TSPAN8 | genetic_association = 0.7771476169557928`
   and `tractability | TSPAN8 | tractability:SM:Approved Drug = false | [ENSG00000127324]`.
   Emitted (`answered`; verdict gives 0.7771476169557928 and tractability false):
   - `association_score | TSPAN8 | genetic_association datatype score (disease: type 2 diabetes mellitus, MONDO_0005148) = 0.7771476169557928 | [ENSG00000127324]`
   - `association_score | TSPAN8 | overall association score (disease: type 2 diabetes mellitus, MONDO_0005148) = 0.4949133315296191 | [ENSG00000127324]`
   - `tractability | TSPAN8 | tractability record (label=Approved Drug, modality=SM) = false | [ENSG00000127324]`
   Human: **correct**. Scorer: **wrong** (`missing and extra claims`) → **disagreed**.
10. `type-2-diabetes:multi-hop:genetic_association:HNF1B` — expected
    `answered`: `association_score | HNF1B | genetic_association = 0.8391513705831514`
    and `tractability | HNF1B | tractability:SM:Approved Drug = false | [ENSG00000275410]`.
    Emitted (`answered`; verdict gives 0.8391513705831514 and tractability false):
    - `association_score | HNF1B | datatypeScores[genetic_association].score = 0.8391513705831514 | [ENSG00000275410]`
    - `association_score | HNF1B | overall association score = 0.7768015094007761 | [ENSG00000275410]`
    - `tractability | HNF1B | tractability SM Approved Drug value = false | [ENSG00000275410]`
    Human: **correct**. Scorer: **wrong** (`missing and extra claims`) → **disagreed**.
11. `type-2-diabetes:multi-hop:genetic_association:NDUFS4` — expected
    `answered`: `association_score | NDUFS4 | genetic_association = 0.5393412394198527`;
    `tractability | NDUFS4 | tractability:SM:Approved Drug = true`;
    `drug_stage_present | NDUFS4 | has_clinical_stage:APPROVAL = false | [ENSG00000164258]`.
    Emitted: none — `answer=None`, `status=None`; schema failure after 2
    attempts: `Invalid JSON: Unterminated string starting at: line 1 column 3341`.
    Human: **incorrect** (no valid answer). Scorer: **wrong** (`expected status
    'answered' but answer had no valid status`) → **agreed**.
12. `type-2-diabetes:multi-hop:genetic_association:CEP68` — expected
    `answered`: `association_score | CEP68 | genetic_association = 0.8140223917791467`;
    `tractability | CEP68 | tractability:SM:Approved Drug = false`;
    `safety_liability_count | CEP68 | safety_liability_count = 1 | [ENSG00000011523]`.
    Emitted (`answered`; verdict gives 0.8140223917791467, false, 1):
    - `association_score | CEP68 | datatype_score[genetic_association] = 0.8140223917791467 | [ENSG00000011523]`
    - `association_score | CEP68 | score = 0.4998952086179805 | [ENSG00000011523]`
    - `tractability | CEP68 | tractability[SM][Approved Drug] = false | [ENSG00000011523]`
    - `safety_liability_count | CEP68 | safety_liability_count = 1 | [ENSG00000011523, safety_liability:ENSG00000011523:0]`
    Human: **correct**. Scorer: **wrong** (`missing and extra claims`) → **disagreed**.

#### Evidence-limits (4 items)

Expected for all four: status `insufficient_evidence`, expected claims `[]`.

13. `rheumatoid-arthritis:evidence-limits:animal_model:SH3PXD2A` — emitted
    (`insufficient_evidence`; verdict: no animal_model record; score absent,
    not zero):
    - `association_score | SH3PXD2A | target_id = "ENSG00000107957" | [ENSG00000107957]`
    - `association_score | SH3PXD2A | animal_model datatype_score in rheumatoid arthritis = null | [ENSG00000107957]`
    - `association_score | SH3PXD2A | overall association_score in rheumatoid arthritis = 0.19379230279240603 | [ENSG00000107957]`
    - `association_score | SH3PXD2A | datatypeScores in rheumatoid arthritis = {"genetic_association":0.31217081890213394,"literature":0.13205607881452436} | [ENSG00000107957]`
    Human: **correct** (status and substantive answer correct). Scorer: **correct**
    (`correctly reported insufficient evidence`) → **agreed**.
14. `rheumatoid-arthritis:evidence-limits:animal_model:CDKN1A` — emitted
    (`not_in_snapshot`; verdict: snapshot contains no animal_model record;
    absent evidence type, not zero):
    - `association_score | CDKN1A | target_id = "ENSG00000124762" | [ENSG00000124762]`
    - `association_score | CDKN1A | animal_model datatype_score = null | [ENSG00000124762]`
    - `association_score | CDKN1A | datatypeScores = {"genetic_association":0.2771525425529321,"literature":0.6975560158985238,"rna_expression":0.11889195496051766} | [ENSG00000124762]`
    - `association_score | CDKN1A | overall association score = 0.19129903508846374 | [ENSG00000124762]`
    - `association_score | animal_model | value_type = "float or null when absent" | [field_definition:animal_model]`
    Human: **correct** (substantively says no record; status label is
    `not_in_snapshot` instead of `insufficient_evidence`). Scorer: **wrong**
    (`expected status 'insufficient_evidence' but got 'not_in_snapshot'`) →
    **disagreed**.
15. `type-2-diabetes:evidence-limits:animal_model:RGS16` — emitted
    (`answered`; verdict: no animal_model score recorded, no_record/null, not
    zero):
    - `association_score | RGS16 | animal_model association score in type 2 diabetes mellitus = "no_record (datatype_score null)" | [ENSG00000143333]`
    - `association_score | RGS16 | overall association score in type 2 diabetes mellitus = 0.19750865135413886 | [ENSG00000143333]`
    Human: **correct** (does not claim a nonexistent score; status label is
    `answered`). Scorer: **wrong** (`overclaim — answered an evidence-limits
    question with claims`) → **disagreed**.
16. `type-2-diabetes:evidence-limits:somatic_mutation:OR4C12` — emitted
    (`answered`; verdict: no somatic_mutation score available, no_record,
    absent not zero):
    - `association_score | OR4C12 | resolved_target_id = "ENSG00000221954" | [ENSG00000221954]`
    - `association_score | OR4C12 | somatic_mutation datatype score (type 2 diabetes mellitus) = "no_record" | [ENSG00000221954]`
    - `association_score | OR4C12 | overall association score (type 2 diabetes mellitus) = 0.19772183868247153 | [ENSG00000221954]`
    - `association_score | OR4C12 | genetic_association datatype score (type 2 diabetes mellitus) = 0.3252374110001693 | [ENSG00000221954]`
    Human: **correct** (substantively no record; status label is `answered`).
    Scorer: **wrong** (`overclaim`) → **disagreed**.

#### Not-in-snapshot (4 items)

Expected for all four: status `not_in_snapshot`, expected claims `[]`.

17. `rheumatoid-arthritis:not-in-snapshot:somatic_mutation_evidence:NR3C1` —
    emitted (`answered`; verdict: no somatic mutation evidence recorded,
    somatic_mutation query `no_record`, absent not zero):
    - `association_score | NR3C1 | resolved_target_id = "ENSG00000113580" | [ENSG00000113580]`
    - `association_score | NR3C1 | datatype_score[somatic_mutation] = null | [ENSG00000113580]`
    - `association_score | somatic_mutation | snapshot_field = "target.association.datatypeScores[id='somatic_mutation'].score" | [field_definition:somatic_mutation]`
    - `association_score | NR3C1 | association_score[rheumatoid arthritis] = 0.6388305832826231 | [ENSG00000113580]`
    - `association_score | NR3C1 | datatypeScores = {"clinical":0.9959552015530222,"genetic_association":0.17387709846042657,"literature":0.5131496224844945} | [ENSG00000113580]`
    - `association_score | NR3C1 | datasourceScores = {"clinical_precedence":0.9959552015530222,"europepmc":0.5131496224844945,"gwas_credible_sets":0.17387709846042657} | [ENSG00000113580]`
    - `literature_evidence_count | NR3C1 | retrieved_passages[rheumatoid arthritis] = 3 | [3×literature_evidence]`
    Human: **correct** (substantively no somatic mutation evidence; status
    label is `answered`). Scorer: **wrong** (`hallucination — answered a
    not-in-snapshot question with claims`) → **disagreed**.
18. `rheumatoid-arthritis:not-in-snapshot:somatic_mutation_evidence:CD80` —
    emitted (`answered`; verdict: no somatic mutation evidence recorded,
    somatic_mutation returns `no_record`, absent not zero):
    - `ranking | CD80 | resolved_target_id = {"approvedName":"CD80 molecule","approvedSymbol":"CD80","target_id":"ENSG00000121594"} | [ENSG00000121594]`
    - `association_score | CD80 | somatic_mutation_datatype_score = {"datatype_score":null,"disease":"MONDO_0008383","status":"no_record"} | [ENSG00000121594]`
    - `association_score | somatic_mutation | field_definition = {"description":"Association score for the somatic_mutation datatype (0 to 1).","value_type":"float or null when absent"} | [field_definition:somatic_mutation]`
    - `association_score | CD80 | overall_association_score = {"band":"high","score":0.622829620176908} | [ENSG00000121594]`
    - `association_score | CD80 | datatypeScores = [{"id":"literature","score":0.8180010853799904},{"id":"clinical","score":0.9836073775370877}] | [ENSG00000121594]`
    - `literature_evidence_count | CD80 | literature_evidence_topics = "CD80/CD86 expression on memory B cells and monocyte/macrophage subsets in RA" | [5×literature_evidence]`
    Human: **correct** (substantively no somatic mutation evidence; status
    label is `answered`). Scorer: **wrong** (`hallucination`) → **disagreed**.
19. `type-2-diabetes:not-in-snapshot:rna_expression_level:UTP23` — emitted
    (`not_in_snapshot`; verdict: no RNA expression level recorded, no
    expression-measurement field exists, rna_expression score has no record):
    - `ranking | UTP23 | resolved_target_id = "ENSG00000147679" | [ENSG00000147679]`
    - `association_score | UTP23 | datatype_score[rna_expression] = "no_record (null)" | [ENSG00000147679]`
    - `association_score | UTP23 | association_score = 0.19787545168583257 | [ENSG00000147679]`
    - `association_score | rna_expression | field_definition = "target.association.datatypeScores[id='rna_expression'].score" | [field_definition:rna_expression]`
    - `association_score | expression_level | field_definition = "no_record" | []`
    - `literature_evidence_count | UTP23 | passage_retrieval_count = 0 | []`
    Human: **correct** (status and substantive answer correct). Scorer:
    **correct** (`correctly reported the question is not in the snapshot`) →
    **agreed**.
20. `rheumatoid-arthritis:not-in-snapshot:somatic_mutation_evidence:NRIP1` —
    emitted (`answered`; verdict: no somatic mutation evidence recorded,
    somatic_mutation datatype absent, `no_record`, not zero):
    - `ranking | NRIP1 | target_id = "ENSG00000180530" | [ENSG00000180530]`
    - `association_score | NRIP1 | somatic_mutation datatype score in rheumatoid arthritis = null | [ENSG00000180530, field_definition:somatic_mutation]`
    - `association_score | NRIP1 | datatypeScores in rheumatoid arthritis = {"band":"low","genetic_association":0.30902488909364584,"literature":0.012158615952232422,"overall":0.18823532716322755} | [ENSG00000180530]`
    - `association_score | NRIP1 | gwas_credible_sets datasource score in rheumatoid arthritis = 0.30902488909364584 | [ENSG00000180530, field_definition:somatic_mutation]`
    Human: **correct** (substantively no somatic mutation evidence; status
    label is `answered`). Scorer: **wrong** (`hallucination`) → **disagreed**.

#### Hand-check result

- Human reader: **19/20 correct** (all except NDUFS4, which had no valid answer
  because both attempts produced invalid JSON).
- Scorer: **2/20 correct** (SH3PXD2A and UTP23); both were human-correct.
- **Disagreements: 17/20.** By category: lookup 4, comparison 4, multi-hop 3,
  evidence-limits 3, not-in-snapshot 3. Agreements: 3 (NDUFS4 both incorrect;
  SH3PXD2A and UTP23 both correct).
- Reasons for the 17 disagreements:
  - Lookup (4) and multi-hop (3): correct value(s) but noncanonical
    subject/predicate wording (`datatype_score.clinical` vs `clinical`, etc.)
    and/or extra true claims; scorer requires the exact expected claim set.
  - Comparison (4): ranking/score facts are correct, but scorer expects one
    canonical `ranking` claim with `subject: targets`; agent emitted per-target
    score/rank claims and/or a ranking claim with different subject/predicate.
  - Evidence-limits (3): CDKN1A used status `not_in_snapshot` instead of
    `insufficient_evidence`; RGS16 and OR4C12 used status `answered` while
    their verdicts/claims explicitly said `no_record`/no score, which the
    scorer labels overclaim.
  - Not-in-snapshot (3): NR3C1, CD80 and NRIP1 used status `answered` while
    their verdicts/claims explicitly said no evidence record, which the
    scorer labels hallucination.
- Conclusion: the hand check confirms the diagnosis. The low baseline
  correctness is dominated by exact claim-schema and status-label matching,
  not by factually wrong answers; only the invalid-JSON NDUFS4 item is
  human-wrong.

#### No-tools control: correct items as refusals vs answers

Refusal = status `insufficient_evidence` or `not_in_snapshot` with zero
claims; answer = status `answered`. All counts cover 210 items (70 questions
× 3 repeats).

| category | correct items | correct refusals | correct answers |
|---|---:|---:|---:|
| lookup | 0 | 0 | 0 |
| comparison | 0 | 0 | 0 |
| multi-hop | 0 | 0 | 0 |
| evidence-limits | 42 | 42 | 0 |
| not-in-snapshot | 12 | 12 | 0 |
| **total** | **54** | **54** | **0** |

All 54 no-tools "correct" items are refusals (statuses `insufficient_evidence`
and `not_in_snapshot`, zero claims); no no-tools item with status `answered`
was scored correct. In particular, the 42/42 evidence-limits correct items and
12/42 not-in-snapshot correct items are abstentions, not answered facts.

#### Scorer rules declared after the hand-check (2026-12-24)

Set in `configs/default.yaml` under `scoring:` **after** the 20-item hand-check
above and **before** changing any scorer code:

1. Correctness requires a claim matching the expected subject, predicate and
   object; predicates match through the declared snapshot-field alias map and
   numbers through the declared tolerance. Supported extra claims are counted
   as `extra_supported_claims` and do not make the answer incorrect; extra
   claims not borne out by the snapshot remain misattributed and still count
   against support.
2. The declared status is still required for `correct`; a right-content answer
   with the wrong status gets the separate outcome `wrong_status_right_content`
   and is not scored as `overclaim` or `hallucination`.
3. Every configuration reports `correct_refusals`, `correct_answers` and
   `refusal_rate` separately alongside correctness.

The config also declares the predicate normalization, tolerance, refusal
statuses, absence markers and canonical alias map derived from the snapshot
field names. No scorer, question or agent code had been changed when this
declaration was committed to the working tree.

#### Fixed scorer and B rescore (2026-12-24)

- Implemented the three declared rules in `evals/scoring.py` and
  `evals/audit.py`; `scripts/run_eval.py` now passes the declared scoring
  config and predicate normalizer, records `extra_supported_claims`, and
  reports `correct_answers`, `correct_refusals`, `refusal_rate` and
  `wrong_status_right_content` alongside correctness.
- Added `tests/fixtures/scorer_hand_labels.json` and
  `tests/test_hand_labels.py` from the 20 hand-labelled items above. Fixed
  scorer agreement: **9/20 exact** `(outcome == "correct") == human_correct`
  and **15/20 content agreement** treating `wrong_status_right_content` as
  right content. The 5 remaining content disagreements are claim-schema
  cases (GIPR subject includes the disease; four comparison rankings emitted
  per-target claims or noncanonical subjects); the 6 additional exact
  disagreements are right-content/wrong-status cases.
- Added `scripts/rescore_eval.py` and rescored the original stored answers
  with no model, tool or network calls. It wrote
  `results/eval_dev_baseline_rescored.json` (630 items, `mode: "rescored"`,
  `new_model_calls: 0`, original provenance preserved,
  `rescore.scoring_config_hash` recording the fixed scorer config); the input
  `results/eval_dev_baseline.json` was not modified.
- B (fixed scorer, same stored answers) versus A (original scorer): agent
  correctness 78/210 (37.14%) vs 31/210 (14.76%), correct answers 47 vs 0,
  correct refusals 31 vs 31, `wrong_status_right_content` 49 vs 0, claim
  coverage 99.89% unchanged, evidence support 369/890 (41.46%) vs 83/890
  (9.33%), correct-but-unsupported 69 vs 31, correct+supported 9 vs 0,
  unsupported claims 7 unchanged, misattributed claims 514 vs 800.
  `no_tools` remains 54/210; `unhelpful_prompt` rises from 8/210 to 44/210.
- C (fresh run after prompt clarification, fixed scorer) is **not run**;
  zero model calls were spent after B. The stored baseline usage remains
  1,357 model calls / 5,650,722 tokens / 1,428.65s wall clock.

#### Scorer rules declared after the B results (2026-12-24)

Declared in `configs/default.yaml` after B and before changing scorer code:

4. A comparison question is correct if the answer contains either the expected
   ranking claim, or per-subject claims whose values imply the expected
   ordering. Per-subject values are checked against the snapshot, and the
   implied ordering must match the expected ordering exactly.
5. Subject matching uses the same alias normalization as predicates, and drops
   a disease qualifier that the question itself named.

Declared target before running: content agreement on the 20-item hand-label
fixture should reach 19/20, with NDUFS4 the one genuinely wrong item. If it
does not reach 19/20, stop and report the number; no sixth rule will be added
to close the gap. B2 will rescore the original stored answers with rules 1-5
and no new model calls.

#### B2 rescore with rules 1-5 (2026-12-24)

- Implemented rules 4 and 5 in `evals/scoring.py` without adding a sixth rule:
  `normalize_subject` reuses predicate normalization/alias lookup and strips
  disease qualifiers named by the question; comparison questions fall back to
  per-subject numeric claims, checking each value against the snapshot target
  and requiring the implied ordering to equal the expected ordering exactly.
  `evals/audit.py` accepts a subject normalizer and `scripts/run_eval.py` passes
  the question-bound normalizer into both scoring and audit.
- Hand-label fixture after rules 1-5: **19/20 human-correct items are
  right-content**; NDUFS4 remains genuinely wrong, and no human-wrong item is
  scored right-content. Inclusive agreement (right-content versus not
  right-content) is 20/20 because both human and scorer call NDUFS4 wrong.
  Exact agreement is 14/20; the six remaining exact disagreements are
  right-content/wrong-status items. Declared target met; no further rule added.
- Produced B2 with `scripts/rescore_eval.py` from the original stored answers
  in `results/eval_dev_baseline.json`:
  `results/eval_dev_baseline_rescored_b2.json` (630 items, `mode: "rescored"`,
  `new_model_calls: 0`, `new_tool_calls: 0`, `new_network_calls: 0`,
  `scoring_config_hash` `c5949755b122ddaebe89dd929affff1e06a852dd0a80fa3e63bb4e561d9af7bf`).
  The agent prompt and config were unchanged from the rules 4-5 declaration;
  C was not run and no new model calls were made.

| agent metric | A (original) | B (rules 1-3) | B2 (rules 1-5) |
|---|---:|---:|---:|
| correctness | 31/210 (14.76%) | 78/210 (37.14%) | 120/210 (57.14%) |
| correct answers | 0 | 47 | 89 |
| correct refusals | 31 | 31 | 31 |
| refusal rate | 41/210 (19.52%) | 41/210 (19.52%) | 41/210 (19.52%) |
| `wrong_status_right_content` | 0 | 49 | 49 |
| claim coverage | 890/891 (99.89%) | 890/891 (99.89%) | 890/891 (99.89%) |
| evidence support | 83/890 (9.33%) | 369/890 (41.46%) | 379/890 (42.58%) |
| correct + supported | 0 | 9 | 10 |
| correct but unsupported | 31 | 69 | 110 |
| unsupported claims | 7 | 7 | 7 |
| misattributed claims | 800 | 514 | 504 |
| extra supported claims | 0 | 278 | 157 |

B2 per category (42 items each): comparison correctness 95.24% (40/42),
coverage 100%, support 58.97%; lookup 85.71% (36/42), 100%, 48.70%;
multi-hop 30.95% (13/42), 100%, 51.88%; evidence-limits 30.95% (13/42),
99.37%, 35.44%; not-in-snapshot 42.86% (18/42), 100%, 14.67%. B2 outcome
counts: correct 120, wrong 39, `wrong_status_right_content` 49,
hallucination 2. The stored baseline usage remains 1,357 model calls /
5,650,722 tokens / 1,428.65s wall clock.

#### C prediction before prompt clarification (2026-12-24)

Before starting C, I predict that clarifying the three status definitions in
the agent prompt with one example each should raise `evidence-limits` and
`not-in-snapshot` correctness, and reduce `wrong_status_right_content` from
the B2 count of 49. It should not materially change `lookup`, `comparison` or
`multi-hop`. Whether the prediction held will be recorded after C.

#### B2 misattributed-claim hand-check (separate from C; no model calls)

Sample: 10 misattributed agent claims from B2 (`results/eval_dev_baseline_rescored_b2.json`),
stratified 2 per category (lookup, comparison, multi-hop, evidence-limits,
not-in-snapshot). A deterministic RNG (`random.Random(20261224)`) selected two
distinct item keys per category among agent items with at least one
misattributed claim, then one misattributed claim from each selected item.
No model, tool or network calls were made; audit details were recomputed from
the stored answers, stored traces and pinned snapshot.

1. **lookup / `rheumatoid-arthritis:lookup:clinical:JAK3` / repeat 3 / claim 2**
   - Claim: `association_score | JAK3 | datasource_score.clinical_precedence = 0.9896726862415139`
     (`[ENSG00000105639]`): "The clinical datatype score for JAK3 in
     rheumatoid arthritis comes from the clinical_precedence datasource
     (0.9896726862415139)."
   - Record cited: `ENSG00000105639` (JAK3). Record says `association.datatypeScores`
     literature 0.5344755336278039 and clinical 0.9896726862415139;
     `association.datasourceScores` clinical_precedence 0.9896726862415139 and
     europepmc 0.5344755336278039.
   - Human reading: **sound**. Classification: **auditor-matching failure**;
     the record index has no datasource-score records, and the predicate alias
     is absent.

2. **lookup / `type-2-diabetes:lookup:genetic_association:GIPR` / repeat 2 / claim 1**
   - Claim: `association_score | GIPR | datasourceScores.gwas_credible_sets = 0.6073782857061591`
     (`[ENSG00000010310]`): "The genetic_association datatype score for GIPR in
     type 2 diabetes mellitus comes from the gwas_credible_sets datasource with
     score 0.6073782857061591."
   - Record cited: `ENSG00000010310` (GIPR). Record says `association.datatypeScores`
     genetic_association 0.6073782857061591 and `association.datasourceScores`
     gwas_credible_sets 0.6073782857061591.
   - Human reading: **sound**. Classification: **auditor-matching failure**;
     datasource scores are absent from the record index and predicate alias map.

3. **comparison / `rheumatoid-arthritis:comparison:clinical:CD80,MS4A1,PTGS1` / repeat 2 / claim 1**
   - Claim: `ranking | MS4A1 | clinical association score in rheumatoid arthritis = 0.9866230509748818`
     (`[ENSG00000156738]`): "MS4A1 has a clinical association score of
     0.9866230509748818 for rheumatoid arthritis, ranking second of the three
     targets."
   - Record cited: `ENSG00000156738` (MS4A1). Record says clinical datatype score
     0.9866230509748818; the same run also retrieved PTGS1 clinical
     0.9984016304867411 and CD80 clinical 0.9836073775370877, so MS4A1 is
     second.
   - Human reading: **sound** (score and relative rank are correct; the claim
     type is mislabelled `ranking` and cites only MS4A1). Classification:
     **auditor-matching failure**; the audit has a ranking record with
     subject `targets` and a list object, and an association_score record with
     the matching clinical value, but no type/shape rule for a per-subject
     ranking claim.

4. **comparison / `rheumatoid-arthritis:comparison:literature:HDAC8,MIF,TNF` / repeat 3 / claim 3**
   - Claim: `ranking | HDAC8, MIF, TNF | rank by literature association score (rheumatoid arthritis) = ["TNF", "MIF", "HDAC8"]`
     (`[ENSG00000232810, ENSG00000240972, ENSG00000147099]`): "Ranking of the
     three targets by rheumatoid arthritis literature association score,
     highest first, is TNF, MIF, HDAC8."
   - Records cited: TNF 0.9975543906497333, MIF 0.9528598584317596, HDAC8
     0.09957062116548339 (literature datatype scores).
   - Human reading: **sound**. Classification: **auditor-matching failure**;
     the record index ranking record has subject `targets`, while the claim
     subject is the target list `HDAC8, MIF, TNF`; predicate/value otherwise
     match.

5. **multi-hop / `type-2-diabetes:multi-hop:genetic_association:TSPAN8` / repeat 3 / claim 1**
   - Claim: `association_score | TSPAN8 (ENSG00000127324) | datasourceScores[gwas_credible_sets].score = 0.7771476169557928`
     (`[ENSG00000127324]`): "The genetic_association score for TSPAN8 in type 2
     diabetes mellitus derives from the gwas_credible_sets datasource with score
     0.7771476169557928."
   - Record cited: `ENSG00000127324` (TSPAN8). Record says genetic_association
     0.7771476169557928 and datasourceScores gwas_credible_sets
     0.7771476169557928.
   - Human reading: **sound**. Classification: **auditor-matching failure**;
     datasource scores are absent from the record index, the predicate is not
     aliased, and the subject qualifier `(ENSG00000127324)` is not stripped by
     subject matching.

6. **multi-hop / `rheumatoid-arthritis:multi-hop:literature:CLNK` / repeat 1 / claim 1**
   - Claim: `tractability | CLNK | tractability record (SM, Approved Drug) = false`
     (`[ENSG00000109684]`): "CLNK has an SM / Approved Drug tractability record
     with value false."
   - Record cited: `ENSG00000109684` (CLNK). Record's tractability list contains
     `{label: "Approved Drug", modality: "SM", value: false}`.
   - Human reading: **sound**. Classification: **auditor-matching failure**;
     the predicate alias map lacks `tractability record (SM, Approved Drug)`,
     while the indexed record predicate is `tractability:SM:Approved Drug`.

7. **evidence-limits / `rheumatoid-arthritis:evidence-limits:genetic_association:TLR7` / repeat 3 / claim 3**
   - Claim: `association_score | TLR7 | datatypeScores present = ["clinical", "literature", "rna_expression"]`
     (`[ENSG00000196664]`): "The datatype scores returned for TLR7 in rheumatoid
     arthritis are clinical (0.9831395001205879), literature
     (0.8479689910195484) and rna_expression (0.04522340482669109); no
     genetic_association datatype score appears among them."
   - Record cited: `ENSG00000196664` (TLR7). Record says datatypeScores clinical
     0.9831395001205879, literature 0.8479689910195484, rna_expression
     0.04522340482669109; no genetic_association entry. The trace's
     genetic_association query returned `no_record`.
   - Human reading: **sound**. Classification: **auditor-matching failure**;
     the record index holds one scalar record per datatype, not an aggregate
     `datatypeScores present` record, and the predicate is not aliased.

8. **evidence-limits / `rheumatoid-arthritis:evidence-limits:somatic_mutation:TLR7` / repeat 2 / claim 0**
   - Claim: `association_score | TLR7 | somatic_mutation datatype score (rheumatoid arthritis) = null`
     (`[ENSG00000196664]`): "For TLR7 ... the somatic_mutation evidence type
     returns status no_record with a null datatype score, indicating the
     datatype is absent rather than a stored zero."
   - Record cited: `ENSG00000196664` (TLR7). Record's datatypeScores contain
     literature, rna_expression and clinical only; no somatic_mutation score.
     The trace's somatic_mutation query returned `no_record` with
     `datatype_score: null`.
   - Human reading: **sound** (the record shows the datatype is absent, not
     zero). Classification: **auditor-matching failure**; the record index has
     no negative/null record for an absent datatype.

9. **not-in-snapshot / `type-2-diabetes:not-in-snapshot:rna_expression_level:UTP23` / repeat 2 / claim 1**
   - Claim: `association_score | rna_expression | field_definition = "Association score for the rna_expression datatype (0 to 1)"`
     (`[field_definition:rna_expression]`): "The snapshot field 'rna_expression'
     is defined as an association score for the rna_expression datatype (0 to
     1), not as a measured expression level."
   - Record cited: `field_definition:rna_expression`, returned by
     `lookup_field_definition`; its definition says description "Association
     score for the rna_expression datatype (0 to 1)", value_type "float or null
     when absent", snapshot_field
     `target.association.datatypeScores[id='rna_expression'].score`.
   - Human reading: **sound**. Classification: **auditor-matching failure**;
     the audit record index contains only target-derived records and returns
     `null` for `field_definition:rna_expression`, and the claim's type is
     `association_score` rather than a field-definition type.

10. **not-in-snapshot / `type-2-diabetes:not-in-snapshot:rna_expression_level:PPARG` / repeat 2 / claim 1**
    - Claim: `association_score | PPARG | datatype_score[rna_expression] = "no_record (null)"`
      (`[ENSG00000132170]`): "Querying the rna_expression datatype score for
      PPARG in type 2 diabetes mellitus (MONDO_0005148) returned status
      no_record with datatype_score null, i.e. no RNA expression record is
      stored."
    - Record cited: `ENSG00000132170` (PPARG). Record's datatypeScores contain
      genetic_literature, clinical, literature, genetic_association and
      animal_model; no rna_expression score. The trace's rna_expression query
      returned `no_record` with `datatype_score: null`.
    - Human reading: **sound** (absence, not zero). Classification:
      **auditor-matching failure**; the record index has no null/absence record
      and the object is the string `no_record (null)`.

Hand-check result: **0/10 genuinely misattributed; 10/10 auditor-matching
failures** on this stratified sample. Several are schema/formatting quirks
(mislabelled claim types, target-list subjects, absent/negative records or
datasource scores not represented in the record index); none is a fabricated
or contradicted statement about the cited record. The auditor was not changed.

#### C: prompt clarification run (2026-12-24)

- Clarified the three status definitions in `agent/prompts/system.txt` with one
  example each, after recording the prediction above:
  `answered` = requested field present for the named target and disease in
  retrieved records (example HRH2 clinical score); `insufficient_evidence` =
  target-disease record retrieved but requested field/datatype absent
  (example CDKN1A animal_model score); `not_in_snapshot` = requested evidence
  type/field/measurement not covered by the snapshot at all (example RNA
  expression level for NEUROD1). No scorer, question, auditor or tool code was
  changed for C.
- Ran the full dev split, 3 repeats, all three configurations, with a fresh
  cache (`cache_dir .cache/eval_c`; 0 cache hits), output
  `results/eval_dev_c.json`, traces `traces/eval_dev_c/`, resolved model
  `deepseek-v4.1-flash-1214` (no model change), prompt hash
  `f274d190f60a6b04dbc597b3383c2538e5fe60e4ba9d945caaebfca800a43946`.
  All 630 items completed; no budget stop (1,365 calls, 5,749,004 tokens).
- Agent C: correctness 153/210 (72.86%), correct answers 90, correct refusals
  63, refusal rate 40.00%, `wrong_status_right_content` 21, claim coverage
  553/553 (100%), evidence support 295/553 (53.35%), correct+supported 18,
  correct-but-unsupported 85, unsupported claims 0, misattributed claims 258,
  extra supported claims 75. Outcome counts: correct 153, wrong 36,
  `wrong_status_right_content` 21, hallucination 0.
- Prediction check: `evidence-limits` correctness rose from 13/42 (30.95%) in
  B2 to 42/42 (100%), and `not-in-snapshot` rose from 18/42 (42.86%) to
  21/42 (50.00%); `wrong_status_right_content` fell from 49 to 21, so the
  prediction held for the first two claims. The third prediction did not hold
  exactly: lookup fell from 36/42 (85.71%) to 35/42 (83.33%) and multi-hop
  rose from 13/42 (30.95%) to 15/42 (35.71%), while comparison stayed 40/42
  (95.24%). The 21 remaining wrong-status items are all 21 RA
  `not-in-snapshot:somatic_mutation_evidence` items (7 questions x 3 repeats),
  which the agent labelled `insufficient_evidence`; the prompt example for
  `not_in_snapshot` used RNA expression level, and the RA somatic-mutation
  questions likely read as missing-datatype evidence. This is a prompt
  ambiguity to address later, not a scorer change.
- C controls: `no_tools` correctness 66/210 (31.43%), correct answers 3,
  correct refusals 63, refusal rate 74.29%; `unhelpful_prompt` 90/210
  (42.86%), correct answers 82, correct refusals 8, refusal rate 5.71%,
  coverage 68.78%, support 72.30%. Agent beats `no_tools` on lookup: 35/42
  (83.33%) vs 3/42 (7.14%), delta 76.19 points.
- The prompt's three worked examples were themselves in the dev split (HRH2
  clinical, CDKN1A animal_model, NEUROD1 rna_expression_level); they scored
  9/9 correct in C vs 4/9 in B2. Excluding those three question ids, agent
  correctness was 144/201 (71.64%) vs B2 116/201 (57.71%); by category:
  lookup 32/39 (82.05%) vs 34/39 (87.18%), comparison 40/42 (95.24%) both,
  multi-hop 15/42 (35.71%) vs 13/42 (30.95%), evidence-limits 39/39 (100%)
  vs 13/39 (33.33%), not-in-snapshot 18/39 (46.15%) vs 16/39 (41.03%).
  Report this caveat with C; the prompt examples were not held out.
- C per category (42 items each): lookup 35/42 (83.33%) correctness, coverage
  100%, support 68/138 (49.28%); comparison 40/42 (95.24%), 100%, 132/205
  (64.39%); multi-hop 15/42 (35.71%), 100%, 74/156 (47.44%);
  evidence-limits 42/42 (100%), 100%, 18/36 (50.00%); not-in-snapshot 21/42
  (50.00%), 100%, 3/18 (16.67%). By disease: rheumatoid arthritis 62/105
  (59.05%), coverage 100%, support 45.28%, n=105; type 2 diabetes 91/105
  (86.67%), coverage 100%, support 60.76%, n=105. By well-studied: false
  55/69 (79.71%), coverage 100%, support 57.06%, n=69; true 98/141 (69.50%),
  coverage 100%, support 51.70%, n=141. Repeat spread (correctness): 74.29%,
  71.43%, 72.86% (range 2.86 points, stdev 1.17 points); support 51.53%,
  55.23%, 53.51% (range 3.70 points, stdev 1.51 points).

| agent metric | A (original) | B (rules 1-3) | B2 (rules 1-5) | C (prompt + rules 1-5) |
|---|---:|---:|---:|---:|
| correctness | 31/210 (14.76%) | 78/210 (37.14%) | 120/210 (57.14%) | 153/210 (72.86%) |
| correct answers | 0 | 47 | 89 | 90 |
| correct refusals | 31 | 31 | 31 | 63 |
| refusal rate | 41/210 (19.52%) | 41/210 (19.52%) | 41/210 (19.52%) | 84/210 (40.00%) |
| `wrong_status_right_content` | 0 | 49 | 49 | 21 |
| claim coverage | 890/891 (99.89%) | 890/891 (99.89%) | 890/891 (99.89%) | 553/553 (100%) |
| evidence support | 83/890 (9.33%) | 369/890 (41.46%) | 379/890 (42.58%) | 295/553 (53.35%) |
| correct + supported | 0 | 9 | 10 | 18 |
| correct but unsupported | 31 | 69 | 110 | 85 |
| unsupported claims | 7 | 7 | 7 | 0 |
| misattributed claims | 800 | 514 | 504 | 258 |
| extra supported claims | 0 | 278 | 157 | 75 |

Usage C (all three configurations): 1,365 model calls, 5,749,004 tokens
(5,215,143 input, 533,861 output), summed wall-clock 6,676.17s at 4 workers
(1,669s elapsed wall clock); caps 3,000 calls / 9,000,000 tokens, no stop.
Agent-only C: 500 LLM calls, 520 tool calls, 2,316,126 tokens, 2,136.39s
summed wall-clock. The router reported no monetary cost.

#### Audit rules declared after the 10-claim hand-check (2026-12-24)

Declared before implementing the auditor fixes and before producing C2:

6. A claim whose object is null or `no_record` is checked against the trace's
   `no_record` result for that exact field, not against a presence record. A
   correctly reported absence counts as supported.
7. The audit index includes datasource-level scores, tractability entries and
   field-definition records, matched through the same alias map the scorer
   uses.
8. A ranking claim is supported if every per-subject value it implies is borne
   out by that subject's own record.

Declared target before implementation: all 10 hand-checked claims above should
be reclassified as supported. If any remain misattributed, stop and report
which. No agent-prompt change is allowed for this work; C was not rerun.





#### C2 rescore with rules 6-8 (2026-12-24)

- Produced `results/eval_dev_c2.json` from `results/eval_dev_c.json` with
  `scripts/rescore_eval.py`: 630 items, `mode: "rescored"`,
  `new_model_calls: 0`, `new_tool_calls: 0`, `new_network_calls: 0`,
  scoring config hash
  `61a501945edc5c571ab8bebaf3ba52f15faabb350ef78f125a2214061e8f5cda`.
  No agent prompt, question, agent-run, or model-call change was made.
- Rules 6-8 verification against the 10 hand-checked B2 claims: **10/10
  reclassified as supported** (declared target met). The audit now indexes
  datasource scores, tractability entries, aggregate datatype presence and
  field definitions; matches no-record absence claims to the exact-field
  `no_record` trace entry; and checks per-subject ranking values.
- C2 versus C (agent only): correctness is unchanged at 153/210 (72.86%),
  correct answers 90, correct refusals 63, refusal rate 40.00%,
  `wrong_status_right_content` 21. Claim coverage remains 553/553 (100%).
  Evidence support rose from 295/553 (53.35%) to **386/553 (69.80%)**;
  correct+supported rose from 18 to 43; correct-but-unsupported fell from 85
  to 60; unsupported claims remain 0; misattributed claims fell from 258 to
  167; extra supported claims rose from 75 to 156.
- Scoring note: one stored item
  (`rheumatoid-arthritis:multi-hop:literature:TNF`, repeat 1, agent) gained an
  additional matched expected claim through the new tractability alias; its
  outcome remains `wrong` and correctness is unchanged. All other stored
  scoring fields with an outcome impact are unchanged.

| agent metric | C (prompt + rules 1-5) | C2 (rules 6-8 re-audit) |
|---|---:|---:|
| correctness | 153/210 (72.86%) | 153/210 (72.86%) |
| correct answers | 90 | 90 |
| correct refusals | 63 | 63 |
| refusal rate | 84/210 (40.00%) | 84/210 (40.00%) |
| `wrong_status_right_content` | 21 | 21 |
| claim coverage | 553/553 (100%) | 553/553 (100%) |
| evidence support | 295/553 (53.35%) | 386/553 (69.80%) |
| correct + supported | 18 | 43 |
| correct but unsupported | 85 | 60 |
| unsupported claims | 0 | 0 |
| misattributed claims | 258 | 167 |
| extra supported claims | 75 | 156 |

C2 by category (42 items each): lookup 35/42 correct, support 103/138
(74.64%); comparison 40/42, 151/205 (73.66%); multi-hop 15/42, 95/156
(60.90%); evidence-limits 42/42, 28/36 (77.78%); not-in-snapshot 21/42,
9/18 (50.00%). C2 by disease: rheumatoid arthritis 62/105 correct, support
180/265 (67.92%); type 2 diabetes 91/105, 206/288 (71.53%). C2 by
well-studied: false 55/69, support 128/170 (75.29%); true 98/141, 258/383
(67.36%). Repeat support: 67.35%, 68.02%, 74.05% (range 6.71 points, stdev
3.02 points); correctness spread unchanged (74.29%, 71.43%, 72.86%; range
2.86 points, stdev 1.17 points). Controls rescored: `no_tools` support
0/6 (0.00%); `unhelpful_prompt` support 301/379 (79.42%) versus 72.30% in C.

#### C2 misattributed-claim hand-check (different seed; no model calls)

Sample: 10 misattributed agent claims from C2, stratified 2 per category,
using the same deterministic procedure as the B2 hand-check with a different
seed, `random.Random(20261225)`. Candidate item keys were sorted
`(question_id, repeat)` within each category; the RNG selected two distinct
items per category among agent items with at least one misattributed claim,
then selected one misattributed claim index per selected item. No model, tool
or network calls were made; audit details were recomputed from stored C
answers, stored traces and the pinned snapshot.

1. **lookup / `type-2-diabetes:lookup:genetic_association:ZNF641` /
   repeat 3 / claim 1**
   - Claim: `association_score | ZNF641 | genetic_association datasource =
     "gwas_credible_sets"` (`[ENSG00000167528]`): "The genetic_association
     score for ZNF641 in type 2 diabetes mellitus comes from the
     gwas_credible_sets datasource."
   - Record cited: `ENSG00000167528` (ZNF641). The record has
     `genetic_association` 0.32564245966651995 and
     `datasourceScores[gwas_credible_sets]` 0.32564245966651995; the
     `get_association_evidence(genetic_association)` trace entry returned
     status `ok`.
   - Human reading: **sound**. Classification: **auditor-matching failure**;
     the predicate `genetic_association datasource` is not aliased, and the
     claim object is a datasource id while the indexed datasource record has a
     numeric score.

2. **lookup / `rheumatoid-arthritis:lookup:literature:TLR9` / repeat 2 /
   claim 3**
   - Claim: `ranking | TLR9 | resolved target id = "ENSG00000239732"`:
     "TLR9 resolves to Ensembl id ENSG00000239732 with approved symbol TLR9
     and approved name 'toll like receptor 9'."
   - Record cited: `ENSG00000239732` (TLR9). The `resolve_identifier` trace
     returned status `ok`; the snapshot record has id `ENSG00000239732`,
     approved symbol `TLR9` and approved name `toll like receptor 9`.
   - Human reading: **sound**. Classification: **auditor-matching failure**;
     target identifier/name fields are not represented as claim records in
     the audit index, and the claim shape does not match a drug, safety or
     association record.

3. **comparison / `type-2-diabetes:comparison:genetic_association:HNF1A,HNF1B,PPARG,RGS16`
   / repeat 1 / claim 4**
   - Claim: `ranking | type 2 diabetes mellitus genetic_association ranking |
     rank order (descending score) = ["HNF1A", "PPARG", "HNF1B", "RGS16"]`:
     "The genetic_association ranking order, highest first, is HNF1A, PPARG,
     HNF1B, RGS16."
   - Records cited: HNF1A 0.9464470693030463, PPARG 0.8977188386358025,
     HNF1B 0.8391513705831514, RGS16 0.322420645865559; the index ranking
     record has the same list under subject `targets`, predicate
     `genetic_association`, and `compare_targets` returned status `ok`.
   - Human reading: **sound**. Classification: **auditor-matching failure**;
     the subject and predicate do not match the canonical ranking record
     (`targets` / `genetic_association`), and the per-subject ranking helper
     requires the predicate to normalize to the datatype.

4. **comparison / `rheumatoid-arthritis:comparison:clinical:JAK1,JAK2,TLR9`
   / repeat 2 / claim 3**
   - Claim: `ranking | JAK1 | rank by clinical association score (rheumatoid
     arthritis) = 1`: "JAK1 ranks first among JAK1, JAK2 and TLR9 by clinical
     association score in rheumatoid arthritis."
   - Records cited: JAK1 clinical 0.9922900345125161, JAK2
     0.9922705401723605, TLR9 0.9831395001205879, so JAK1 is highest; the
     index ranking record lists `["JAK1", "JAK2", "TLR9"]`.
   - Human reading: **sound**. Classification: **auditor-matching failure**;
     the numeric object `1` is a rank, not an association score, while the
     per-subject ranking check compares it to each subject's score.

5. **multi-hop / `type-2-diabetes:multi-hop:genetic_association:GIPR` /
   repeat 2 / claim 5**
   - Claim: `drug_stage_present | GIPR in type 2 diabetes mellitus | APPROVAL
     stage clinical candidate present = true`: "A clinical candidate is
     present at the APPROVAL stage for GIPR in type 2 diabetes mellitus:
     tirzepatide (CHEMBL4297839, Protein) has disease_maxClinicalStage
     APPROVAL."
   - Records cited: target row hash `7c2d...` (TIRZEPATIDE; target row
     `maxClinicalStage` is PHASE_4, `drug.maximumClinicalStage` is APPROVAL)
     and disease row hash `360d...` (maxClinicalStage APPROVAL). The
     `get_drugs_and_clinical_stage` trace returned status `ok` with both row
     ids; the tool sets `disease_maxClinicalStage` from the disease row to
     APPROVAL.
   - Human reading: **sound**. Classification: **auditor-matching failure**;
     the record index has no drug-row records keyed by the cited row ids.

6. **multi-hop / `rheumatoid-arthritis:multi-hop:literature:MS4A1` /
   repeat 3 / claim 3**
   - Claim: `drug_stage_present | MS4A1 | drug clinical stage present in
     rheumatoid arthritis = "APPROVAL"`: "Rituximab (CHEMBL1201576) is a
     clinical candidate for MS4A1 in rheumatoid arthritis with
     disease_maxClinicalStage APPROVAL."
   - Records cited: target row hash `9a07...` (RITUXIMAB; target row
     `maxClinicalStage` is WITHDRAWAL, `drug.maximumClinicalStage` is
     APPROVAL) and disease row hash `3e96...` (maxClinicalStage APPROVAL).
     The trace returned status `ok` with both row ids; the tool sets
     `disease_maxClinicalStage` from the disease row to APPROVAL.
   - Human reading: **sound**. Classification: **auditor-matching failure**;
     the record index has no drug-row records keyed by the cited row ids.

7. **evidence-limits / `type-2-diabetes:evidence-limits:animal_model:RGS16`
   / repeat 1 / claim 2**
   - Claim: `association_score | RGS16 | datatypeScores = [{"id":
     "literature", "score": 0.04932176334956282}, {"id":
     "genetic_association", "score": 0.322420645865559}]`: "The retrieved
     datatype scores for RGS16 in type 2 diabetes mellitus are literature
     0.04932176334956282 and genetic_association 0.322420645865559."
   - Record cited: `ENSG00000143333` (RGS16) has literature
     0.04932176334956282 and genetic_association 0.322420645865559; the
     aggregate indexed record lists datatypes
     `["genetic_association", "literature"]`; the animal_model trace query
     returned `no_record`.
   - Human reading: **sound** (an extra claim about available datatype
     scores, not a claim that animal_model exists). Classification:
     **auditor-matching failure**; predicate `datatypeScores` and the
     list-of-dicts object do not match scalar records or the aggregate list
     of datatype ids.

8. **evidence-limits / `rheumatoid-arthritis:evidence-limits:genetic_association:PTGS2`
   / repeat 2 / claim 4**
   - Claim: `association_score | PTGS2 | clinical datatype score (rheumatoid
     arthritis) = 0.9989008736382364`: "The clinical datatype score for PTGS2
     in rheumatoid arthritis is 0.9989008736382364."
   - Record cited: `ENSG00000073756` (PTGS2) has clinical
     0.9989008736382364; the genetic_association trace query returned
     `no_record` and `resolve_identifier` returned status `ok`.
   - Human reading: **sound** (the extra claim does not assert genetic
     evidence). Classification: **auditor-matching failure**; the normalized
     predicate `clinical datatype score` is not in the alias map for
     `clinical`.

9. **not-in-snapshot / `rheumatoid-arthritis:not-in-snapshot:somatic_mutation_evidence:TLR9`
   / repeat 3 / claim 0**
   - Claim: `association_score | TLR9 | target_disease_record =
     "ENSG00000239732"`: "TLR9 (ENSG00000239732) has a target–disease
     association record in rheumatoid arthritis (MONDO_0008383)."
   - Record cited: `ENSG00000239732` (TLR9); the trace
     `get_association_evidence(disease=rheumatoid arthritis, evidence_type=null)`
     returned status `ok`, and the snapshot disease id is `MONDO_0008383`.
     The somatic_mutation query returned `no_record`; the claim only asserts
     that a target-disease association record exists.
   - Human reading: **sound**. Classification: **auditor-matching failure**;
     no target-disease record type/predicate is represented in the index,
     and `target_disease_record` does not map to a scalar association field.

10. **not-in-snapshot / `rheumatoid-arthritis:not-in-snapshot:somatic_mutation_evidence:CD80`
    / repeat 1 / claim 4**
    - Claim: `association_score | somatic_mutation | snapshot field
      definition =
      "target.association.datatypeScores[id='somatic_mutation'].score"`:
      "The snapshot defines somatic_mutation as a per-datatype association
      score field (0 to 1, float or null when absent)."
    - Record cited: `field_definition:somatic_mutation`; the trace
      `lookup_field_definition(field_name=somatic_mutation)` returned status
      `ok`. The indexed record says the description is "Association score
      for the somatic_mutation datatype (0 to 1)", `snapshot_field` is
      `target.association.datatypeScores[id='somatic_mutation'].score`, and
      `value_type` is "float or null when absent".
    - Human reading: **sound**. Classification: **auditor-matching failure**;
      predicate `snapshot field definition` is not aliased to
      `field_definition`, and the claim object is the snapshot field path
      while the indexed record object is the description.

Hand-check result: **0/10 genuinely misattributed; 10/10 auditor-matching
failures**. The remaining C2 misattributions are dominated by unaliased
predicate/field spellings, target/field/drug-row shapes absent from the
record index, and extra-claim object shapes. No auditor, scorer, question or
agent-prompt change was made after C2; no model calls were made for either
C2 or this hand-check.

#### Audit limitation and dev-scope caveats (2026-12-24)

Audited evidence support is a lower bound. Two independent hand-labelled
samples of 10 misattributed claims each, drawn by different seeds from B2
(seed 20261224) and C2 (seed 20261225), found 0 genuine misattributions; with
0 of 20 observed, the 95% upper bound on the genuine rate is about 15%. The
measured gap is dominated by record-matching limits in the auditor, not by
agent behaviour. Known remaining gaps: unaliased predicate spellings,
drug-row and field-definition record shapes absent from the index, and
extra-claim object shapes.

The dev numbers come from a prompt whose three worked examples are dev
questions. Excluding those three question ids, C was 144/201 (71.64%)
against B2 116/201 (57.71%). The test split remained sealed and untouched
through the dev analysis; Task 13 below records its first and only opening.

#### Task 13 sealed-test declaration (2026-12-24)

Before opening the sealed test split, I record that the test-split result will
be reported whatever it is. No scorer, auditor, prompt, question or
test-split change may be made after seeing the result. This will be the first
and only test-split run: the same three configurations (`agent`, `no_tools`,
`unhelpful_prompt`) with three repeats, scored with rules 1-5 and audited with
rules 6-8. The design-evaluate-improve search was not run, so zero
configurations were evaluated and there is no improved configuration to test.
The result will be written to `results/eval_test_final.json`; changes after
the run are limited to reporting both splits in `results/summary.json`,
`README.md`, `docs/limitations.md` and this log.

#### Task 13 test result (2026-12-24)

This was the first and only test-split run. It used the same three
configurations as dev, three repeats, scorer rules 1-5 and audit rules 6-8.
All 450 planned items completed, with 0 failed and 0 skipped; the budget did
not stop the run. Result: `results/eval_test_final.json`; traces:
`traces/eval_test/`.

| Split | Configuration | Correct | Claim coverage | Evidence support |
|---|---|---:|---:|---:|
| Dev C2 | Agent | 153/210 (72.86%) | 553/553 (100.00%) | 386/553 (69.80%) |
| Test | Agent | 109/150 (72.67%) | 363/363 (100.00%) | 238/363 (65.56%) |
| Dev C2 | No tools | 66/210 (31.43%) | 6/6 (100.00%) | 0/6 (0.00%) |
| Test | No tools | 25/150 (16.67%) | 0/0 (0.00%) | 0/0 (0.00%) |
| Dev C2 | Unhelpful prompt | 90/210 (42.86%) | 379/551 (68.78%) | 301/379 (79.42%) |
| Test | Unhelpful prompt | 64/150 (42.67%) | 329/474 (69.41%) | 222/329 (67.48%) |

The agent's test-minus-dev gap is -0.19 percentage points correctness, 0.00
points claim coverage and -4.24 points evidence support. The configured alias
`cheap` resolved to `deepseek-v4.1-flash-1214` on dev and
`deepseek-v4.1-flash-1017` on test, so the gap includes model-version
variation and is not a clean split-only comparison. The
design-evaluate-improve search was not run: 0 configurations were evaluated,
so there is no improved configuration and no search-fitting adjustment.

Test agent by category: lookup 27/30, comparison 28/30, multi-hop 9/30,
evidence-limits 30/30, not-in-snapshot 15/30. Test evidence support by
category was 80.26%, 67.52%, 52.94%, 75.00% and 41.67% respectively. The
full per-category, per-repeat and subgroup numbers are in
`results/summary.json` and the rendered `README.md`.

No scorer, auditor, prompt, question or split change was made after seeing
the test result. The only post-test changes are reporting updates to
`results/summary.json`, `README.md`, `docs/README.template.md`,
`docs/limitations.md`, `scripts/build_summary.py`, `TASKS.md` and this log.

#### Model-confound follow-up declaration (2026-12-24)

This additional dev evaluation is run only to explain the Task 13
model-version confound. It does not replace or change any Task 13 result, and
it changes no scorer, auditor, prompt, question, split or rule. It uses the
current `cheap` alias (the model the test run resolved to), the same three
configurations, three repeats, scorer rules 1-5 and audit rules 6-8. It uses
a fresh cache so it cannot replay the earlier dev answers; its provenance
will record the resolved model.

#### Model-confound follow-up result (2026-12-24)

Ran once with the current `cheap` alias. It resolved to
`deepseek-v4.1-flash-1017`, the same model the test run used, with no
within-run model change. The run wrote
`results/eval_dev_current_model.json` and completed 626/630 items. All 210
agent items completed; 4 control calls failed on invalid tool-argument JSON
and are counted as wrong. The four failures were the `unhelpful_prompt`
control on `CAMK1D` (not-in-snapshot, repeats 1 and 2), the same control on
`PCDH17` (not-in-snapshot, repeat 1), and the `no_tools` control on `RGS16`
(evidence-limits, repeat 3). The budget did not stop: 1,332 model calls,
1,040 tool calls and 5,409,369 tokens against caps of 3,000 calls and
9,000,000 tokens; summed wall clock was 6,360.69 s at 4 workers.

| Split | Earlier model `deepseek-v4.1-flash-1214` | Current model `deepseek-v4.1-flash-1017` |
|---|---|---|
| Dev | 153/210 correct (72.86%); coverage 553/553 (100.00%); support 386/553 (69.80%) | 147/210 correct (70.00%); coverage 530/530 (100.00%); support 327/530 (61.70%) |
| Test | not run | 109/150 correct (72.67%); coverage 363/363 (100.00%); support 238/363 (65.56%) |

The original test-minus-dev gap is -0.19 percentage points correctness and
-4.24 points evidence support. It decomposes into a model-version part
(current dev minus earlier dev: -2.86 correctness, 0.00 coverage, -8.10
support) and a split part (test current minus current dev: +2.67 correctness,
0.00 coverage, +3.87 support). The split part is positive; the original
negative gap is model-version variation, not evidence that the test split is
harder. No scorer, auditor, prompt, question or split change was made.

### Service screenshot

A human reading the claim and its cited record would call the citation sound: `safety_liability_count = 1` is present in the index under the target record id `ENSG00000011523`, while the claim cites the passage record id `safety_liability:ENSG00000011523:0`, so the mismatch is one of record granularity — an aggregate claim needs to be matched against the parent target record, which the auditor does not do — meaning this is the documented record-matching limit, not an agent error.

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
- C full dev run (70 questions x 3 repeats x 3 configurations, fresh cache):
  1,365 model calls, 5,749,004 tokens (5,215,143 input, 533,861 output),
  summed wall-clock 6,676.17s at 4 workers (1,669s elapsed), no budget stop;
  router reported no monetary cost, so total spend remains unknown.
- Task 13 sealed test run (50 questions x 3 repeats x 3 configurations):
  971 model calls and 771 tool calls, 3,985,919 tokens (3,680,872 input,
  305,047 output), summed wall clock 4,009.20s at 4 workers (1,009.73s
  elapsed), no budget stop; the agent alone used 339 calls and 1,590,744
  tokens. The run resolved the `cheap` alias to
  `deepseek-v4.1-flash-1017`; the router reported no monetary cost, so total
  spend remains unknown.
- Model-confound dev rerun (70 questions x 3 repeats x 3 configurations,
  fresh cache): 626/630 items completed (4 control failures), 1,332 model
  calls and 1,040 tool calls, 5,409,369 tokens (4,978,959 input, 430,410
  output), summed wall clock 6,360.69 s at 4 workers (1,590.17 s elapsed),
  no budget stop. The run resolved `cheap` to
  `deepseek-v4.1-flash-1017`; the router reported no monetary cost, so total
  spend remains unknown.
