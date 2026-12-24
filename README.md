# Target Evidence Audit

## The problem

Most clinical drug programmes fail, and a large share of those failures trace
back to the target hypothesis rather than the chemistry. Human genetic support
makes a drug mechanism more likely to succeed: Minikel et al. (Nature, 2024,
doi:10.1038/s41586-024-07316-0) estimate that drug mechanisms with genetic
support have a 2.6-fold higher probability of success than those without. The
evidence path behind a target claim is therefore what has to hold up.

LLM agents are now pointed at that same question. The failure mode is not only
a wrong answer: an agent can give an answer that is right in the world but not
supported by what it actually retrieved in that run. A pass rate alone hides
this and can reward an output that makes very few checkable claims. In run A,
the no-tools control scored 54/210 while returning no claims, with 0.00% claim coverage — which is why this repository reports correctness, claim coverage and evidence support together rather than a pass rate alone.

In "An AI Drug-Target Agent Can Pass Evidence Checks Without Retrieving
Mechanistic Support" (<https://neurips.cc/virtual/2026/loc/sydney/161106>),
Cao, S., Huang, Q., He, Z., Mu, J., Su, C.-Y., Sun, Z. and Qi, B. (NeurIPS
2026) report that a rule-based validator passed a drug-target recommendation
for IL6R in coronary heart disease while the agent had never retrieved the
mechanism determining how a drug should act on that target. Checking claims
against retrieved records is necessary but not sufficient.

## What this measures

The agent returns a structured answer with a `status` (`answered`,
`insufficient_evidence` or `not_in_snapshot`) and discrete claims, each with a
`type`, `subject`, `predicate`, `object` and `evidence_ids`. Three numbers are
reported together:

- **Correctness** — does the answer match the expected answer computed from the
  snapshot under the declared scoring rules, including the declared status?
- **Claim coverage** — of all emitted claims, what share are automatically
  checkable against the snapshot?
- **Evidence support** — of checkable claims, what share cite record ids that
  were actually returned by a tool call in that run and whose content bears out
  the claim? A claim that cites a record that was not retrieved is
  **unsupported**; a claim whose retrieved record does not bear it out is
  **misattributed**.

The evaluation uses a frozen Open Targets snapshot and code-generated questions with known answers. This dev split has 70 questions across 5 categories and 2 diseases, with 3 repeats for 210 items per configuration. The configurations are the agent, a `no_tools` control (same prompt, no tools), and an `unhelpful_prompt` control (tools, deliberately unhelpful prompt). The recorded model is configured alias `cheap`, resolved to `deepseek-v4.1-flash-1214` through provider `openai` (`model_changed` = `false`).

Open Targets runs an official MCP server
(<https://github.com/opentargets/open-targets-platform-mcp>); this project
serves a pinned snapshot instead because a live source would change the correct
answers between runs and make the audit meaningless. Questions, scoring and
the audit are code over that snapshot; there is no LLM judge in the scoring or
auditing path.

## Headline results: dev and test

The dev results below are revision C2 (a re-audit of stored C answers with
audit rules 6-8; no new model calls). The test split was opened once, after
the dev choices were frozen. It is the first and only test run:
3 repeats, the same three configurations, scorer
rules 1-5 and audit rules 6-8. No scorer, auditor, prompt or question change
followed. The design-evaluate-improve search evaluated
0 configurations, so there is
no selected improved configuration; the test numbers are the same three
configurations used on dev.

### Overall and controls

| Configuration | Correctness | Correct answers | Correct refusals | Claim coverage | Evidence support |
|---|---:|---:|---:|---:|---:|
| Agent | 153/210 (72.86%) | 90 | 63 | 553/553 (100.00%) | 386/553 (69.80%) |
| No tools | 66/210 (31.43%) | 3 | 63 | 6/6 (100.00%) | 0/6 (0.00%) |
| Unhelpful prompt | 90/210 (42.86%) | 82 | 8 | 379/551 (68.78%) | 301/379 (79.42%) |

The unhelpful-prompt control shows higher evidence support (79.42%) than the agent (69.80%) because its claim coverage is 68.78% against the agent's 100.00%; it makes fewer checkable claims, the same effect described in the measurement section.

### Dev versus test: overall

| Configuration | Dev correctness | Test correctness | Dev claim coverage | Test claim coverage | Dev evidence support | Test evidence support |
|---|---:|---:|---:|---:|---:|---:|
| Agent | 153/210 (72.86%) | 109/150 (72.67%) | 100.00% | 100.00% | 69.80% | 65.56% |
| No tools | 66/210 (31.43%) | 25/150 (16.67%) | 100.00% | 0.00% | 0.00% | 0.00% |
| Unhelpful prompt | 90/210 (42.86%) | 64/150 (42.67%) | 68.78% | 69.41% | 79.42% | 67.48% |

The agent's test-minus-dev gap is -0.19 percentage points correctness, 0.00 points claim coverage and -4.24 points evidence support. No design-evaluate-improve search was run (0 configurations evaluated), so this gap is not a search-fitting effect; it is reported as observed.

The configured alias was `cheap` for both splits, but the router resolved it to `deepseek-v4.1-flash-1214` for dev and `deepseek-v4.1-flash-1017` for test; the gap therefore includes model-version variation and is not a clean split-only comparison. The model-version finding below separates model-version variation from the split difference.

### Dev by category and controls

Each category has 42 items per configuration (14 questions at 3 repeats).

| Category | Agent correct | Agent coverage | Agent support | No-tools correct | Unhelpful-prompt correct |
|---|---:|---:|---:|---:|---:|
| Lookup | 35/42 (83.33%) | 100.00% | 74.64% | 3/42 (7.14%) | 33/42 (78.57%) |
| Comparison | 40/42 (95.24%) | 100.00% | 73.66% | 0/42 (0.00%) | 38/42 (90.48%) |
| Multi-hop | 15/42 (35.71%) | 100.00% | 60.90% | 0/42 (0.00%) | 11/42 (26.19%) |
| Evidence limits | 42/42 (100.00%) | 100.00% | 77.78% | 36/42 (85.71%) | 4/42 (9.52%) |
| Not in snapshot | 21/42 (50.00%) | 100.00% | 50.00% | 27/42 (64.29%) | 4/42 (9.52%) |

The no-tools control scores higher than the agent on not-in-snapshot (64.29% against 50.00%) because of the 21 wrong-status items described under Limitations.

Agent versus no-tools on lookup questions: 35/42 (83.33%) versus 3/42 (7.14%).

### Agent by category: dev versus test

| Category | Dev correct | Test correct | Dev claim coverage | Test claim coverage | Dev evidence support | Test evidence support |
|---|---:|---:|---:|---:|---:|---:|
| Lookup | 35/42 (83.33%) | 27/30 (90.00%) | 100.00% | 100.00% | 74.64% | 80.26% |
| Comparison | 40/42 (95.24%) | 28/30 (93.33%) | 100.00% | 100.00% | 73.66% | 67.52% |
| Multi-hop | 15/42 (35.71%) | 9/30 (30.00%) | 100.00% | 100.00% | 60.90% | 52.94% |
| Evidence limits | 42/42 (100.00%) | 30/30 (100.00%) | 100.00% | 100.00% | 77.78% | 75.00% |
| Not in snapshot | 21/42 (50.00%) | 15/30 (50.00%) | 100.00% | 100.00% | 50.00% | 41.67% |

### Correctness against support

| Agent outcome | Supported | Not supported | No checkable claims | Total |
|---|---:|---:|---:|---:|
| Correct | 43 | 60 | 50 | 153 |
| Incorrect | 4 | 36 | 17 | 57 |
| Total | 47 | 96 | 67 | 210 |

The headline gap is **60 correct-but-unsupported** items against 43 correct-and-supported items, with the remaining correct items carrying no checkable claims; the 60 correct-but-unsupported items are dominated by the auditor record-matching limit documented under Limitations, where two hand-labelled samples found 0 of 20 genuine misattributions.

On the test split, the agent had 37 correct-but-unsupported items against 33 correct-and-supported, with 39 correct items carrying no checkable claims.

### Dev and test by disease, well-studied split and repeat

| Subgroup | Dev n | Dev correctness | Dev support | Test n | Test correctness | Test support |
|---|---:|---:|---:|---:|---:|---:|
| Rheumatoid arthritis | 105 | 62/105 (59.05%) | 67.92% | 75 | 48/75 (64.00%) | 64.00% |
| Type 2 diabetes | 105 | 91/105 (86.67%) | 71.53% | 75 | 61/75 (81.33%) | 67.02% |
| Well studied | 141 | 98/141 (69.50%) | 67.36% | 66 | 52/66 (78.79%) | 63.27% |
| Little studied | 69 | 55/69 (79.71%) | 75.29% | 84 | 57/84 (67.86%) | 68.26% |

Across the 3 dev repeats, agent correctness was 74.29%, 71.43% and 72.86% (range 2.86 percentage points); evidence support was 67.35%, 68.02% and 74.05% (range 6.71 percentage points). Across the 3 test repeats, correctness was 70.00%, 74.00% and 74.00% (range 4.00 percentage points); evidence support was 64.06%, 70.64% and 62.70% (range 7.94 percentage points).

### Cost and latency

The C2 dev usage below is a re-audit of stored C answers with no new model
calls; the test usage is from the single test run; the current-model dev
usage is from the model-matched rerun. The rows report:

| Scope | LLM calls | Tool calls | Total tokens | Summed per-item wall clock (s) |
|---|---:|---:|---:|---:|
| Agent | 500 | 520 | 2,316,126 | 2,136.4 |
| All three configurations | 1,365 | 1,101 | 5,749,004 | 6,676.2 |
| Test: agent | 339 | 356 | 1,590,744 | 1,390.1 |
| Test: all three configurations | 971 | 771 | 3,985,919 | 4,009.2 |
| Current dev: agent | 460 | 487 | 2,130,678 | 1,913.4 |
| Current dev: all three configurations | 1,332 | 1,040 | 5,409,369 | 6,360.7 |

All three runs used 4 workers and stayed within the configured caps of 3,000 model calls and 9,000,000 tokens; no budget stop was recorded. The router reports no monetary cost, so `cost_usd` is null and the cost cap is recorded as unenforced. At 4 workers the C2 dev all-configuration summed item time is about 1,669.0 s; the test time is about 1,002.3 s; the current-model dev time is about 1,590.2 s, if work were evenly packed.

## Finding: a provider alias is not a model version

The same configured alias, `cheap`, resolved to two different model versions
across runs on two different days (2026-12-23 and 2026-12-24): `deepseek-v4.1-flash-1214`
on the earlier dev run and `deepseek-v4.1-flash-1017` on the
test run and the model-matched dev rerun. On identical dev questions, the
model-version difference was -2.86 points of correctness and
-8.10 points of evidence support. It was detected only
because the resolved model is captured in provenance on every call; the alias
alone would have hidden it.

| Evaluation | Model | Correctness | Claim coverage | Evidence support |
|---|---|---:|---:|---:|
| Dev, earlier model | `deepseek-v4.1-flash-1214` | 153/210 (72.86%) | 100.00% | 69.80% |
| Dev, current model | `deepseek-v4.1-flash-1017` | 147/210 (70.00%) | 100.00% | 61.70% |
| Test, current model | `deepseek-v4.1-flash-1017` | 109/150 (72.67%) | 100.00% | 65.56% |

The fourth cell, test with the earlier model, was not run. The original
test-minus-dev gap decomposes into a model-version part (dev current minus dev
earlier) and a split part (test current minus dev current): correctness
-2.86 plus 2.67 percentage points, coverage
0.00 plus 0.00 points, and evidence support
-8.10 plus 3.87 points. The same decomposition sums
to the original gap in the table above. The current-model dev rerun completed
626/630 items: all 210 agent items completed,
while 4 control calls failed on invalid tool-argument JSON and are counted as wrong. The model comparison uses the
complete agent cells.

For anyone running an agent evaluation against a provider alias: the alias is
a routing policy, not a model version. Record the resolved model in every
result and trace, and do not compare runs across an alias change as if the
model were fixed. A difference measured across that change contains both the
model-version difference and the change you meant to test; a model-matched
rerun is the minimum needed to separate them.

## What the first measurements actually measured

The first run (A) reported the agent at 31/210 (14.76%) correctness and 83/890 (9.33%) evidence support, below the no-tools control at 54/210 (25.71%). The control's apparent win was entirely abstention: all 54 of its correct items were refusals (54 correct refusals and 0 correct answers), with 0.00% claim coverage. Its correct refusals came from evidence-limits (42/42) and not-in-snapshot (12/42).

A 20-item hand-check, stratified across categories, found that a human reader judged 19/20 answers substantively correct while the original scorer scored 2/20; they disagreed on 17/20. All disagreements were schema or status mismatches: noncanonical subject/predicate/ranking shapes, extra true claims, or a status label that described an absence the scorer treated as an answer. The only genuinely wrong item was `type-2-diabetes:multi-hop:genetic_association:NDUFS4` (invalid JSON). The original scorer was measuring exact output shape and status labels more than factual content.

The scorer fixes then addressed that. Rules 1-3 were declared after the hand-check and before implementation; rules 4-5 were declared after the B results. Rescoring the same stored answers produced B and B2. On the frozen hand labels, rules 1-5 scored 19/20 human-correct items as right-content, gave inclusive agreement 20/20 and exact agreement 14/20; all 6 remaining exact disagreements were right-content/wrong-status items.

The same thing was done for the auditor. Two independent samples of 10 misattributed claims (B2 seed `20261224`, C2 seed `20261225`) were hand-labelled against their cited records. The B2 sample found 0/10 genuine misattributions and the C2 sample found 0/10; all 10 B2 claims and 10 C2 claims were auditor-matching failures. Rules 6-8 were declared after the first sample and before implementation; 10/10 of the B2 sample were reclassified as supported under rules 6-8. C2 re-audited the stored C answers with no new model calls and raised evidence support from 53.35% to 69.80% with correctness unchanged at 72.86%.

Every rule was declared before it was implemented and validated against hand
labels frozen beforehand. The revision sequence is:

| Revision | What changed | Correctness | Claim coverage | Evidence support |
|---|---|---:|---:|---:|
| A | Original run, original scorer | 31/210 (14.76%) | 99.89% | 83/890 (9.33%) |
| B | Stored answers, scorer rules 1-3 | 78/210 (37.14%) | 99.89% | 369/890 (41.46%) |
| B2 | Stored answers, scorer rules 1-5 | 120/210 (57.14%) | 99.89% | 379/890 (42.58%) |
| C | Fresh run, prompt status examples, rules 1-5 | 153/210 (72.86%) | 100.00% | 295/553 (53.35%) |
| C2 | Stored C answers, audit rules 6-8 | 153/210 (72.86%) | 100.00% | 386/553 (69.80%) |

## Limitations

- **Retrieval adequacy is not measured.** This audit checks whether a claim
  is borne out by the records the agent retrieved, not whether the agent
  retrieved the records that mattered. An answer can pass every check here and
  still miss the evidence that determines the decision, which is the failure
  [Cao et al. (NeurIPS 2026)](https://neurips.cc/virtual/2026/loc/sydney/161106)
  describe. Measuring retrieval adequacy would need a separate ground truth
  for what should have been retrieved, which this question set does not
  provide.
- **Audited evidence support is a lower bound.** Two independent hand-labelled samples of 10 misattributed claims each (B2 and C2) found 0/20 genuine misattributions; with that observation, the approximate 95% upper bound on the genuine rate is about 15%. The measured gap is dominated by record-matching limits in the auditor, not by agent behaviour. Known remaining gaps include unaliased predicate spellings, drug-row and field-definition record shapes absent from the index, extra-claim object shapes, and aggregate claims (such as a safety liability count) cited to a child passage record while the count is indexed on the parent target record.
- **Prompt-example leakage.** The clarified prompt's 3 worked examples are themselves dev questions. Excluding those question ids leaves 67 questions (201 items): B2 was 116/201 (57.71%), C was 144/201 (71.64%), and C2 remained 144/201 (71.64%), with evidence support 69.87%.
- **Wrong-status items remain.** C2 still has 21 `wrong_status_right_content` items, all in one question family: not-in-snapshot:somatic_mutation_evidence for rheumatoid-arthritis (7 questions x 3 repeats). The agent labelled them `insufficient_evidence` instead of `not_in_snapshot`; this is a prompt ambiguity, not a scorer change.
- **Multi-hop is the weakest category.** It is 15/42 (35.71%) correct with 60.90% support, below the other categories after the scoring and audit fixes; this is probably a real limit rather than a remaining scoring artefact.
- **One sealed test run.** The test split was opened once, after the dev choices were frozen; it is the first and only test run. No scorer, auditor, prompt, question or split change followed. No design-evaluate-improve search was run (0 configurations evaluated), so the dev-test gap is reported without a search-fitting adjustment. Both sets are small (70 dev and 50 test questions over 2 diseases); `docs/limitations.md` covers question-set size, two-disease scope, snapshot staleness, memorisation, model variability, LLM-judge share and the single test run.

## The service

The service is a local FastAPI app with one static scientist-facing page. It
takes a question, runs the agent over the snapshot tools, audits every claim
against the trace of records actually retrieved, and shows each claim as its
own row with cited record ids and audit status. A cited record id opens
`/records/<record_id>`, which returns the pinned snapshot record JSON.

```bash
.venv/bin/uvicorn service.app:app --host 127.0.0.1 --port 8000
```

Open <http://127.0.0.1:8000/>. The endpoints are POST /ask, GET /health, GET /records/{record_id:path}, and POST /feedback.
A missing key is handled at request time; no key is needed for `/health` or
the page. The page also logs local, anonymous feedback (claim expansion and
per-claim useful / not-useful ratings) to the gitignored
`results/feedback.jsonl`; summarise it with
`.venv/bin/python scripts/summarise_feedback.py`. This is instrumentation with no real
users behind it yet. See `service/README.md` for details.

![Target Evidence Audit page showing mixed audit status](docs/service-screenshot.png)

*Answered question with a mixed audit result: supported claims and a flagged
misattributed claim.*

![Target Evidence Audit page showing a snapshot-limit refusal](docs/service-screenshot-limits.png)

*A snapshot-limit question: the page shows the `not_in_snapshot` state rather
than inventing an answer.*

### Rerunning

These commands regenerate the stored summary and rendered README without model
calls; live evaluation commands require the gitignored `.env`:

```bash
.venv/bin/python scripts/build_summary.py
.venv/bin/python scripts/render_readme.py
.venv/bin/python -m pytest -q
.venv/bin/python -m ruff check .
.venv/bin/python scripts/check_secrets.py --history
```

`scripts/run_eval.py` runs the dev evaluation for the agent and both controls;
`scripts/rescore_eval.py` rescored stored answers with the declared rules.
The current result files are under `results/`; `results/summary.json` is the
single source for every number in this README.

## Data provenance and licence

The records come from the public Open Targets Platform GraphQL API
(<https://api.platform.opentargets.org/api/v4/graphql>). Snapshot query date: `2026-12-22T23:08:42.587845Z`;
platform data prefix `platform2609`, data release
`26.09`, API version `26.9.0`. The
snapshot file is `data/snapshot/SNAPSHOT.json`; it covers
50 targets per disease for
rheumatoid arthritis (`MONDO_0008383`)
and type 2 diabetes mellitus
(`MONDO_0005148`).

Platform data is **CC0 1.0** (https://creativecommons.org/publicdomain/zero/1.0/);
the underlying sources carry their own terms. Please cite
Buniello, A. et al. (2025). Open Targets Platform: facilitating therapeutic hypotheses building in drug discovery. Nucleic Acids Research. https://academic.oup.com/nar/article/53/D1/D1467/7917960. This repository is a competence demonstration
on public data, not a clinical tool.
