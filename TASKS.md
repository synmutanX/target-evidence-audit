# TASKS.md — target-evidence-audit

Rules: do the FIRST unchecked task only. Tick it with an `x` when every "Done
when" holds. If it truly cannot be done, mark it `~` and explain in `NOTES.md`.

**Priority.** Tasks 1–9 are the core. After Task 9 the repository is complete
enough to show: a working agent, an evidence audit, measured results, a tool a
scientist can open, and a README that explains all of it. Task 6 is what makes
the project worth reading.

Tasks 10–14 follow in order. **Tasks 12 and 13 are a pair:** if the
design–evaluate–improve loop runs, the sealed test evaluation must run too,
otherwise the reported numbers are fitted to the development split and the
repository would be misleading. Do not start Task 12 without time for Task 13.

If time runs short, stop at a ticked task and leave the rest unticked. An
honest partial repository beats a rushed whole one.

---

## Core

- [x] **Task 1 — Skeleton, secrets and CI.**
  `pyproject.toml`, the layout from AGENTS.md, `.gitignore` (`.venv/`, `.env`,
  `traces/*` except `traces/example/`, `__pycache__/`), `.env.example` with
  empty values, `NOTES.md` ("Log", "Decisions for Sofyan", "Spend log"),
  `configs/default.yaml` (provider, model, budget caps, seeds, diseases,
  target-selection rule, well-studied threshold, worker count),
  `scripts/check_secrets.py`, a provenance helper, GitHub Actions running
  `ruff check .`, `pytest -q` and the secret check.
  **Done when:** tests pass with no network; the secret check fails on a
  planted fake key in a fixture and passes on the clean tree; no real key
  appears anywhere in the repository or its history.

- [x] **Task 2 — Pinned snapshot, two diseases.**
  `scripts/fetch_snapshot.py` as described under "Data" in AGENTS.md: read the
  live schema, resolve each disease id by search, select targets by the
  declared rule, fetch, write `data/snapshot/<disease>/` and `SNAPSHOT.json`.
  **Done when:** both diseases load offline in a test; `SNAPSHOT.json` holds
  the data release, queries, counts, checksums and licence; `NOTES.md`
  tabulates how many targets carry each evidence type per disease, so gaps are
  visible before any question is written; nothing disease-specific is
  hard-coded.

- [x] **Task 3 — MCP tool server.**
  `mcp_server/` on the official MCP Python SDK, over the snapshot only. Tools:
  search targets; get association evidence by type; get tractability; get
  safety liabilities; get drugs and clinical stage; compare targets on a named
  field; resolve an identifier or previous symbol; look up a field definition;
  and **retrieve passages** from the snapshot's free text, as described under
  "Stack" in AGENTS.md, returning each passage with its record id so a claim
  can cite it. Every tool returns record ids with its data, and distinguishes
  "no record in the snapshot" from a value of zero. Every call is logged to
  the run's trace.
  **Done when:** each tool has tests covering an unknown gene, a target
  missing one evidence type, the no-record versus zero case, and an alias
  lookup; the retrieval tool has a test showing it returns the right passage
  for a query and nothing for a query the corpus cannot answer; the trace
  records every call with its returned record ids.

- [ ] **Task 4 — The agent and its structured answer.**
  A LangGraph agent over the MCP tools through the provider-agnostic client.
  System prompt and tool descriptions live in `agent/prompts/` as plain text
  so the loop can edit them later. Output conforms to the schema in AGENTS.md
  (`verdict`, `claims[]` with `evidence_ids`, `status`), validated before it is
  returned; an invalid answer is retried once, then recorded as a schema
  failure rather than repaired by hand. `scripts/ask.py` answers one question
  and writes a trace.
  **Done when:** fake-LLM tests cover a tool call, a multi-step sequence, a
  valid structured answer and a schema failure; traces hold no secrets; one
  real question answered by hand is in `NOTES.md` with its model and cost.

- [x] **Task 5 — Question set.**
  `evals/questions.py` generates the five categories from AGENTS.md from the
  snapshot, answers computed in the same code, tagged by disease and by
  well-studied versus little-studied. Split once with the configured seed into
  `evals/questions_dev.jsonl` and `evals/questions_test.jsonl`, with a
  question-set hash. Aim for 100–150 questions across both diseases.
  **Done when:** every category appears in both splits and for both diseases;
  a test regenerates the set and reproduces the hash; no test-split result
  exists anywhere.

- [x] **Task 6 — Scoring and the evidence audit.**
  `evals/scoring.py` scores correctness by category (correct, wrong,
  overclaim, hallucination, refused). `evals/audit.py` implements the audit
  from AGENTS.md: claim coverage; evidence support; and separate counts for
  **unsupported** (cites a record the run never retrieved) and
  **misattributed** (cites a retrieved record that does not bear the claim
  out). Support is checked against the run's trace, not the snapshot alone.
  **Done when:** tests cover a correct-and-supported claim, a
  correct-but-unsupported claim, a misattributed claim, an uncheckable claim,
  an overclaim on an evidence-limits question, and a hallucination on a
  not-in-snapshot question; coverage and support are computed independently of
  correctness.

- [ ] **Task 7 — Baseline evaluation on dev.**
  `scripts/run_eval.py` runs the agent and both controls (no tools; tools with
  a deliberately unhelpful prompt) on dev, with the configured repeats,
  workers, cache and budget. Writes `results/eval_dev_baseline.json`:
  per-category correctness, coverage and support; the correctness-by-support
  cross-tabulation; results split by disease and by well-studied versus
  little-studied; tool-use statistics; tokens, cost and latency; spread across
  repeats.
  **Done when:** full provenance is recorded; the agent beats the no-tools
  control on lookup questions, or the failure is recorded and investigated;
  the correct-but-unsupported count is reported as a headline number; the
  spend is in `NOTES.md`.

- [ ] **Task 8 — The tool a scientist can open.**
  `service/`: a FastAPI app with `POST /ask` (a question in, the structured
  answer out), `GET /health`, and one static page served by the app. The page
  takes a question and shows, for each claim: the claim, the record ids it
  cites, a link to the record's contents from the snapshot, and whether the
  audit supports it — so an unsupported claim is visible to the reader, not
  buried in a results file. Errors and budget stops are shown as such, never
  as an empty answer. A short `service/README.md` says how to run it locally.
  The page also captures use: which claims the reader expanded, and a
  per-claim useful / not-useful rating, appended with the question and run id
  to a local JSONL log. `scripts/summarise_feedback.py` turns that log into
  counts per claim type and per question category, and the README states
  plainly that this is instrumentation with no real users behind it yet.
  **Done when:** the app starts with the key supplied only at runtime; tests
  cover both endpoints with the fake LLM, including an error path and an
  answer with an unsupported claim; feedback writes to the log and the
  summary script reads it; the log holds no personal data; no key appears in
  any response, log or page; a screenshot of the page is saved to `docs/` for
  the README.

- [ ] **Task 9 — Generated README.**
  `docs/README.template.md` and `scripts/render_readme.py` rendering
  `README.md` from `results/summary.json` (write that file from the dev
  results if the test evaluation has not run, clearly labelled as development
  results). CI fails if the committed README differs from a fresh render.
  The README opens with the problem and the headline audit result, then the
  design, the results with their controls, the service with its screenshot,
  cost and latency, how to rerun, limitations, and why a snapshot rather than
  the official Open Targets MCP server.
  **Done when:** no analysis number in tracked Markdown is typed by hand; the
  CI render check passes; `docs/limitations.md` covers question-set size, two
  diseases only, snapshot staleness, memorisation, model variability, the
  LLM-judge share, and that results are development-split only until Task 13
  runs.

---

## Next, in order

- [ ] **Task 10 — Robustness suite.**
  `scripts/run_robustness.py` applies the perturbations from AGENTS.md to dev
  questions and writes `results/robustness_dev.json`: for each perturbation,
  the delta in correctness, coverage and support against the unperturbed run,
  with repeats and spread, plus agreement across paraphrases.
  **Done when:** each perturbation has a test on fixtures; any perturbation
  not implemented is listed as not run with a reason; the report states
  plainly which results survive perturbation and which do not.

- [ ] **Task 11 — Agent configurations.**
  Make the agent configurable as described under "The design–evaluate–improve
  loop" in AGENTS.md: a configuration object (system prompt, tool
  descriptions, tool subset, control-flow variant, step budget), at least
  three named control-flow variants built in code, and a validator that
  rejects any configuration outside the declared space.
  **Done when:** every variant runs under the fake LLM in tests; the same
  question can be answered under two configurations in one test run; an
  out-of-space configuration is rejected with a clear error;
  `results/eval_dev_baseline.json` records which configuration produced it.

- [ ] **Task 12 — The design–evaluate–improve loop.**
  **Do not start this without time for Task 13.**
  `scripts/run_improve.py`: read dev failures, propose a new configuration
  (the model writes the text parts; the tool subset, control-flow variant and
  step budget are chosen from the declared space), evaluate it on dev, and
  accept it only under the conjunctive rule in AGENTS.md, for at most the
  configured rounds and inside the budget. Write `results/improve_log.json`
  with every candidate, accepted or rejected: its configuration diff, dev
  correctness, coverage, support, overclaims and cost. Keep accepted
  configurations in `agent/configs/history/`. If a feedback log from Task 8
  exists, include its counts among the failure signals the loop reads, and say
  in the log whether they changed any proposal.
  **Done when:** it runs end to end inside budget; it never edits code,
  questions or scoring; the number of configurations evaluated is a reported
  result; the accepted configuration is rerun through the robustness suite and
  the deltas reported; if no candidate is accepted, that is recorded as the
  result rather than loosening the rule.

- [ ] **Task 13 — Sealed test evaluation.**
  Run the baseline agent, the improved agent and both controls on the test
  split, once, with the configured repeats. Write
  `results/eval_test_final.json`, update `results/summary.json`, and re-render
  the README. Report the dev-test gap next to the number of configurations the
  search evaluated, as AGENTS.md requires. If the improved agent does not beat
  the baseline on test, report that plainly: it is a valid finding about
  fitting to the development split.
  **Done when:** this is the first and only test-split run, recorded in
  `NOTES.md`; the README no longer carries the development-only caveat.

- [ ] **Task 14 — Packaging and reviewer pass.**
  `Dockerfile` for the service, `scripts/summarise_traces.py`, and a reviewer
  pass: reread the repository as an outside reader with fifteen minutes, fix
  overclaiming, missing provenance and unclear rerun steps, and run from a
  fresh clone with the fake LLM.
  **Done when:** the container starts and answers with a key supplied only at
  runtime; checks pass; `NOTES.md` records the review and
  `docs/limitations.md` lists what could not be fixed.