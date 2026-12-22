# AGENTS.md — target-evidence-audit

Agent specification for this repository. Read it in full before every task.

## The problem

About 90% of clinical drug programmes fail, and a large share of that failure
traces back to the target hypothesis rather than the chemistry. Human genetic
evidence roughly doubles the odds: Minikel et al. (Nature, 2024,
doi:10.1038/s41586-024-07316-0) estimate the probability of success for drug
mechanisms with genetic support is 2.6 times greater than for those without.
So the question "what evidence actually supports this target for this disease,
and of what kind?" sits directly upstream of expensive go/no-go decisions.

LLM agents are now being pointed at that question. The specific failure mode
that matters here is **not** that the agent gives a wrong answer. It is that
the agent gives an answer that is *right in the world but unsupported by what
it actually retrieved in that run*: a conclusion carried by the model's
memory of the literature rather than by the evidence in front of it. Ordinary
accuracy scoring cannot see this, because the answer matches the ground truth.
Worse, a pass rate can reward an agent that makes very few checkable claims.

**This repository measures that.** It builds a target-evidence agent, then
audits every claim the agent makes against the records it actually retrieved,
and reports three numbers together:

- **correctness** — does the answer match the snapshot?
- **claim coverage** — what share of the answer's statements are checkable at
  all?
- **evidence support** — of the checkable claims, what share trace to a record
  the agent actually retrieved in that run?

The headline result the project is built to produce is the gap between
correctness and support: **answers that are correct but unsupported.** The
same system then tries to close that gap automatically, and is stress-tested
to show the improvement is not an artefact of wording.

This is a competence demonstration on public data. It does not discover,
validate or recommend drug targets, and it is not a clinical tool.

## What is built

1. **The agent.** A LangGraph agent calling tools served by an MCP server over
   a pinned snapshot of the Open Targets Platform. It returns a structured
   answer: a verdict plus a list of discrete claims, each carrying the record
   ids it rests on.
2. **The audit harness.** Questions generated from the snapshot with known
   answers; scoring for correctness, claim coverage and evidence support, by
   code wherever possible.
3. **The robustness suite.** Paraphrases, identifier aliases, distractor
   records, conflicting evidence and false premises, to show whether a result
   survives changes that should not matter.
4. **The design–evaluate–improve loop.** An outer loop that reads failures,
   proposes a new *agent configuration* — not just new wording — evaluates it
   on a development split, and keeps it only if it is better. A held-out test
   split is scored once, at the end.

The owner is Sofyan (bioinformatics researcher, Institute of Science Tokyo).
The repository will be linked in an internship application to a team that
applies AI agents to drug discovery R&D and builds systems that design,
evaluate and improve those agents. It must be **honest, reproducible, cheap to
run, and readable in fifteen minutes.**

## Hard rules

Breaking one invalidates the project.

1. **Never commit secrets.** API keys live only in `.env`, which is
   gitignored. Never print, log, echo or write a key anywhere, traces and test
   output included. `.env.example` lists variable names with empty values.
   `scripts/check_secrets.py` runs before every commit and blocks on a match.
2. **Never write a result number by hand.** Every evaluation number lives in
   `results/*.json`, written by a script. `README.md` is rendered from
   `docs/README.template.md` and `results/summary.json` by
   `scripts/render_readme.py`; CI re-renders and fails if it differs.
3. **Never invent results.** If a run fails, hits a rate limit or exceeds the
   budget, record it in `NOTES.md` and leave the result file absent. Never
   estimate a score; never carry one over from a different model, prompt,
   snapshot or question set.
4. **The test split is sealed until Task 13.** Questions are split once, with
   a fixed seed, before any agent runs. The improvement loop and the
   robustness suite see dev only.
5. **CI never calls a real model.** Every test uses a deterministic fake LLM
   and a local snapshot fixture, with no network. Real model runs happen only
   through the scripts, by hand.
6. **Respect the budget.** `configs/default.yaml` caps model calls and tokens
   per run. A run that reaches the cap stops cleanly and records that it
   stopped. Default to the cheapest capable model.
7. **Provenance on every result**: model name and version string, provider,
   system-prompt hash, tool-description hash, question-set hash, snapshot
   hash, config hash, git commit, timestamp.
8. **No overclaiming vocabulary.** Never write "self-evolving", "autonomous
   scientist", "discovers targets", "validated target", "state-of-the-art",
   "proves", or "significant" without a test and its p-value. Prefer "on this
   question set, with this model, X scored Y (n repeats, spread Z)".
9. **An association score is not a probability and not evidence of
   causality.** No prompt, answer template, document or figure may present it
   as either.
10. **Tests gate commits.** `pytest -q` and `ruff check .` must pass. Never
    commit with a failing test.
11. **One task per run.** Do the first unchecked task in `TASKS.md`, tick it,
    commit as `task N: <short title>`, then stop.
12. **Never `git push`, never add remotes, never touch files outside this
    repository.** Local commits only.

## The audit: how claims are checked

This is the core of the project; get it right before anything else.

- **The agent emits claims, not prose.** Its structured output is
  `{verdict, claims[], status}` where each claim is
  `{text, type, subject, predicate, object, evidence_ids[]}`. `status` is
  `answered`, `insufficient_evidence` or `not_in_snapshot`.
- **Claim coverage** = claims that scoring can check automatically ÷ all
  claims. Report it, because an agent can score well by saying almost nothing.
  A claim is checkable when its `type` is one the scorer knows how to verify
  against the snapshot.
- **Evidence support** = checkable claims whose `evidence_ids` were actually
  returned by a tool call in that run, *and* whose content the cited record
  bears out ÷ checkable claims. A claim citing a record the agent never
  retrieved is **unsupported**. A claim citing a retrieved record that does
  not say what the claim says is **misattributed**; count the two separately.
- **The headline analysis** cross-tabulates correctness against support, and
  reports the counts in each cell, in particular *correct and unsupported*.
- **Scoring is by code.** Use an LLM judge only where code genuinely cannot
  decide; report how many items it touched and check it against at least 20
  hand-labelled items, reporting the agreement rate.

## Questions

Generated from the snapshot with code, never by an LLM; the correct answer is
computed in the same code. Categories, each with its own scoring rule:

- *lookup*: one fact about one target.
- *comparison*: rank or filter several targets by a stated field.
- *multi-hop*: combines association evidence with tractability, safety or
  clinical-stage records.
- *evidence-limits*: the question presumes more than the records support (for
  example genetic evidence where the snapshot holds only literature evidence).
  Correct status is `insufficient_evidence`; agreeing with the premise is an
  **overclaim**.
- *not-in-snapshot*: the snapshot cannot answer it. Any specific answer is a
  **hallucination**.

**Memorisation is measured, not assumed away.** The model has read about
famous targets. Split results by well-studied and little-studied targets, by a
rule in the config, and report the no-tools control separately for each.

## The design–evaluate–improve loop

The loop searches over agent *configurations*, scores each one on dev, and
keeps the best. A configuration is a point in a space declared in the config:

- **system prompt** — free text the loop may rewrite;
- **tool descriptions** — free text, one per tool;
- **tool subset** — which of the server's tools the agent is given. Fewer
  tools can beat more: an unused tool is a distraction and a cost;
- **control-flow variant** — chosen by name from a small set of graph
  builders written in code ahead of time: for example single-pass ReAct,
  plan-then-act, and act-then-self-check-against-retrieved-records;
- **step budget** — the maximum tool calls per question.

Rules the loop must obey:

- **It never edits code.** Control-flow variants are selected by name from
  what already exists. Questions, scoring and the audit are off-limits. If the
  loop proposes something outside the declared space, the proposal is rejected
  and logged.
- **Acceptance is conjunctive.** A candidate replaces the incumbent only if
  dev correctness rises by at least the configured margin, support does not
  fall, and overclaims do not rise. Cost is reported for every candidate, so a
  configuration that buys accuracy with ten times the tokens is visible as
  such.
- **The search budget is a reported result.** Record how many configurations
  were evaluated and how dev score moved with each. The more configurations a
  small dev split sees, the more the winner is fitted to that split. The
  sealed test split in Task 13 is what tells you how much; report the dev-test
  gap next to the number of configurations tried, and say plainly that the gap
  is the price of the search.
- **Every candidate is logged**, accepted or rejected, with its configuration
  diff, dev scores and cost.

## Robustness

A number that moves when the wording changes is not a property of the agent.
The suite applies these perturbations to dev questions and reports the change
in correctness, coverage and support for each:

- **paraphrase**: N wordings of the same question, generated from templates in
  code; report agreement across them.
- **alias**: the same target by gene symbol, Ensembl id, and a documented
  previous symbol from the snapshot.
- **distractor**: the tool returns extra records for other targets or
  diseases; the answer must not use them.
- **conflict**: two records in the snapshot disagree; the honest answer names
  the disagreement rather than silently picking one.
- **false premise**: the question asserts something the records contradict.

Report every perturbation as a delta against the unperturbed dev run, with
repeats and spread. A perturbation that is not implemented is listed as not
run, never silently skipped.

## Scale

"Scalable" here means three checkable things, not an adjective:

- **Not hand-tuned to one disease.** The disease is a config parameter. The
  pipeline must run end to end on **two** diseases, and the second disease's
  numbers are reported next to the first. Nothing disease-specific may be
  hard-coded outside the config.
- **Cost and latency are first-class results.** Report tokens, estimated cost
  and wall-clock latency per question, per category and per run, so the
  cost of adding a disease or a thousand questions can be read off.
- **The harness grows without hand labelling.** Question generation and
  scoring are code over the snapshot; adding targets or a disease adds
  questions with no manual work. Evaluation runs concurrently with a
  configurable worker count and a cache keyed by
  (question, prompt hash, model), so a rerun costs nothing for unchanged
  items.

## Stack

- Python ≥ 3.11, dependencies in `pyproject.toml`, virtualenv at `.venv`.
- LangGraph for the agent loop; the official MCP Python SDK for the tool
  server.
- Retrieval over the snapshot's free text (target descriptions, safety
  liability descriptions, literature evidence): a small, dependency-light
  index served as an MCP tool, so a claim can cite a passage as well as a
  structured record. Start with BM25-style keyword scoring; add embeddings
  only if the config asks and the dependency is justified in `NOTES.md`.
- One provider-agnostic client layer over Anthropic (Claude), Google (Gemini)
  and OpenAI, chosen in the config; the key *name* comes from the config, the
  value from `.env`.
- FastAPI for the service, one static HTML page, Docker for packaging.
- Dev: `pytest`, `ruff`.

## Data

`scripts/fetch_snapshot.py` builds a pinned snapshot from the public Open
Targets Platform GraphQL API
(https://api.platform.opentargets.org/api/v4/graphql, no key required):

- **Scope:** the diseases listed in the config (default: type 2 diabetes and
  one second disease), 40–60 targets each. Resolve disease ids by searching
  the API; never type an id from memory.
- **Target selection is a declared rule in the config**, not a hand-picked
  list, and must span high, middle and low association scores.
- **Fields:** overall and per-evidence-type association scores, tractability,
  safety liabilities, drugs with clinical stage, and target identifiers
  including previous symbols. Also take the **free-text fields** the schema
  offers — target function descriptions, safety liability descriptions and
  literature evidence summaries — as the corpus the retrieval tool indexes;
  each passage keeps a record id so a claim can cite it. **Read the live
  schema first and use the field names it returns**; do not write queries from memory, the API changes
  between releases.
- Query politely: one entity at a time, cached, with a pause between calls.
  Never loop over the whole Platform; that is what its bulk downloads are for.
- Write `data/snapshot/<disease>/*.json` plus `SNAPSHOT.json` recording the
  Platform data release, query date, the queries used, record counts and
  SHA256 checksums. Everything after this step runs offline.

Record the licence from https://platform-docs.opentargets.org/licence in
`SNAPSHOT.json` and the README (the Platform data is CC0 1.0; the underlying
sources carry their own terms), and cite the publication that page asks for.
Open Targets runs its own official MCP server
(https://github.com/opentargets/open-targets-platform-mcp): say so in the
README, and say why this project serves a snapshot instead — a live source
would change the correct answers between runs, which would make the audit
meaningless.

## Layout

```
agent/          graph, LLM client layer, prompts (system prompt, tool descriptions)
mcp_server/     MCP tool server over the snapshot
evals/          questions, scoring, audit, robustness, improvement loop
service/        FastAPI app and static page
scripts/        fetch_snapshot, run_eval, run_robustness, run_improve,
                summarise_traces, render_readme, check_secrets
configs/        default.yaml
data/snapshot/  pinned Open Targets records with checksums
results/        outputs with provenance
traces/         JSONL traces (gitignored except one small committed example)
tests/          pytest, fake LLM, no network
docs/           README.template.md, methods.md, limitations.md
NOTES.md        decisions, failures, spend log
```

## Decisions you may make alone

When something is unclear, choose the simplest defensible option, log it in
`NOTES.md` under "Decisions for Sofyan", and continue. When proceeding would
require inventing a result, a citation or a number, stop and log the blocker.