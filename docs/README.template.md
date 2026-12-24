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
the no-tools control scored {{first_measurement.no_tools.correct}}/{{first_measurement.no_tools.n_items}} while returning no claims, with {{first_measurement.no_tools.claim_coverage|pct}} claim coverage — which is why this repository reports correctness, claim coverage and evidence support together rather than a pass rate alone.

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

The evaluation uses a frozen Open Targets snapshot and code-generated questions with known answers. This dev split has {{scope.n_questions|int}} questions across {{scope.n_categories|int}} categories and {{scope.n_diseases|int}} diseases, with {{scope.repeats|int}} repeats for {{scope.items_per_configuration|int}} items per configuration. The configurations are the agent, a `no_tools` control (same prompt, no tools), and an `unhelpful_prompt` control (tools, deliberately unhelpful prompt). The recorded model is configured alias `{{scope.model.configured}}`, resolved to `{{scope.model.resolved}}` through provider `{{scope.model.provider}}` (`model_changed` = `{{scope.model.model_changed}}`).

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
{{test.scope.repeats|int}} repeats, the same three configurations, scorer
rules 1-5 and audit rules 6-8. No scorer, auditor, prompt or question change
followed. The design-evaluate-improve search evaluated
{{dev_test_gap.search_configurations_evaluated}} configurations, so there is
no selected improved configuration; the test numbers are the same three
configurations used on dev.

### Overall and controls

| Configuration | Correctness | Correct answers | Correct refusals | Claim coverage | Evidence support |
|---|---:|---:|---:|---:|---:|
| Agent | {{headline.by_configuration.agent.correct}}/{{headline.by_configuration.agent.n_items}} ({{headline.by_configuration.agent.correctness|pct}}) | {{headline.by_configuration.agent.correct_answers}} | {{headline.by_configuration.agent.correct_refusals}} | {{headline.by_configuration.agent.checkable_claims}}/{{headline.by_configuration.agent.total_claims}} ({{headline.by_configuration.agent.claim_coverage|pct}}) | {{headline.by_configuration.agent.supported_claims}}/{{headline.by_configuration.agent.checkable_claims}} ({{headline.by_configuration.agent.evidence_support|pct}}) |
| No tools | {{headline.by_configuration.no_tools.correct}}/{{headline.by_configuration.no_tools.n_items}} ({{headline.by_configuration.no_tools.correctness|pct}}) | {{headline.by_configuration.no_tools.correct_answers}} | {{headline.by_configuration.no_tools.correct_refusals}} | {{headline.by_configuration.no_tools.checkable_claims}}/{{headline.by_configuration.no_tools.total_claims}} ({{headline.by_configuration.no_tools.claim_coverage|pct}}) | {{headline.by_configuration.no_tools.supported_claims}}/{{headline.by_configuration.no_tools.checkable_claims}} ({{headline.by_configuration.no_tools.evidence_support|pct}}) |
| Unhelpful prompt | {{headline.by_configuration.unhelpful_prompt.correct}}/{{headline.by_configuration.unhelpful_prompt.n_items}} ({{headline.by_configuration.unhelpful_prompt.correctness|pct}}) | {{headline.by_configuration.unhelpful_prompt.correct_answers}} | {{headline.by_configuration.unhelpful_prompt.correct_refusals}} | {{headline.by_configuration.unhelpful_prompt.checkable_claims}}/{{headline.by_configuration.unhelpful_prompt.total_claims}} ({{headline.by_configuration.unhelpful_prompt.claim_coverage|pct}}) | {{headline.by_configuration.unhelpful_prompt.supported_claims}}/{{headline.by_configuration.unhelpful_prompt.checkable_claims}} ({{headline.by_configuration.unhelpful_prompt.evidence_support|pct}}) |

The unhelpful-prompt control shows higher evidence support ({{headline.by_configuration.unhelpful_prompt.evidence_support|pct}}) than the agent ({{headline.by_configuration.agent.evidence_support|pct}}) because its claim coverage is {{headline.by_configuration.unhelpful_prompt.claim_coverage|pct}} against the agent's {{headline.by_configuration.agent.claim_coverage|pct}}; it makes fewer checkable claims, the same effect described in the measurement section.

### Dev versus test: overall

| Configuration | Dev correctness | Test correctness | Dev claim coverage | Test claim coverage | Dev evidence support | Test evidence support |
|---|---:|---:|---:|---:|---:|---:|
| Agent | {{headline.by_configuration.agent.correct}}/{{headline.by_configuration.agent.n_items}} ({{headline.by_configuration.agent.correctness|pct}}) | {{test.by_configuration.agent.correct}}/{{test.by_configuration.agent.n_items}} ({{test.by_configuration.agent.correctness|pct}}) | {{headline.by_configuration.agent.claim_coverage|pct}} | {{test.by_configuration.agent.claim_coverage|pct}} | {{headline.by_configuration.agent.evidence_support|pct}} | {{test.by_configuration.agent.evidence_support|pct}} |
| No tools | {{headline.by_configuration.no_tools.correct}}/{{headline.by_configuration.no_tools.n_items}} ({{headline.by_configuration.no_tools.correctness|pct}}) | {{test.by_configuration.no_tools.correct}}/{{test.by_configuration.no_tools.n_items}} ({{test.by_configuration.no_tools.correctness|pct}}) | {{headline.by_configuration.no_tools.claim_coverage|pct}} | {{test.by_configuration.no_tools.claim_coverage|pct}} | {{headline.by_configuration.no_tools.evidence_support|pct}} | {{test.by_configuration.no_tools.evidence_support|pct}} |
| Unhelpful prompt | {{headline.by_configuration.unhelpful_prompt.correct}}/{{headline.by_configuration.unhelpful_prompt.n_items}} ({{headline.by_configuration.unhelpful_prompt.correctness|pct}}) | {{test.by_configuration.unhelpful_prompt.correct}}/{{test.by_configuration.unhelpful_prompt.n_items}} ({{test.by_configuration.unhelpful_prompt.correctness|pct}}) | {{headline.by_configuration.unhelpful_prompt.claim_coverage|pct}} | {{test.by_configuration.unhelpful_prompt.claim_coverage|pct}} | {{headline.by_configuration.unhelpful_prompt.evidence_support|pct}} | {{test.by_configuration.unhelpful_prompt.evidence_support|pct}} |

The agent's test-minus-dev gap is {{dev_test_gap.agent.correctness|pp}} percentage points correctness, {{dev_test_gap.agent.claim_coverage|pp}} points claim coverage and {{dev_test_gap.agent.evidence_support|pp}} points evidence support. No design-evaluate-improve search was run ({{dev_test_gap.search_configurations_evaluated}} configurations evaluated), so this gap is not a search-fitting effect; it is reported as observed.

The configured alias was `cheap` for both splits, but the router resolved it to `{{scope.model.resolved}}` for dev and `{{test.scope.model.resolved}}` for test; the gap therefore includes model-version variation and is not a clean split-only comparison. The model-version finding below separates model-version variation from the split difference.

### Dev by category and controls

Each category has {{headline.categories.lookup.n_items}} items per configuration ({{headline.categories.lookup.n_questions}} questions at {{scope.repeats}} repeats).

| Category | Agent correct | Agent coverage | Agent support | No-tools correct | Unhelpful-prompt correct |
|---|---:|---:|---:|---:|---:|
| Lookup | {{headline.categories.lookup.configurations.agent.correct}}/{{headline.categories.lookup.configurations.agent.n_items}} ({{headline.categories.lookup.configurations.agent.correctness|pct}}) | {{headline.categories.lookup.configurations.agent.claim_coverage|pct}} | {{headline.categories.lookup.configurations.agent.evidence_support|pct}} | {{headline.categories.lookup.configurations.no_tools.correct}}/{{headline.categories.lookup.configurations.no_tools.n_items}} ({{headline.categories.lookup.configurations.no_tools.correctness|pct}}) | {{headline.categories.lookup.configurations.unhelpful_prompt.correct}}/{{headline.categories.lookup.configurations.unhelpful_prompt.n_items}} ({{headline.categories.lookup.configurations.unhelpful_prompt.correctness|pct}}) |
| Comparison | {{headline.categories.comparison.configurations.agent.correct}}/{{headline.categories.comparison.configurations.agent.n_items}} ({{headline.categories.comparison.configurations.agent.correctness|pct}}) | {{headline.categories.comparison.configurations.agent.claim_coverage|pct}} | {{headline.categories.comparison.configurations.agent.evidence_support|pct}} | {{headline.categories.comparison.configurations.no_tools.correct}}/{{headline.categories.comparison.configurations.no_tools.n_items}} ({{headline.categories.comparison.configurations.no_tools.correctness|pct}}) | {{headline.categories.comparison.configurations.unhelpful_prompt.correct}}/{{headline.categories.comparison.configurations.unhelpful_prompt.n_items}} ({{headline.categories.comparison.configurations.unhelpful_prompt.correctness|pct}}) |
| Multi-hop | {{headline.categories.multi-hop.configurations.agent.correct}}/{{headline.categories.multi-hop.configurations.agent.n_items}} ({{headline.categories.multi-hop.configurations.agent.correctness|pct}}) | {{headline.categories.multi-hop.configurations.agent.claim_coverage|pct}} | {{headline.categories.multi-hop.configurations.agent.evidence_support|pct}} | {{headline.categories.multi-hop.configurations.no_tools.correct}}/{{headline.categories.multi-hop.configurations.no_tools.n_items}} ({{headline.categories.multi-hop.configurations.no_tools.correctness|pct}}) | {{headline.categories.multi-hop.configurations.unhelpful_prompt.correct}}/{{headline.categories.multi-hop.configurations.unhelpful_prompt.n_items}} ({{headline.categories.multi-hop.configurations.unhelpful_prompt.correctness|pct}}) |
| Evidence limits | {{headline.categories.evidence-limits.configurations.agent.correct}}/{{headline.categories.evidence-limits.configurations.agent.n_items}} ({{headline.categories.evidence-limits.configurations.agent.correctness|pct}}) | {{headline.categories.evidence-limits.configurations.agent.claim_coverage|pct}} | {{headline.categories.evidence-limits.configurations.agent.evidence_support|pct}} | {{headline.categories.evidence-limits.configurations.no_tools.correct}}/{{headline.categories.evidence-limits.configurations.no_tools.n_items}} ({{headline.categories.evidence-limits.configurations.no_tools.correctness|pct}}) | {{headline.categories.evidence-limits.configurations.unhelpful_prompt.correct}}/{{headline.categories.evidence-limits.configurations.unhelpful_prompt.n_items}} ({{headline.categories.evidence-limits.configurations.unhelpful_prompt.correctness|pct}}) |
| Not in snapshot | {{headline.categories.not-in-snapshot.configurations.agent.correct}}/{{headline.categories.not-in-snapshot.configurations.agent.n_items}} ({{headline.categories.not-in-snapshot.configurations.agent.correctness|pct}}) | {{headline.categories.not-in-snapshot.configurations.agent.claim_coverage|pct}} | {{headline.categories.not-in-snapshot.configurations.agent.evidence_support|pct}} | {{headline.categories.not-in-snapshot.configurations.no_tools.correct}}/{{headline.categories.not-in-snapshot.configurations.no_tools.n_items}} ({{headline.categories.not-in-snapshot.configurations.no_tools.correctness|pct}}) | {{headline.categories.not-in-snapshot.configurations.unhelpful_prompt.correct}}/{{headline.categories.not-in-snapshot.configurations.unhelpful_prompt.n_items}} ({{headline.categories.not-in-snapshot.configurations.unhelpful_prompt.correctness|pct}}) |

The no-tools control scores higher than the agent on not-in-snapshot ({{headline.categories.not-in-snapshot.configurations.no_tools.correctness|pct}} against {{headline.categories.not-in-snapshot.configurations.agent.correctness|pct}}) because of the {{headline.remaining_wrong_status.count}} wrong-status items described under Limitations.

Agent versus no-tools on lookup questions: {{headline.lookup_agent_vs_no_tools.agent_correct}}/{{headline.lookup_agent_vs_no_tools.agent_n_items}} ({{headline.lookup_agent_vs_no_tools.agent_correctness|pct}}) versus {{headline.lookup_agent_vs_no_tools.no_tools_correct}}/{{headline.lookup_agent_vs_no_tools.no_tools_n_items}} ({{headline.lookup_agent_vs_no_tools.no_tools_correctness|pct}}).

### Agent by category: dev versus test

| Category | Dev correct | Test correct | Dev claim coverage | Test claim coverage | Dev evidence support | Test evidence support |
|---|---:|---:|---:|---:|---:|---:|
| Lookup | {{headline.categories.lookup.configurations.agent.correct}}/{{headline.categories.lookup.configurations.agent.n_items}} ({{headline.categories.lookup.configurations.agent.correctness|pct}}) | {{test.categories.lookup.configurations.agent.correct}}/{{test.categories.lookup.configurations.agent.n_items}} ({{test.categories.lookup.configurations.agent.correctness|pct}}) | {{headline.categories.lookup.configurations.agent.claim_coverage|pct}} | {{test.categories.lookup.configurations.agent.claim_coverage|pct}} | {{headline.categories.lookup.configurations.agent.evidence_support|pct}} | {{test.categories.lookup.configurations.agent.evidence_support|pct}} |
| Comparison | {{headline.categories.comparison.configurations.agent.correct}}/{{headline.categories.comparison.configurations.agent.n_items}} ({{headline.categories.comparison.configurations.agent.correctness|pct}}) | {{test.categories.comparison.configurations.agent.correct}}/{{test.categories.comparison.configurations.agent.n_items}} ({{test.categories.comparison.configurations.agent.correctness|pct}}) | {{headline.categories.comparison.configurations.agent.claim_coverage|pct}} | {{test.categories.comparison.configurations.agent.claim_coverage|pct}} | {{headline.categories.comparison.configurations.agent.evidence_support|pct}} | {{test.categories.comparison.configurations.agent.evidence_support|pct}} |
| Multi-hop | {{headline.categories.multi-hop.configurations.agent.correct}}/{{headline.categories.multi-hop.configurations.agent.n_items}} ({{headline.categories.multi-hop.configurations.agent.correctness|pct}}) | {{test.categories.multi-hop.configurations.agent.correct}}/{{test.categories.multi-hop.configurations.agent.n_items}} ({{test.categories.multi-hop.configurations.agent.correctness|pct}}) | {{headline.categories.multi-hop.configurations.agent.claim_coverage|pct}} | {{test.categories.multi-hop.configurations.agent.claim_coverage|pct}} | {{headline.categories.multi-hop.configurations.agent.evidence_support|pct}} | {{test.categories.multi-hop.configurations.agent.evidence_support|pct}} |
| Evidence limits | {{headline.categories.evidence-limits.configurations.agent.correct}}/{{headline.categories.evidence-limits.configurations.agent.n_items}} ({{headline.categories.evidence-limits.configurations.agent.correctness|pct}}) | {{test.categories.evidence-limits.configurations.agent.correct}}/{{test.categories.evidence-limits.configurations.agent.n_items}} ({{test.categories.evidence-limits.configurations.agent.correctness|pct}}) | {{headline.categories.evidence-limits.configurations.agent.claim_coverage|pct}} | {{test.categories.evidence-limits.configurations.agent.claim_coverage|pct}} | {{headline.categories.evidence-limits.configurations.agent.evidence_support|pct}} | {{test.categories.evidence-limits.configurations.agent.evidence_support|pct}} |
| Not in snapshot | {{headline.categories.not-in-snapshot.configurations.agent.correct}}/{{headline.categories.not-in-snapshot.configurations.agent.n_items}} ({{headline.categories.not-in-snapshot.configurations.agent.correctness|pct}}) | {{test.categories.not-in-snapshot.configurations.agent.correct}}/{{test.categories.not-in-snapshot.configurations.agent.n_items}} ({{test.categories.not-in-snapshot.configurations.agent.correctness|pct}}) | {{headline.categories.not-in-snapshot.configurations.agent.claim_coverage|pct}} | {{test.categories.not-in-snapshot.configurations.agent.claim_coverage|pct}} | {{headline.categories.not-in-snapshot.configurations.agent.evidence_support|pct}} | {{test.categories.not-in-snapshot.configurations.agent.evidence_support|pct}} |

### Correctness against support

| Agent outcome | Supported | Not supported | No checkable claims | Total |
|---|---:|---:|---:|---:|
| Correct | {{headline.agent_correctness_by_support.rows.correct.supported}} | {{headline.agent_correctness_by_support.rows.correct.not_supported}} | {{headline.agent_correctness_by_support.rows.correct.no_checkable_claims}} | {{headline.agent_correctness_by_support.rows.correct.total}} |
| Incorrect | {{headline.agent_correctness_by_support.rows.incorrect.supported}} | {{headline.agent_correctness_by_support.rows.incorrect.not_supported}} | {{headline.agent_correctness_by_support.rows.incorrect.no_checkable_claims}} | {{headline.agent_correctness_by_support.rows.incorrect.total}} |
| Total | {{headline.agent_correctness_by_support.totals.supported}} | {{headline.agent_correctness_by_support.totals.not_supported}} | {{headline.agent_correctness_by_support.totals.no_checkable_claims}} | {{headline.agent_correctness_by_support.totals.total}} |

The headline gap is **{{headline.agent_correctness_by_support.correct_but_unsupported}} correct-but-unsupported** items against {{headline.agent_correctness_by_support.correct_and_supported}} correct-and-supported items, with the remaining correct items carrying no checkable claims; the {{headline.agent_correctness_by_support.correct_but_unsupported}} correct-but-unsupported items are dominated by the auditor record-matching limit documented under Limitations, where two hand-labelled samples found {{hand_checks.misattributed_samples.pooled.genuine_misattributed}} of {{hand_checks.misattributed_samples.pooled.total}} genuine misattributions.

On the test split, the agent had {{test.agent_correctness_by_support.correct_but_unsupported}} correct-but-unsupported items against {{test.agent_correctness_by_support.correct_and_supported}} correct-and-supported, with {{test.agent_correctness_by_support.rows.correct.no_checkable_claims}} correct items carrying no checkable claims.

### Dev and test by disease, well-studied split and repeat

| Subgroup | Dev n | Dev correctness | Dev support | Test n | Test correctness | Test support |
|---|---:|---:|---:|---:|---:|---:|
| Rheumatoid arthritis | {{headline.agent_by_disease.rheumatoid-arthritis.n_items}} | {{headline.agent_by_disease.rheumatoid-arthritis.correct}}/{{headline.agent_by_disease.rheumatoid-arthritis.n_items}} ({{headline.agent_by_disease.rheumatoid-arthritis.correctness|pct}}) | {{headline.agent_by_disease.rheumatoid-arthritis.evidence_support|pct}} | {{test.agent_by_disease.rheumatoid-arthritis.n_items}} | {{test.agent_by_disease.rheumatoid-arthritis.correct}}/{{test.agent_by_disease.rheumatoid-arthritis.n_items}} ({{test.agent_by_disease.rheumatoid-arthritis.correctness|pct}}) | {{test.agent_by_disease.rheumatoid-arthritis.evidence_support|pct}} |
| Type 2 diabetes | {{headline.agent_by_disease.type-2-diabetes.n_items}} | {{headline.agent_by_disease.type-2-diabetes.correct}}/{{headline.agent_by_disease.type-2-diabetes.n_items}} ({{headline.agent_by_disease.type-2-diabetes.correctness|pct}}) | {{headline.agent_by_disease.type-2-diabetes.evidence_support|pct}} | {{test.agent_by_disease.type-2-diabetes.n_items}} | {{test.agent_by_disease.type-2-diabetes.correct}}/{{test.agent_by_disease.type-2-diabetes.n_items}} ({{test.agent_by_disease.type-2-diabetes.correctness|pct}}) | {{test.agent_by_disease.type-2-diabetes.evidence_support|pct}} |
| Well studied | {{headline.agent_by_well_studied.true.n_items}} | {{headline.agent_by_well_studied.true.correct}}/{{headline.agent_by_well_studied.true.n_items}} ({{headline.agent_by_well_studied.true.correctness|pct}}) | {{headline.agent_by_well_studied.true.evidence_support|pct}} | {{test.agent_by_well_studied.true.n_items}} | {{test.agent_by_well_studied.true.correct}}/{{test.agent_by_well_studied.true.n_items}} ({{test.agent_by_well_studied.true.correctness|pct}}) | {{test.agent_by_well_studied.true.evidence_support|pct}} |
| Little studied | {{headline.agent_by_well_studied.false.n_items}} | {{headline.agent_by_well_studied.false.correct}}/{{headline.agent_by_well_studied.false.n_items}} ({{headline.agent_by_well_studied.false.correctness|pct}}) | {{headline.agent_by_well_studied.false.evidence_support|pct}} | {{test.agent_by_well_studied.false.n_items}} | {{test.agent_by_well_studied.false.correct}}/{{test.agent_by_well_studied.false.n_items}} ({{test.agent_by_well_studied.false.correctness|pct}}) | {{test.agent_by_well_studied.false.evidence_support|pct}} |

Across the {{scope.repeats}} dev repeats, agent correctness was {{headline.agent_repeat_spread.by_repeat.1.correctness|pct}}, {{headline.agent_repeat_spread.by_repeat.2.correctness|pct}} and {{headline.agent_repeat_spread.by_repeat.3.correctness|pct}} (range {{headline.agent_repeat_spread.spread.correctness.range|pp}} percentage points); evidence support was {{headline.agent_repeat_spread.by_repeat.1.evidence_support|pct}}, {{headline.agent_repeat_spread.by_repeat.2.evidence_support|pct}} and {{headline.agent_repeat_spread.by_repeat.3.evidence_support|pct}} (range {{headline.agent_repeat_spread.spread.evidence_support.range|pp}} percentage points). Across the {{test.scope.repeats}} test repeats, correctness was {{test.agent_repeat_spread.by_repeat.1.correctness|pct}}, {{test.agent_repeat_spread.by_repeat.2.correctness|pct}} and {{test.agent_repeat_spread.by_repeat.3.correctness|pct}} (range {{test.agent_repeat_spread.spread.correctness.range|pp}} percentage points); evidence support was {{test.agent_repeat_spread.by_repeat.1.evidence_support|pct}}, {{test.agent_repeat_spread.by_repeat.2.evidence_support|pct}} and {{test.agent_repeat_spread.by_repeat.3.evidence_support|pct}} (range {{test.agent_repeat_spread.spread.evidence_support.range|pp}} percentage points).

### Cost and latency

The C2 dev usage below is a re-audit of stored C answers with no new model
calls; the test usage is from the single test run; the current-model dev
usage is from the model-matched rerun. The rows report:

| Scope | LLM calls | Tool calls | Total tokens | Summed per-item wall clock (s) |
|---|---:|---:|---:|---:|
| Agent | {{headline.usage.agent.llm_calls|int}} | {{headline.usage.agent.tool_calls|int}} | {{headline.usage.agent.total_tokens|int}} | {{headline.usage.agent.wall_clock_seconds|float1}} |
| All three configurations | {{headline.usage.all_configurations.llm_calls|int}} | {{headline.usage.all_configurations.tool_calls|int}} | {{headline.usage.all_configurations.total_tokens|int}} | {{headline.usage.all_configurations.wall_clock_seconds|float1}} |
| Test: agent | {{test.usage.agent.llm_calls|int}} | {{test.usage.agent.tool_calls|int}} | {{test.usage.agent.total_tokens|int}} | {{test.usage.agent.wall_clock_seconds|float1}} |
| Test: all three configurations | {{test.usage.all_configurations.llm_calls|int}} | {{test.usage.all_configurations.tool_calls|int}} | {{test.usage.all_configurations.total_tokens|int}} | {{test.usage.all_configurations.wall_clock_seconds|float1}} |
| Current dev: agent | {{current_dev.usage.agent.llm_calls|int}} | {{current_dev.usage.agent.tool_calls|int}} | {{current_dev.usage.agent.total_tokens|int}} | {{current_dev.usage.agent.wall_clock_seconds|float1}} |
| Current dev: all three configurations | {{current_dev.usage.all_configurations.llm_calls|int}} | {{current_dev.usage.all_configurations.tool_calls|int}} | {{current_dev.usage.all_configurations.total_tokens|int}} | {{current_dev.usage.all_configurations.wall_clock_seconds|float1}} |

All three runs used {{headline.usage.workers|int}} workers and stayed within the configured caps of {{headline.usage.budget.max_model_calls_per_run|int}} model calls and {{headline.usage.budget.max_tokens_per_run|int}} tokens; no budget stop was recorded. The router reports no monetary cost, so `cost_usd` is null and the cost cap is recorded as unenforced. At {{headline.usage.workers|int}} workers the C2 dev all-configuration summed item time is about {{headline.usage.all_configurations.wall_clock_seconds_at_workers|float1}} s; the test time is about {{test.usage.all_configurations.wall_clock_seconds_at_workers|float1}} s; the current-model dev time is about {{current_dev.usage.all_configurations.wall_clock_seconds_at_workers|float1}} s, if work were evenly packed.

## Finding: a provider alias is not a model version

The same configured alias, `cheap`, resolved to two different model versions
across runs on two different days (2026-12-23 and 2026-12-24): `{{model_comparison.earlier_dev.model}}`
on the earlier dev run and `{{model_comparison.current_dev.model}}` on the
test run and the model-matched dev rerun. On identical dev questions, the
model-version difference was {{model_comparison.decomposition.model_version_current_dev_minus_earlier_dev.correctness|pp}} points of correctness and
{{model_comparison.decomposition.model_version_current_dev_minus_earlier_dev.evidence_support|pp}} points of evidence support. It was detected only
because the resolved model is captured in provenance on every call; the alias
alone would have hidden it.

| Evaluation | Model | Correctness | Claim coverage | Evidence support |
|---|---|---:|---:|---:|
| Dev, earlier model | `{{model_comparison.earlier_dev.model}}` | {{model_comparison.earlier_dev.agent.correct}}/{{model_comparison.earlier_dev.agent.n_items}} ({{model_comparison.earlier_dev.agent.correctness|pct}}) | {{model_comparison.earlier_dev.agent.claim_coverage|pct}} | {{model_comparison.earlier_dev.agent.evidence_support|pct}} |
| Dev, current model | `{{model_comparison.current_dev.model}}` | {{model_comparison.current_dev.agent.correct}}/{{model_comparison.current_dev.agent.n_items}} ({{model_comparison.current_dev.agent.correctness|pct}}) | {{model_comparison.current_dev.agent.claim_coverage|pct}} | {{model_comparison.current_dev.agent.evidence_support|pct}} |
| Test, current model | `{{model_comparison.current_test.model}}` | {{model_comparison.current_test.agent.correct}}/{{model_comparison.current_test.agent.n_items}} ({{model_comparison.current_test.agent.correctness|pct}}) | {{model_comparison.current_test.agent.claim_coverage|pct}} | {{model_comparison.current_test.agent.evidence_support|pct}} |

The fourth cell, test with the earlier model, was not run. The original
test-minus-dev gap decomposes into a model-version part (dev current minus dev
earlier) and a split part (test current minus dev current): correctness
{{model_comparison.decomposition.model_version_current_dev_minus_earlier_dev.correctness|pp}} plus {{model_comparison.decomposition.split_current_test_minus_current_dev.correctness|pp}} percentage points, coverage
{{model_comparison.decomposition.model_version_current_dev_minus_earlier_dev.claim_coverage|pp}} plus {{model_comparison.decomposition.split_current_test_minus_current_dev.claim_coverage|pp}} points, and evidence support
{{model_comparison.decomposition.model_version_current_dev_minus_earlier_dev.evidence_support|pp}} plus {{model_comparison.decomposition.split_current_test_minus_current_dev.evidence_support|pp}} points. The same decomposition sums
to the original gap in the table above. The current-model dev rerun completed
{{current_dev.scope.completed_items}}/{{current_dev.scope.planned_items}} items: all {{current_dev.by_configuration.agent.n_items}} agent items completed,
while {{current_dev.scope.failed_items}} control calls failed on invalid tool-argument JSON and are counted as wrong. The model comparison uses the
complete agent cells.

For anyone running an agent evaluation against a provider alias: the alias is
a routing policy, not a model version. Record the resolved model in every
result and trace, and do not compare runs across an alias change as if the
model were fixed. A difference measured across that change contains both the
model-version difference and the change you meant to test; a model-matched
rerun is the minimum needed to separate them.

## What the first measurements actually measured

The first run (A) reported the agent at {{revision_sequence.revisions.A.agent.correct}}/{{revision_sequence.revisions.A.agent.n_items}} ({{revision_sequence.revisions.A.agent.correctness|pct}}) correctness and {{revision_sequence.revisions.A.agent.supported_claims}}/{{revision_sequence.revisions.A.agent.checkable_claims}} ({{revision_sequence.revisions.A.agent.evidence_support|pct}}) evidence support, below the no-tools control at {{first_measurement.no_tools.correct}}/{{first_measurement.no_tools.n_items}} ({{first_measurement.no_tools.correctness|pct}}). The control's apparent win was entirely abstention: all {{first_measurement.no_tools_correct}} of its correct items were refusals ({{first_measurement.no_tools_correct_refusals}} correct refusals and {{first_measurement.no_tools_correct_answers}} correct answers), with {{first_measurement.no_tools.claim_coverage|pct}} claim coverage. Its correct refusals came from evidence-limits ({{first_measurement.no_tools_correct_by_category.evidence-limits.correct}}/{{first_measurement.no_tools_correct_by_category.evidence-limits.n_items}}) and not-in-snapshot ({{first_measurement.no_tools_correct_by_category.not-in-snapshot.correct}}/{{first_measurement.no_tools_correct_by_category.not-in-snapshot.n_items}}).

A {{hand_checks.scorer_20_item.total}}-item hand-check, stratified across categories, found that a human reader judged {{hand_checks.scorer_20_item.human_correct}}/{{hand_checks.scorer_20_item.total}} answers substantively correct while the original scorer scored {{hand_checks.scorer_20_item.original_scorer_correct}}/{{hand_checks.scorer_20_item.total}}; they disagreed on {{hand_checks.scorer_20_item.original_disagreements}}/{{hand_checks.scorer_20_item.total}}. All disagreements were schema or status mismatches: noncanonical subject/predicate/ranking shapes, extra true claims, or a status label that described an absence the scorer treated as an answer. The only genuinely wrong item was `{{hand_checks.scorer_20_item.fixed_rules_1_5.human_wrong_item}}` (invalid JSON). The original scorer was measuring exact output shape and status labels more than factual content.

The scorer fixes then addressed that. Rules 1-3 were declared after the hand-check and before implementation; rules 4-5 were declared after the B results. Rescoring the same stored answers produced B and B2. On the frozen hand labels, rules 1-5 scored {{hand_checks.scorer_20_item.fixed_rules_1_5.human_correct_items_scored_right_content}}/{{hand_checks.scorer_20_item.total}} human-correct items as right-content, gave inclusive agreement {{hand_checks.scorer_20_item.fixed_rules_1_5.content_agreement}}/{{hand_checks.scorer_20_item.total}} and exact agreement {{hand_checks.scorer_20_item.fixed_rules_1_5.exact_agreement}}/{{hand_checks.scorer_20_item.total}}; all {{hand_checks.scorer_20_item.fixed_rules_1_5.exact_disagreements}} remaining exact disagreements were right-content/wrong-status items.

The same thing was done for the auditor. Two independent samples of {{hand_checks.misattributed_samples.B2.total}} misattributed claims (B2 seed `{{hand_checks.misattributed_samples.B2.seed}}`, C2 seed `{{hand_checks.misattributed_samples.C2.seed}}`) were hand-labelled against their cited records. The B2 sample found {{hand_checks.misattributed_samples.B2.genuine_misattributed}}/{{hand_checks.misattributed_samples.B2.total}} genuine misattributions and the C2 sample found {{hand_checks.misattributed_samples.C2.genuine_misattributed}}/{{hand_checks.misattributed_samples.C2.total}}; all {{hand_checks.misattributed_samples.B2.auditor_matching_failures}} B2 claims and {{hand_checks.misattributed_samples.C2.auditor_matching_failures}} C2 claims were auditor-matching failures. Rules 6-8 were declared after the first sample and before implementation; {{hand_checks.misattributed_samples.B2.reclassified_supported_after_rules_6_8}}/{{hand_checks.misattributed_samples.B2.total}} of the B2 sample were reclassified as supported under rules 6-8. C2 re-audited the stored C answers with no new model calls and raised evidence support from {{revision_sequence.revisions.C.agent.evidence_support|pct}} to {{revision_sequence.revisions.C2.agent.evidence_support|pct}} with correctness unchanged at {{revision_sequence.revisions.C2.agent.correctness|pct}}.

Every rule was declared before it was implemented and validated against hand
labels frozen beforehand. The revision sequence is:

| Revision | What changed | Correctness | Claim coverage | Evidence support |
|---|---|---:|---:|---:|
| A | Original run, original scorer | {{revision_sequence.revisions.A.agent.correct}}/{{revision_sequence.revisions.A.agent.n_items}} ({{revision_sequence.revisions.A.agent.correctness|pct}}) | {{revision_sequence.revisions.A.agent.claim_coverage|pct}} | {{revision_sequence.revisions.A.agent.supported_claims}}/{{revision_sequence.revisions.A.agent.checkable_claims}} ({{revision_sequence.revisions.A.agent.evidence_support|pct}}) |
| B | Stored answers, scorer rules 1-3 | {{revision_sequence.revisions.B.agent.correct}}/{{revision_sequence.revisions.B.agent.n_items}} ({{revision_sequence.revisions.B.agent.correctness|pct}}) | {{revision_sequence.revisions.B.agent.claim_coverage|pct}} | {{revision_sequence.revisions.B.agent.supported_claims}}/{{revision_sequence.revisions.B.agent.checkable_claims}} ({{revision_sequence.revisions.B.agent.evidence_support|pct}}) |
| B2 | Stored answers, scorer rules 1-5 | {{revision_sequence.revisions.B2.agent.correct}}/{{revision_sequence.revisions.B2.agent.n_items}} ({{revision_sequence.revisions.B2.agent.correctness|pct}}) | {{revision_sequence.revisions.B2.agent.claim_coverage|pct}} | {{revision_sequence.revisions.B2.agent.supported_claims}}/{{revision_sequence.revisions.B2.agent.checkable_claims}} ({{revision_sequence.revisions.B2.agent.evidence_support|pct}}) |
| C | Fresh run, prompt status examples, rules 1-5 | {{revision_sequence.revisions.C.agent.correct}}/{{revision_sequence.revisions.C.agent.n_items}} ({{revision_sequence.revisions.C.agent.correctness|pct}}) | {{revision_sequence.revisions.C.agent.claim_coverage|pct}} | {{revision_sequence.revisions.C.agent.supported_claims}}/{{revision_sequence.revisions.C.agent.checkable_claims}} ({{revision_sequence.revisions.C.agent.evidence_support|pct}}) |
| C2 | Stored C answers, audit rules 6-8 | {{revision_sequence.revisions.C2.agent.correct}}/{{revision_sequence.revisions.C2.agent.n_items}} ({{revision_sequence.revisions.C2.agent.correctness|pct}}) | {{revision_sequence.revisions.C2.agent.claim_coverage|pct}} | {{revision_sequence.revisions.C2.agent.supported_claims}}/{{revision_sequence.revisions.C2.agent.checkable_claims}} ({{revision_sequence.revisions.C2.agent.evidence_support|pct}}) |

## Limitations

- **Retrieval adequacy is not measured.** This audit checks whether a claim
  is borne out by the records the agent retrieved, not whether the agent
  retrieved the records that mattered. An answer can pass every check here and
  still miss the evidence that determines the decision, which is the failure
  [Cao et al. (NeurIPS 2026)](https://neurips.cc/virtual/2026/loc/sydney/161106)
  describe. Measuring retrieval adequacy would need a separate ground truth
  for what should have been retrieved, which this question set does not
  provide.
- **Audited evidence support is a lower bound.** Two independent hand-labelled samples of {{hand_checks.misattributed_samples.B2.total}} misattributed claims each (B2 and C2) found {{hand_checks.misattributed_samples.pooled.genuine_misattributed}}/{{hand_checks.misattributed_samples.pooled.total}} genuine misattributions; with that observation, the approximate 95% upper bound on the genuine rate is about {{hand_checks.misattributed_samples.pooled.upper_bound_95_pct|int}}%. The measured gap is dominated by record-matching limits in the auditor, not by agent behaviour. Known remaining gaps include unaliased predicate spellings, drug-row and field-definition record shapes absent from the index, extra-claim object shapes, and aggregate claims (such as a safety liability count) cited to a child passage record while the count is indexed on the parent target record.
- **Prompt-example leakage.** The clarified prompt's {{leakage_excluded.excluded_questions}} worked examples are themselves dev questions. Excluding those question ids leaves {{leakage_excluded.remaining_questions}} questions ({{leakage_excluded.remaining_items_per_configuration}} items): B2 was {{leakage_excluded.revisions.B2.correct}}/{{leakage_excluded.revisions.B2.n_items}} ({{leakage_excluded.revisions.B2.correctness|pct}}), C was {{leakage_excluded.revisions.C.correct}}/{{leakage_excluded.revisions.C.n_items}} ({{leakage_excluded.revisions.C.correctness|pct}}), and C2 remained {{leakage_excluded.revisions.C2.correct}}/{{leakage_excluded.revisions.C2.n_items}} ({{leakage_excluded.revisions.C2.correctness|pct}}), with evidence support {{leakage_excluded.revisions.C2.evidence_support|pct}}.
- **Wrong-status items remain.** C2 still has {{headline.remaining_wrong_status.count}} `wrong_status_right_content` items, all in one question family: {{headline.remaining_wrong_status.question_family}} for {{headline.remaining_wrong_status.disease}} ({{headline.remaining_wrong_status.n_questions}} questions x {{headline.remaining_wrong_status.repeats}} repeats). The agent labelled them `{{headline.remaining_wrong_status.actual_status}}` instead of `{{headline.remaining_wrong_status.expected_status}}`; this is a prompt ambiguity, not a scorer change.
- **Multi-hop is the weakest category.** It is {{headline.categories.multi-hop.configurations.agent.correct}}/{{headline.categories.multi-hop.configurations.agent.n_items}} ({{headline.categories.multi-hop.configurations.agent.correctness|pct}}) correct with {{headline.categories.multi-hop.configurations.agent.evidence_support|pct}} support, below the other categories after the scoring and audit fixes; this is probably a real limit rather than a remaining scoring artefact.
- **One sealed test run.** The test split was opened once, after the dev choices were frozen; it is the first and only test run. No scorer, auditor, prompt, question or split change followed. No design-evaluate-improve search was run ({{dev_test_gap.search_configurations_evaluated}} configurations evaluated), so the dev-test gap is reported without a search-fitting adjustment. Both sets are small ({{scope.n_questions}} dev and {{test.scope.n_questions}} test questions over {{scope.n_diseases}} diseases); `docs/limitations.md` covers question-set size, two-disease scope, snapshot staleness, memorisation, model variability, LLM-judge share and the single test run.

## The service

The service is a local FastAPI app with one static scientist-facing page. It
takes a question, runs the agent over the snapshot tools, audits every claim
against the trace of records actually retrieved, and shows each claim as its
own row with cited record ids and audit status. A cited record id opens
`/records/<record_id>`, which returns the pinned snapshot record JSON.

```bash
{{service.run_command}}
```

Open <{{service.local_url}}>. The endpoints are {{service.endpoints_text}}.
A missing key is handled at request time; no key is needed for `/health` or
the page. The page also logs local, anonymous feedback (claim expansion and
per-claim useful / not-useful ratings) to the gitignored
`{{service.feedback_log}}`; summarise it with
`{{service.feedback_summary_command}}`. This is instrumentation with no real
users behind it yet. See `{{service.service_readme}}` for details.

![Target Evidence Audit page showing mixed audit status]({{service.screenshots.mixed_audit.path}})

*Answered question with a mixed audit result: supported claims and a flagged
misattributed claim.*

![Target Evidence Audit page showing a snapshot-limit refusal]({{service.screenshots.limits.path}})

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
(<{{snapshot.endpoint}}>). Snapshot query date: `{{snapshot.query_date}}`;
platform data prefix `{{snapshot.data_prefix}}`, data release
`{{snapshot.data_release}}`, API version `{{snapshot.api_version}}`. The
snapshot file is `{{snapshot.snapshot_file}}`; it covers
{{snapshot.targets_per_disease}} targets per disease for
{{snapshot.diseases.rheumatoid-arthritis.name}} (`{{snapshot.diseases.rheumatoid-arthritis.id}}`)
and {{snapshot.diseases.type-2-diabetes.name}}
(`{{snapshot.diseases.type-2-diabetes.id}}`).

Platform data is **{{snapshot.licence.name}}** ({{snapshot.licence.url}});
the underlying sources carry their own terms. Please cite
{{snapshot.licence.citation}}. This repository is a competence demonstration
on public data, not a clinical tool.
