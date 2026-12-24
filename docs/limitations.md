# Limitations

These limits apply to every number in the generated `README.md` and
`results/summary.json`.

- **Question-set size.** The dev question set is small. The rendered README
  reports the exact question count and per-category split from
  `results/summary.json`; small categories and three repeats mean subgroup
  cells are small and interval estimates would be wide. Treat the results as a
  competence demonstration on this generated set, not a population estimate.
- **Two diseases only.** The snapshot covers type 2 diabetes and rheumatoid
  arthritis. Target selection, association bands, evidence availability and
  tractability differ in other diseases; nothing here establishes performance
  outside these two disease contexts.
- **Snapshot staleness.** The evaluation is pinned to one Open Targets Platform
  data release and query date recorded in `data/snapshot/SNAPSHOT.json` and the
  README. Later platform updates can add evidence, change scores, or revise
  target symbols and safety records, so the stored answers and expected
  answers are only valid for this snapshot.
- **Memorisation.** The model has read about well-known targets. A correct
  answer can come from model memory rather than retrieved records; the audit
  separates supported from unsupported claims, and results are reported for
  well-studied and little-studied targets, but the no-tools control and
  memorisation cannot be completely separated for famous targets. The prompt's
  worked examples are themselves dev questions; the README reports the
  leakage-excluded figures alongside the all-dev figures.
- **Model variability.** The router aliases a model that can change behind the
  alias; every run records the resolved model name, flags changes within a run,
  and the evaluation uses three repeats to expose spread. Results are for the
  recorded model and provider only, not a claim about other models or prompts.
- **LLM-judge share.** Scoring and claim auditing are code over the snapshot
  and stored records. No LLM judge is used in the scoring or auditing path, so
  the LLM-judge share is zero; the residual error is record-matching and
  scorer-rule error, documented through the hand-labelled samples in the
  README and `NOTES.md`.
- **Development split only until Task 13.** All reported numbers are from the
  development split. The held-out test split is sealed and untouched until
  Task 13; no test-split result exists yet, and the README is explicitly
  labelled as development results.
- **Auditor record matching.** Audited evidence support is a lower bound.
  Independent hand-labelled samples of misattributed claims found that the
  flagged claims were citation-sound auditor-matching failures; the known
  gaps include unaliased predicate spellings, drug-row and field-definition
  record shapes absent from the index, extra-claim object shapes, and
  aggregate claims matched to a child record rather than the parent target
  record. `NOTES.md` records the hand-checks and the service screenshot
  example.
