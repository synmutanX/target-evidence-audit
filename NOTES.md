# NOTES

## Log

- Task 1: initialised the repository skeleton. Created `pyproject.toml`, the
  package layout (`agent/`, `mcp_server/`, `service/`, `configs/`, `docs/`,
  `data/snapshot/`, `results/`, `traces/example/`), `.gitignore`,
  `.env.example`, `configs/default.yaml`, `.githooks/pre-commit`, and the
  supporting skeleton files. No model calls were made.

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

## Spend log

- No model calls. Total spend: $0.00.
