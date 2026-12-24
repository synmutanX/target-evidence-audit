# Target Evidence Audit service

A local FastAPI service with one self-contained scientist-facing page at `/`.
Ask a target-evidence question, inspect every structured claim, follow its cited
record ids into the pinned snapshot, and see whether the audit considers each
claim supported, misattributed, unsupported, or uncheckable.

![Target Evidence Audit service page with mixed claim audit status](../docs/service-screenshot.png)

![Target Evidence Audit service not-in-snapshot state](../docs/service-screenshot-limits.png)

The screenshots are captured from `/` using `?question=...&autorun=1` (with
optional `?category=...`); the page prefills the question and submits
automatically for reproducible capture. Both use the configured real model,
not the test fake: the first shows an answered CEP68 multi-hop question with
mixed per-claim audit status (3 supported, 1 misattributed); the second shows
a `not_in_snapshot` answer for a CAMK1D RNA-expression-level question where
the snapshot has no such record.

## Run locally

1. Put provider settings in the gitignored `.env` only (copy `.env.example` to
   `.env` if needed): `OPENAI_API_KEY` and, if required by the endpoint,
   `OPENAI_BASE_URL`. The key and base URL are never committed. Startup and
   `/health` do not require a key or `.env`; `/ask` reads provider settings at
   request time and returns HTTP 503 JSON if the LLM configuration is missing
   or invalid.
2. Start the service from the repository root:

   ```bash
   .venv/bin/uvicorn service.app:app --host 127.0.0.1 --port 8000
   ```

3. Open <http://127.0.0.1:8000/>.

Defaults: configuration `configs/default.yaml`, snapshot `data/snapshot`,
service traces `traces/service`, feedback log `results/feedback.jsonl`
(gitignored), and the static page `service/static/index.html`. The page and
responses do not expose secrets.

## Endpoints and curl examples

- `GET /` serves the single self-contained HTML page (inline CSS and JS, no
  external assets).
- `GET /health` returns `{"status": "ok", ...}` and works without `.env`:

  ```bash
  curl -s http://127.0.0.1:8000/health
  ```

- `POST /ask` accepts `{"question": "...", "category": "..."}` (`category` is
  optional). It runs the agent over the MCP snapshot tools, audits the claims
  against that run's trace, and returns the structured answer plus per-claim
  audit status, reasons, and snapshot record links:

  ```bash
  curl -s -X POST http://127.0.0.1:8000/ask \
    -H 'Content-Type: application/json' \
    -d '{"question": "What is the KCNJ11 association score in type 2 diabetes?"}'
  ```

- `GET /records/{record_id:path}` returns the snapshot JSON for a target, field
  definition, drug/clinical row, or passage record, and 404 JSON for an unknown
  id. Record ids in the page link to `/records/<encodeURIComponent(id)>` and
  open in a new tab. For example:

  ```bash
  curl -s http://127.0.0.1:8000/records/ENSG00000187486
  curl -s http://127.0.0.1:8000/records/target_function%3AENSG00000187486%3A0
  ```

- `POST /feedback` appends one local JSONL event for a claim expansion
  (`claim_expanded`) or Useful / Not useful rating (`claim_rating`). Requests
  carry only `run_id`, `question`, `question_category`, `claim_index`,
  `claim_type`, `event`, and `rating`; the feedback log contains no client IP,
  user-agent, or user identity fields.

## How the page displays results

The answer status is shown prominently with distinct colour, label, and
explanation: `answered` (green), `insufficient_evidence` (amber),
`not_in_snapshot` (purple/blue), `error` (red), and `budget_stopped` (red/orange).
Errors and budget stops are shown as such with their error text or stop reason,
never as a blank answer; preserved refusal statuses keep their status and
explanation.

Every claim is its own card with the claim text, type, subject, predicate,
object, evidence record ids linking to the snapshot contents, a visible audit
status badge and reason, and a flagged red treatment for `unsupported` and
`misattributed` claims. Audit status values are `supported`, `misattributed`,
`unsupported`, and `uncheckable`. **Audit status is a record-matching signal
against records actually retrieved in that run, not ground truth.**

## Feedback log and summary

Expanding a claim's details or clicking Useful / Not useful appends to
`results/feedback.jsonl`, which is gitignored. Summarise the log with:

```bash
.venv/bin/python scripts/summarise_feedback.py
```

The command prints JSON counts per claim type and per question category plus
event and rating totals; a missing log yields zeros. The page states the
privacy position plainly: local, no personal identifiers collected. Feedback is
instrumentation with no real users yet. Do not put personal information in
questions.
