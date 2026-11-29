# Architecture

How a ticket moves through the system, what each stage does, and where every decision is recorded.
The reasons behind each choice, with the evidence, are in [`decisions/`](decisions/); the results are
in the gate run [`../evaluation/results/run_20261124T193355-afd2ee/`](../evaluation/results/run_20261124T193355-afd2ee/).

![Triage pipeline](architecture.png)

*Eight stages; four points at which a ticket goes to a person; every decision logged.*

Each stage can only make the outcome more cautious: a ticket that leaves the main line goes to a
person, and nothing routed to a person comes back to the automatic path. The same pipeline runs
unattended over a ticket file (`python -m evaluation.harness`) and behind the API (`uvicorn src.api:app`).

## Stages

| # | Stage | Code | What it does | Can send to a person |
|---|---|---|---|---|
| 1 | Ingest | `src/ingest.py` | Reads email, chat, documentation comments and forum posts into one `Ticket`; malformed records are flagged, never dropped | Later, as "unreadable" |
| 2 | Classify | `src/classify.py` | kNN (10 neighbours, cosine) over MiniLM embeddings of the 500 development tickets; intent, urgency and a temperature-calibrated confidence; below 0.30 the intent is "unclear" | No |
| 3 | Retrieve | `src/retrieve.py` | Searches the 29 help articles, split by section, in a Chroma index; similarity at least 0.35; up to two articles passed on as whole sections | No |
| 4 | Route | `src/route.py` | Fixed rules in order (kill switch, unreadable, unclear, must-escalate intents, billing disputes, no relevant article), then confidence at least 0.80 | Yes: escalate |
| 5 | Input check | `src/guardrails.py` | Blocks tickets that try to override the instructions; keeps them in `storage/review_queue.jsonl` | Yes: block |
| 6 | Draft | `src/generate.py` | Redacts secrets, then `openai/gpt-oss-20b` (Groq) writes a reply from the retrieved passages only (prompt PR-02 v1.1) | Yes: provider down, draft failed or not answerable |
| 7 | Guardrails | `src/guardrails.py` | Six checks, cheapest first: policy, private data, scope and tone, citations, grounding fact-check by `openai/gpt-oss-120b` (PR-04 v1.2), citation coverage; any failure, or a check that cannot run, blocks | Yes: block |
| 8 | Auto-respond | `src/pipeline.py`, `src/generate.py` | Sends the answer with a `[DOC-…]` citation on every sentence and a disclosure footer added by code | — |

A ticket that goes to a person gets an immediate acknowledgement, and tier two gets an escalation
note with a summary, intent, urgency, the retrieved articles, any draft and the reason.

## Where language models are used

Only in stage 6 (drafting) and in the grounding check of stage 7. Classification and retrieval use
a small local embedding model (MiniLM); routing, the input check and the other five guardrails are
code. A ticket escalated by the rules makes no model call. Calls go through `src/llm.py` (cache,
retries with backoff, circuit breaker, token counting); a start-up check stops a run if the key or
model is unusable.

## Decision log

Every decision is written to SQLite (`storage/decisions.db`, schema in
[`decision_log_schema.sql`](decision_log_schema.sql)): classification, routing, the input check when it
fires, generation and validation, each with the model and prompt version, sources, threshold, action and
a plain-English reason. Customer text is not stored, only a fingerprint. The harness reconciles the
log with the tickets processed after every run; `GET /decisions/{ticket_id}` shows one ticket's records
for the running server.

## Kill switch

`AUTO_RESPOND_ENABLED=false` in `.env` escalates every ticket (routing rule 0), and the guardrail
policy check blocks any draft as a second line. No code change or deployment is needed; the API
picks it up on restart.
