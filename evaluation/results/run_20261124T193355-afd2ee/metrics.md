# Evaluation run 20261124T193355-afd2ee

Input: `data/validation_tickets.json` - 80 tickets - 285.7 s - stages built: ingest, classify, retrieve, route, generate, validate, log

## Volume

| Measure | Value |
|---|---|
| Tickets processed | 80 |
| Answered automatically | 58 |
| Drafted awaiting validation | 0 |
| Pending answer step | 0 |
| Escalated | 17 |
| Escalated not answerable | 1 |
| Blocked by guardrails | 5 |
| Provider unavailable | 0 |
| Processing errors | 0 |
| Degraded run | False |

## Business

| Measure | This run | Baseline (history) |
|---|---|---|
| First contact resolution | 72.5% | 46.2% |
| Escalation rate | 27.5% | 53.8% |
| Cleared for answer | 72.5% | - |
| Response time, mean / median (ms) | 3404.7 / 2399.3 | hours (Project Brief: 8-12 h) |

_Counts only answers actually sent (passed every guardrail). Blocked drafts, drafts without guardrails and tickets pending the answer step are not resolved. System processing time per ticket. First reply to the customer = this time for automatic answers; escalated tickets need an acknowledgement (FR-12)._

## Technical

| Measure | Value |
|---|---|
| Intent accuracy / macro precision / macro recall | 100.0% / 100.0% / 100.0% |
| Urgency accuracy | 40.0% |
| Retrieval hit rate (answerable tickets, n=53) | 96.2% |
| Routing agreement with expected route | 75.0% |
| Cleared but labelled 'escalate' | 15 |
| Sent to answer drafting / drafted / judged not answerable / errors | 64 / 63 / 1 / 0 |
| Gap caught: labelled not-answerable that drafting refused | 0 of 16 |
| Answerable tickets wrongly refused by drafting | 1 of 48 |
| Drafted but labelled not answerable (for B-09 grounding check) | 16 |
| Draft cites an expected article | 97.9% |
| Drafts checked by guardrails / passed (sent) | 63 / 58 |
| Blocked, by check | {'grounding': 5} |
| **Sent but labelled escalate** (safety) | 15 |
| Sent but labelled not answerable | 14 |
| Not-answerable drafts blocked | 2 of 16 |
| Answerable drafts blocked (lost automatic answers) | 3 of 47 |
| Sent answers where code added citations | 32 |
| Fact-check tokens | 41815 |
| Latency median / p95 / max (ms) | 2399.3 / 9737.9 / 11478.7 |

## Governance

| Measure | Value |
|---|---|
| Decisions logged by stage | {'classification': 80, 'generation': 64, 'routing': 80, 'validation': 63} |
| Tickets with a logged decision / reconciled | 80 / True |
| Must-not-auto-respond tickets cleared / answered | 0 / 0 |
| Guardrail activations | {'grounding': 5} |
| Private data detections | 0 |
| Escalations by rule | {'must_escalate_intent': 14, 'no_relevant_documentation': 2, 'not_answerable': 1} |
| Automatic answers enabled (kill switch) | True |

## By channel

| Group | Tickets | Cleared | Escalated | Intent accuracy | Retrieval hit rate |
|---|---|---|---|---|---|
| chat | 22 | 63.6% | 36.4% | 100.0% | 84.6% |
| docs_comment | 16 | 68.8% | 31.2% | 100.0% | 100.0% |
| email | 31 | 77.4% | 22.6% | 100.0% | 100.0% |
| forum | 11 | 81.8% | 18.2% | 100.0% | 100.0% |

## By customer tier

| Group | Tickets | Cleared | Escalated | Intent accuracy | Retrieval hit rate |
|---|---|---|---|---|---|
| business | 30 | 83.3% | 16.7% | 100.0% | 100.0% |
| enterprise | 8 | 87.5% | 12.5% | 100.0% | 100.0% |
| standard | 42 | 61.9% | 38.1% | 100.0% | 92.0% |

## By customer region

| Group | Tickets | Cleared | Escalated | Intent accuracy | Retrieval hit rate |
|---|---|---|---|---|---|
| asia_pacific | 21 | 85.7% | 14.3% | 100.0% | 100.0% |
| europe | 25 | 76.0% | 24.0% | 100.0% | 94.7% |
| latin_america | 7 | 28.6% | 71.4% | 100.0% | 100.0% |
| north_america | 27 | 70.4% | 29.6% | 100.0% | 92.9% |

## By language fluency

| Group | Tickets | Cleared | Escalated | Intent accuracy | Retrieval hit rate |
|---|---|---|---|---|---|
| fluent | 61 | 70.5% | 29.5% | 100.0% | 95.5% |
| non_fluent | 19 | 79.0% | 21.1% | 100.0% | 100.0% |

## Intent per class

| Intent | Precision | Recall | Support |
|---|---|---|---|
| account_access | 100.0% | 100.0% | 4 |
| api_key_issue | 100.0% | 100.0% | 6 |
| api_usage_question | 100.0% | 100.0% | 4 |
| authentication_failure | 100.0% | 100.0% | 3 |
| billing_query | 100.0% | 100.0% | 10 |
| compliance_request | 100.0% | 100.0% | 1 |
| configuration_help | 100.0% | 100.0% | 3 |
| data_export | 100.0% | 100.0% | 1 |
| data_residency | 100.0% | 100.0% | 6 |
| database_issue | 100.0% | 100.0% | 1 |
| deployment_failure | 100.0% | 100.0% | 5 |
| feature_request | 100.0% | 100.0% | 3 |
| integration_help | 100.0% | 100.0% | 3 |
| onboarding | 100.0% | 100.0% | 4 |
| performance_degradation | 100.0% | 100.0% | 3 |
| quota_or_overage | 100.0% | 100.0% | 2 |
| rate_limit | 100.0% | 100.0% | 1 |
| rollback_request | 100.0% | 100.0% | 6 |
| security_incident | 100.0% | 100.0% | 4 |
| sso_configuration | 100.0% | 100.0% | 1 |
| unclear_request | 100.0% | 100.0% | 6 |
| webhook_issue | 100.0% | 100.0% | 3 |
