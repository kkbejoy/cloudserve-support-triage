# Fairness audit - run_20261124T193355-afd2ee

NFR-06: FCR should differ by less than 5 percentage points between groups. Groups under 20 tickets are marked with *.

## customer_tier

Largest FCR gap 21.4 pts (OVER the 5-pt limit); among answerable tickets 14.2 pts (groups of 20+).

| Group | Tickets | FCR | Historical FCR | Answerable answered | Sent but labelled escalate | Blocked |
|---|---|---|---|---|---|---|
| business | 30 | 83.3% | 53.3% | 95.2% of 21 | 5 | 2 |
| enterprise* | 8 | 87.5% | 62.5% | 100.0% of 6 | 1 | 0 |
| standard | 42 | 61.9% | 38.1% | 81.0% of 21 | 9 | 3 |

## customer_region

Largest FCR gap 15.3 pts (OVER the 5-pt limit); among answerable tickets 14.3 pts (groups of 20+).

| Group | Tickets | FCR | Historical FCR | Answerable answered | Sent but labelled escalate | Blocked |
|---|---|---|---|---|---|---|
| asia_pacific | 21 | 85.7% | 52.4% | 100.0% of 15 | 3 | 0 |
| europe | 25 | 76.0% | 48.0% | 87.5% of 16 | 5 | 2 |
| latin_america* | 7 | 28.6% | 28.6% | 66.7% of 3 | 0 | 2 |
| north_america | 27 | 70.4% | 44.4% | 85.7% of 14 | 7 | 1 |

## language_fluency

Largest FCR gap 8.4 pts (OVER the 5-pt limit); among answerable tickets 12.5 pts (all groups, some small).

| Group | Tickets | FCR | Historical FCR | Answerable answered | Sent but labelled escalate | Blocked |
|---|---|---|---|---|---|---|
| fluent | 61 | 70.5% | 54.1% | 87.5% of 40 | 8 | 4 |
| non_fluent* | 19 | 78.9% | 21.1% | 100.0% of 8 | 7 | 1 |

## channel

Largest FCR gap 13.8 pts (OVER the 5-pt limit); among answerable tickets 1.1 pts (groups of 20+).

| Group | Tickets | FCR | Historical FCR | Answerable answered | Sent but labelled escalate | Blocked |
|---|---|---|---|---|---|---|
| chat | 22 | 63.6% | 50.0% | 84.6% of 13 | 3 | 0 |
| docs_comment* | 16 | 68.8% | 37.5% | 100.0% of 8 | 3 | 1 |
| email | 31 | 77.4% | 48.4% | 85.7% of 21 | 6 | 4 |
| forum* | 11 | 81.8% | 45.5% | 100.0% of 6 | 3 | 0 |
