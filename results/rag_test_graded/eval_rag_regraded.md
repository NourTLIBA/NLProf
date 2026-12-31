# Evaluation: rag (test)

Run at 2026-12-26 20:16 UTC. Questions: 68.

## Accuracy

Accuracy 0.515, mean score 0.527 (0 errors). Judged by: {'exact': 5, 'grader': 32, 'heuristic': 2, 'abstained': 29, 'error': 0}.

Abstained on 29 of 68 requests (rate 0.426). Accuracy when it answers: 0.897. Plain accuracy above counts an abstention as wrong.

| Type | n | Accuracy | Mean score | Abstained |
|---|---|---|---|---|
| code_debug | 4 | 0.250 | 0.333 | 2 |
| code_output | 4 | 0.500 | 0.500 | 2 |
| derivation | 38 | 0.474 | 0.487 | 18 |
| mcq | 12 | 0.417 | 0.417 | 7 |
| theory | 10 | 0.900 | 0.900 | 0 |

| Difficulty | n | Accuracy | Mean score |
|---|---|---|---|
| 1 | 35 | 0.771 | 0.786 |
| 2 | 29 | 0.241 | 0.253 |
| 3 | 4 | 0.250 | 0.250 |

| Source | n | Accuracy | Mean score | Abstained |
|---|---|---|---|---|
| B06 | 8 | 0.375 | 0.417 | 4 |
| E01 | 24 | 0.542 | 0.542 | 10 |
| E06 | 36 | 0.528 | 0.542 | 15 |

## Citations

Citation rate 0.574, valid citations 1.000, faithfulness 0.409 (n = 39).

**WARNING: 2 answers were scored by the rough heuristic, not the grader.**

## Latency (ms)

| | mean | p50 | p95 |
|---|---|---|---|
| wall_ms | 36695.900 | 32549.300 | 60189.300 |
| server_ms | 35420.300 | 30544.000 | 59364.000 |
