# Evaluation: rag (test)

Run at 2026-12-26 15:00 UTC. Questions: 68.

## Accuracy

Accuracy 0.279, mean score 0.339 (0 errors). Judged by: {'exact': 5, 'grader': 0, 'heuristic': 34, 'abstained': 29, 'error': 0}.

Abstained on 29 of 68 requests (rate 0.426). Accuracy when it answers: 0.487. Plain accuracy above counts an abstention as wrong.

| Type | n | Accuracy | Mean score | Abstained |
|---|---|---|---|---|
| code_debug | 4 | 0.250 | 0.375 | 2 |
| code_output | 4 | 0.250 | 0.375 | 2 |
| derivation | 38 | 0.211 | 0.268 | 18 |
| mcq | 12 | 0.417 | 0.417 | 7 |
| theory | 10 | 0.400 | 0.486 | 0 |

| Difficulty | n | Accuracy | Mean score |
|---|---|---|---|
| 1 | 35 | 0.457 | 0.515 |
| 2 | 29 | 0.069 | 0.139 |
| 3 | 4 | 0.250 | 0.250 |

| Source | n | Accuracy | Mean score | Abstained |
|---|---|---|---|---|
| E01 | 1 | 0.000 | 0.333 | 0 |
| E06 | 5 | 0.600 | 0.533 | 1 |
| None | 62 | 0.258 | 0.323 | 28 |

## Citations

Citation rate 0.574, valid citations 1.000, faithfulness 0.409 (n = 39).

**WARNING: 34 answers were scored by the rough heuristic, not the grader.**

## Latency (ms)

| | mean | p50 | p95 |
|---|---|---|---|
| wall_ms | 36695.900 | 32549.300 | 60189.300 |
| server_ms | 35420.300 | 30544.000 | 59364.000 |
