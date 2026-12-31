# Evaluation: rag (test)

Run at 2026-12-26 15:16 UTC. Questions: 68.

## Accuracy

Accuracy 0.265, mean score 0.324 (2 errors). Judged by: {'exact': 4, 'grader': 0, 'heuristic': 34, 'abstained': 28, 'error': 2}.

Abstained on 28 of 66 requests (rate 0.424). Accuracy when it answers: 0.474. Plain accuracy above counts an abstention as wrong.

| Type | n | Accuracy | Mean score | Abstained |
|---|---|---|---|---|
| code_debug | 4 | 0.250 | 0.375 | 2 |
| code_output | 4 | 0.250 | 0.375 | 2 |
| derivation | 38 | 0.211 | 0.268 | 18 |
| mcq | 12 | 0.333 | 0.333 | 6 |
| theory | 10 | 0.400 | 0.486 | 0 |

| Difficulty | n | Accuracy | Mean score |
|---|---|---|---|
| 1 | 35 | 0.429 | 0.486 |
| 2 | 29 | 0.069 | 0.139 |
| 3 | 4 | 0.250 | 0.250 |

## Citations

Citation rate 0.576, valid citations 1.000, faithfulness 0.401 (n = 38).

**WARNING: 34 answers were scored by the rough heuristic, not the grader.**

## Latency (ms)

| | mean | p50 | p95 |
|---|---|---|---|
| wall_ms | 39602.800 | 34032.600 | 65614.200 |
| server_ms | 38709.200 | 33343.500 | 64380.800 |

## Grading agreement

Graded 0 of 30 simulated submissions.
