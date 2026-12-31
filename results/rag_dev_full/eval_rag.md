# Evaluation: rag (dev)

Run at 2026-12-24 16:38 UTC. Questions: 55.

## Accuracy

Accuracy 0.436, mean score 0.475 (0 errors). Judged by: {'exact': 16, 'grader': 0, 'heuristic': 39, 'error': 0}.

Abstained on 17 of 55 requests (rate 0.309). Accuracy when it answers: 0.632. Plain accuracy above counts an abstention as wrong.

| Type | n | Accuracy | Mean score | Abstained |
|---|---|---|---|---|
| code_debug | 5 | 0.600 | 0.606 | 1 |
| code_output | 4 | 0.500 | 0.664 | 0 |
| derivation | 20 | 0.300 | 0.326 | 9 |
| mcq | 16 | 0.562 | 0.562 | 7 |
| theory | 10 | 0.400 | 0.492 | 0 |

| Difficulty | n | Accuracy | Mean score |
|---|---|---|---|
| 1 | 24 | 0.417 | 0.479 |
| 2 | 27 | 0.407 | 0.443 |
| 3 | 4 | 0.750 | 0.667 |

## Citations

Citation rate 0.691, valid citations 1.000, faithfulness 0.435 (n = 38).

**WARNING: 39 answers were scored by the rough heuristic, not the grader.**

## Latency (ms)

| | mean | p50 | p95 |
|---|---|---|---|
| wall_ms | 33875.000 | 27790.700 | 59859.000 |
| server_ms | 33187.300 | 27186.000 | 59126.900 |

## Grading agreement

Graded 0 of 30 simulated submissions.
