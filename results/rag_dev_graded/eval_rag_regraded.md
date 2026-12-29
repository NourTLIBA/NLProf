# Evaluation: rag (dev)

Run at 2026-12-24 17:35 UTC. Questions: 55.

## Accuracy

Accuracy 0.655, mean score 0.659 (0 errors). Judged by: {'exact': 16, 'grader': 38, 'heuristic': 1, 'error': 0}.

Abstained on 17 of 55 requests (rate 0.309). Accuracy when it answers: 0.947. Plain accuracy above counts an abstention as wrong.

| Type | n | Accuracy | Mean score | Abstained |
|---|---|---|---|---|
| code_debug | 5 | 0.800 | 0.800 | 1 |
| code_output | 4 | 1.000 | 0.958 | 0 |
| derivation | 20 | 0.450 | 0.470 | 9 |
| mcq | 16 | 0.562 | 0.562 | 7 |
| theory | 10 | 1.000 | 1.000 | 0 |

| Difficulty | n | Accuracy | Mean score |
|---|---|---|---|
| 1 | 24 | 0.625 | 0.642 |
| 2 | 27 | 0.667 | 0.660 |
| 3 | 4 | 0.750 | 0.750 |

## Citations

Citation rate 0.691, valid citations n/a, faithfulness n/a (n = 0).

**WARNING: 1 answers were scored by the rough heuristic, not the grader.**

## Latency (ms)

| | mean | p50 | p95 |
|---|---|---|---|
| wall_ms | 33875.000 | 27790.700 | 59859.000 |
| server_ms | 33187.300 | 27186.000 | 59126.900 |
