# services/moe

Approach B: task router + LoRA experts on a shared base. Implements `/v1/chat` and `/v1/exercises` (see `contracts/openapi.yaml`). Owner: Nour (WBS 2).

| Piece | File | Status |
|---|---|---|
| Base model choice (2.1) | [`MODEL_CHOICE.md`](MODEL_CHOICE.md), [`bench/bench_model.py`](bench/bench_model.py) | Qwen3-4B-Instruct-2507 in 4-bit chosen; T4 numbers pending |
| Expert + router training sets (2.2) | [`data_prep/build_expert_sets.py`](data_prep/build_expert_sets.py), [`DATASET_CARD.md`](DATASET_CARD.md) | Explainer and exercise sets above 200 rows; feedback and summariser still short |
| Router (2.3) | [`router/`](router/) | v1 trained: 85% on held-out requests, target 90% ([`results/router.md`](../../results/router.md)) |
| Experts (2.4, 2.5) | [`train/`](train/) | Training script tested on a tiny model; no expert trained yet, needs a T4 |
| Service (2.6) | [`app.py`](app.py), [`service.py`](service.py) | Both endpoints pass the contract tests with a stand-in model. No language model is connected yet, so real requests get a 503 and `docker-compose.yml` still runs the mock |

```bash
python services/moe/data_prep/build_expert_sets.py     # writes services/moe/data/experts/
python -m services.moe.router.train_router             # trains and evaluates the router
uvicorn services.moe.app:app --port 8002
pytest services/moe
```
