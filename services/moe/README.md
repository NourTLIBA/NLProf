# services/moe

Approach B: task router + LoRA experts on a shared base. Implements `/v1/chat` and `/v1/exercises` (see `contracts/openapi.yaml`). Owner: Nour (WBS 2).

| Piece | File | Status |
|---|---|---|
| Base model choice (2.1) | [`MODEL_CHOICE.md`](MODEL_CHOICE.md), [`bench/bench_model.py`](bench/bench_model.py) | Qwen3-4B-Instruct-2507 in 4-bit chosen; measured on a T4: 6.17 GiB peak for training, 9.4 tokens/s |
| Expert + router training sets (2.2) | [`data_prep/build_expert_sets.py`](data_prep/build_expert_sets.py), [`DATASET_CARD.md`](DATASET_CARD.md) | All four sets have at least 200 training rows |
| Router (2.3) | [`router/`](router/) | v4: 90% on development requests that guided it; new test requests needed ([`results/router.md`](../../results/router.md)) |
| Experts (2.4, 2.5) | [`train/`](train/) | One script for the four experts; results in [`results/`](../../results/) |
| Service (2.6) | [`app.py`](app.py), [`service.py`](service.py), [`model.py`](model.py) | Loads a base model and one adapter per expert from the environment. `docker-compose.yml` runs the mock, `docker-compose.real.yml` the real service |

**Trained 4B experts.** The adapters are in the school Drive, `NLProf/moe_training/adapters/`. The service uses only the trained `summariser` and `exercise`. The untrained base model answers for the explainer and feedback, whose adapters gave wrong results. `NLPROF_MOE_EXPERTS` changes this choice ([`samples_review.md`](../../results/moe_4b/samples_review.md)).

```bash
python services/moe/data_prep/build_expert_sets.py     # writes services/moe/data/experts/
python -m services.moe.router.train_router             # trains and evaluates the router
NLPROF_MOE_MODEL=Qwen/Qwen3-0.6B uvicorn services.moe.app:app --port 8002
pytest services/moe
```

A chat answer may have up to 2048 tokens, the same limit as the RAG. `NLPROF_MOE_MAX_NEW_TOKENS` lowers it on a slow machine. Leave it unset for an evaluation: `docker-compose.real.yml` sets 400 by default, for CPU demos only.

Before the router, `services/request_check.py` refuses requests for exam, quiz or homework answers and for harmful code. The RAG uses the same check. `/v1/exercises` applies it to the topic and answers with status 422.
