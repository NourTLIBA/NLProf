# services/moe

Approach B: task router + LoRA experts on a shared base. Implements `/v1/chat` and `/v1/exercises` (see `contracts/openapi.yaml`). Owner: Nour (WBS 2).

| Piece | File | Status |
|---|---|---|
| Base model choice (2.1) | [`MODEL_CHOICE.md`](MODEL_CHOICE.md), [`bench/bench_model.py`](bench/bench_model.py) | Qwen3-4B-Instruct-2507 in 4-bit chosen; T4 numbers pending |
| Expert + router training sets (2.2) | [`data_prep/build_expert_sets.py`](data_prep/build_expert_sets.py), [`DATASET_CARD.md`](DATASET_CARD.md) | Builder ready and tested; waiting for data |
| Router (2.3) | – | Next |
| Experts (2.4, 2.5) | – | – |
| Service (2.6) | – | Until then `docker-compose.yml` runs the mock with `SERVICE=moe` |

```bash
python services/moe/data_prep/build_expert_sets.py     # writes services/moe/data/experts/
pytest services/moe
```
