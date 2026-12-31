# Choosing the expert: router, oracle or a single adapter (task 2.7)

Model: `Qwen/Qwen3-0.6B`. Development rows for each task: {'explainer': 12, 'exercise': 12, 'feedback': 12, 'summariser': 12}.
Values are the average loss per answer token; lower is better. Each task has the same weight.

| How the expert is chosen | Loss |
|---|---|
| Always the right expert (oracle) | 1.367 |
| Expert chosen by the router (79% right on these rows) | 1.570 |
| One expert for everything (the best one: explainer) | 1.954 |
| No training: base model with the right prompt | 2.541 |

Loss of each expert (columns) on each task (rows):

| | explainer | exercise | feedback | summariser | base model, general prompt |
|---|---|---|---|---|---|
| **explainer** | 1.272 | 1.910 | 2.071 | 2.115 | 2.532 |
| **exercise** | 1.857 | 1.124 | 1.864 | 2.072 | 2.179 |
| **feedback** | 2.948 | 2.995 | 1.858 | 3.307 | 3.657 |
| **summariser** | 1.740 | 1.927 | 2.168 | 1.216 | 2.287 |

**Limits.** A loss is not a mark: it says how likely the reference answer is for the model, not whether the answers it writes are right. The single expert was trained on one task; an adapter trained on all tasks together was not tried. The rows are few, and their requests come from templates.
