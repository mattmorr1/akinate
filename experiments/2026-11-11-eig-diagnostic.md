# Is the question bank broad enough? EIG per question, by turn
**Date:** 2026-11-11 · **Tickets:** S-01, D-06, E-04 · **Data:** theta sha `7a398f25` (raw map, qwen3:8b) / `98b4245-dirty`

## Question
Games feel like the questions are not broad enough and do not gain enough information. Is the limit the bank or the
answer channel, and where in a game does it bite?

## Setup
Ad hoc script (not in the repo): per category, uniform belief over that category's entities and its applicable
questions; 300 self-oracle games per category where the answer is drawn from theta through the model's own C
(`configs/model.yaml`), greedy EIG, 30 turns, no guessing. This is the best case for the bank: no labeler/player
disagreement. EIG in bits.

## Result
- **Ceiling per question:** with C (0.70 on a firm yes) and raw theta in {0.95, 0.05}, a perfect 50/50 question is
  worth 0.46 bits (0.60 with theta in {1, 0}). 20 questions x 0.46 = 9.2 bits; 700 people need 9.5.

| category | entities (bits) | questions | yes-rate 25-75% | chosen EIG turn 1 / 10 / 20 / 30 | target top-1 at 20 / 30 |
|---|---|---|---|---|---|
| person | 700 (9.5) | 158 | 41 | 0.51 / 0.45 / 0.19 / 0.05 | 0.71 / 0.87 |
| place | 500 (9.0) | 95 | 53 | 0.48 / 0.44 / 0.17 / 0.04 | 0.71 / 0.87 |
| thing | 385 (8.6) | 84 | 25 | 0.43 / 0.34 / 0.14 / 0.05 | 0.51 / 0.64 |

- People and places open at the ceiling for about 10 turns, then the bank runs dry: chosen EIG halves by turn 20 while
  1.6 bits of posterior entropy remain. 115 of 158 person questions have a yes-rate under 25% (60 occupation, 20
  award): one-vs-rest questions that do not split the last few look-alikes.
- Things are short at every stage: 84 questions, all manual, and 2.5 bits of entropy left at turn 20.
- **Fitted C, proxy only:** `engine.fit_emission` (EM) on tuning entities with labels_llm_b (llama3.1 without the
  article) standing in for the player gives C[yes-truth] = (0.70, 0.01, 0.04, 0.00, 0.25) and C[no-truth] =
  (0.01, 0.00, 0.06, 0.00, 0.93). The channel is asymmetric: a "yes" is worth more than the config assumes, a "no"
  much less (likelihood ratio 3.7, not 23), and the ceiling per question drops to 0.35 bits. So the config C
  over-trusts "no" answers; it does not under-trust the player. To be redone on the real player matrix.
- **Refactor check** (`train/runs/2026-11-11-eval-full-llm_b-refactor/`, llm_b simulator, 1000 games, tuned gamma 0.7,
  tau 0.9). The v1 bundle reproduces its 2026-11-02 numbers exactly (0.397 / 0.301 / 0.369 / 0.291), so pairing and
  the engine are unchanged.

  | system | pop 0 | pop 0.1 | uni 0 | uni 0.1 |
  |---|---|---|---|---|
  | Full (raw map) | 0.331 | 0.254 | 0.311 | 0.225 |
  | Calibrated c | 0.370 | 0.291 | 0.348 | 0.286 |
  | Full, t_max 25 | 0.371 | 0.279 | 0.351 | 0.259 |
  | Full, t_max 30 | 0.393 | 0.300 | 0.379 | 0.273 |

  Calibrated beats raw here as it always did under llm_b (that simulator is built from the sources the calibration
  fits); the player sim is the one that decides. t_max 30 is +5 to +7 points (McNemar p < 0.001). The ensemble
  scored 0.43-0.56 but llm_b is the simulator itself, so that number means nothing.

## Decision
- The opening is limited by the answer channel, not breadth. Fit C from the dense player answers
  (`engine.fit_emission`, eval system "Full, fitted C"); the proxy fit says the gain would come from not punishing the
  target for a wrong "no", not from a higher ceiling.
- The late game is limited by the bank: `make mine` proposes questions for clusters of look-alike tuning entities and
  ranks them by EIG inside the cluster; things also get one broad-question prompt.
- Simplification done on the way: the `pooled | per_source | per_kind` theta rules and the blend are deleted (raw map
  only; the pooled c stays as a report and the "Calibrated c" ablation); `theta.sources` averages label profiles;
  `sim: player` now reads a dense `labels_player.parquet` (`make player`) so evals need no LLM; tuning grid cut to 2 x 2;
  t_max 25 / 30 reported as systems. theta.npy is byte-identical before and after the refactor.
- **Open:** `make player` and `make mine` have not run (matt-pc was unreachable on 2026-11-11). The ensemble
  [llm, llm_b] cannot be judged by a llama3.1 player or the llm_b simulator; it needs a third-family player.
