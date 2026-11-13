# Dense player sim: raw vs calibrated, masks, fitted C, and what limits success
**Date:** 2026-11-12 · **Tickets:** E-02, E-04, S-01 · **Data:** theta sha `7a398f25` (raw map, qwen3:8b), player
llama3.1:8b digest `46e0c10c039e` / `98b4245-dirty`

## Question
With every (entity, question) cell answered by the article-reading player, which theta wins at 1000 games, do masks
and a fitted C help, and is the limit the question bank or the labels?

## Setup
- `make player`: 5455 calls (40 questions each, num_ctx 8192), 190440/190440 cells. Answer mix yes 0.182, unknown
  0.035, no 0.783; "probably" / "probably not" are used in under 0.1% of cells. The model was re-pulled onto a fresh
  Ollama install; the digest matches the old one (54658 cached single-question answers from 2026-11-03 were found
  under it).
- `make eval SLUG=player-dense` -> `train/runs/2026-11-12-eval-full-player-dense/`, `sim: player`, 1000 paired games
  per condition, tuned gamma 0.7, tau 0.8.
- Ad hoc scripts (not in the repo): batched vs single-question answers, labels vs Wikidata claims, an oracle theta
  (raw map of the player's own answers on the test entities, so leaky by design), and the oracle with random
  yes/no flips.

## Result
- **Batched is not the single-question player.** On the 54658 cells both have, firm answers agree 0.837. Single says
  yes on 0.41 of them, batched 0.31. Against Wikidata claims both agree 0.725, with opposite errors: yes given
  Wikidata no is 0.60 single and 0.26 batched; yes given Wikidata yes is 0.88 and 0.72. The 2026-11-03 player numbers
  are therefore a different simulator.
- **Agreement with Wikidata claims (firm answers):** qwen3 labels 0.759, llama3.1 with article (batched) 0.725,
  llama3.1 from memory 0.682.
- **Test split success** (pop = popularity targets, uni = uniform; rho = slip):

  | system | pop 0 | pop 0.1 | pop 0.2 | uni 0 | uni 0.1 | uni 0.2 |
  |---|---|---|---|---|---|---|
  | Full (raw map, masks on) | 0.394 | 0.330 | 0.238 | 0.385 | 0.301 | 0.233 |
  | Calibrated c | 0.348 | 0.285 | 0.225 | 0.325 | 0.270 | 0.224 |
  | v1 bundle | 0.363 | 0.307 | 0.250 | 0.355 | 0.305 | 0.244 |
  | Full, masks off | 0.400 | 0.369 | 0.283 | 0.407 | 0.349 | 0.272 |
  | Full, fitted C | 0.394 | 0.340 | 0.258 | 0.409 | 0.318 | 0.241 |
  | Full, t_max 25 | 0.418 | 0.355 | 0.283 | 0.409 | 0.337 | 0.270 |
  | Full, t_max 30 | 0.453 | 0.378 | 0.295 | 0.451 | 0.364 | 0.287 |
  | B4 half-split | 0.391 | 0.330 | 0.251 | 0.376 | 0.320 | 0.263 |
  | B3 hard elimination | 0.228 | 0.166 | 0.133 | 0.239 | 0.182 | 0.135 |
  | Ensemble llm+llm_b (leaky) | 0.490 | 0.418 | 0.326 | 0.495 | 0.405 | 0.349 |

  Raw beats calibrated with McNemar p < 0.001 at rho 0 and p < 0.03 at rho 0.1. Masks off beats masks on with
  p < 0.001 in 4 of 6 conditions. Half-split ties EIG everywhere. Fitted C is within noise of the config C.
- **Fitted C** (tuning entities): truth yes -> yes 0.714, unknown 0.052, no 0.233; truth no -> yes 0.010, no 0.958.
  A player "yes" is worth about 70 to 1, a "no" about 4 to 1; the config C assumes 23 to 1 both ways.
- **Oracle theta** (pop, rho 0): masks on 0.900, masks off 1.000; at rho 0.1, 0.846 and 0.998. By category the oracle
  is flat. So 335 questions separate every test entity inside 20 questions when the labels match the player.
- **Masks cost 10 points on the oracle.** The simulated category answer is wrong 10% of the time (`p_cat_sim` 0.9) and
  the category mask then hard-blocks the questions that would recover. Confirmed by splitting the masks (Full, pop,
  rho 0): in the 105 wrong-category games success is 0.38 with masks off and 0.02 with the category mask; in the 895
  right-category games it is 0.402 off and 0.434 on. The sibling mask alone is neutral (0.403 vs 0.400 off).
- **Success vs label error** (oracle with random yes/no flips, masks off, pop, rho 0): 2% flips 0.853, 5% 0.684,
  10% 0.439, 15% 0.246, 20% 0.145. Real theta disagrees with the player on 10.2% of firm applicable test cells
  (about 12 cells per entity) and scores 0.400. With flips, t_max 30 is no better than 20 (0.357 at 10%).
- **By category** (Full, pop, rho 0): person 0.33, place 0.35, thing 0.61. Masks off: 0.27, 0.37, 0.71.
- Best non-leaky stack tried: masks off + fitted C + t_max 30 = 0.501 (pop, rho 0), 0.430 at rho 0.1.

## Decision
- Keep the raw map; the 1000-game run confirms the 200-game result. v1 (calibrated) is behind it on this simulator.
- The limit is label agreement, not the bank. This reverses the reading of 2026-11-11: mining is not where the gain
  is on this simulator, and things are the best category here, not the worst.
- Turn the category mask off or make it soft; it is the one change that is a clear loss.
- The engine is brittle to label error: 2% random flips already cost 15 points. Next lever is either fewer errors
  (better labeler, ensemble with an independent player to judge it) or an update that tolerates them (per-question
  reliability, an asymmetric C that is actually used by the guess policy).
- **Caveats:** both sides are 8B LLMs and the player is itself only 0.725 against Wikidata, so part of the
  disagreement is the player being wrong. Human games are still the missing check.
- **Infra:** matt-pc now runs WSL with mirrored networking (Ollama reachable at `localhost:11434` from WSL) and has a
  copy of the tree at `~/akinate`. A detached `tmux` job did not survive the SSH session closing, so PC-side jobs
  still need a keep-alive.
