# 04. Final report (draft)

akinate is an Akinator-style guesser over 1,585 Wikidata entities. It keeps a Bayesian belief over entities, asks the
question with the highest expected information gain (EIG), and builds its answer model from noisy LLM labels reconciled
with Wikidata. Notation and contracts follow 00. Every number below comes from a run directory under `train/runs/`, an
`experiments/` entry, or `reports/`. Headline and ensemble numbers are in `reports/eval.md`.

## 1. Problem

The player thinks of a famous person, place or thing. The system asks yes/no questions; the player answers from five
options. The system wins if it names the entity within 30 questions, with 3 guesses and 5 extra questions after each
rejected guess. Two things make this hard:
- No table of P(yes | entity, question) exists. For most cells it has to be estimated from LLMs.
- Players are noisy, and an answer often reflects what a person believes rather than what is true.

## 2. Data

- **Entities**: 700 people, 500 places, 385 things, ranked by Wikipedia sitelinks (01). The split is stratified by
  category: 476 tuning and 1,109 test entities.
- **Questions**: 335. 212 are rendered from Wikidata templates (occupation, citizenship, awards, numeric thresholds such
  as "born before 1900"), and 123 are hand-written features. 43 are excluded at serving time after an audit (Wikidata
  jargon, duplicates, facts players cannot know).
- **Open world**: a missing Wikidata claim means unknown, never no. Sensitive properties are rejected when templates
  load.
- **Labels**: per (entity, question), from qwen3:8b (`llm`), llama3.1:8b (`llm_b`), an article-reading llama3.1:8b player,
  and blind Claude judge labels on a subset. Wikidata decides about 5% of cells outright (18,176 test cells).

## 3. Model

- **theta** = P(yes | entity, question). Where Wikidata decides, theta is 0.97 or 0.03. Elsewhere it is the posterior
  of a two-coin Dawid-Skene model per question: 4 annotators fit on tuning entities only, with per-question rates shrunk
  toward each source's pooled rate (strength 20) and clipped so no source is worse than a coin flip. theta reads only
  the `llm` and `claude` sources; the other annotators help identify the latent truth.
- **Emission** C[z, a]: the probability of each of the five answers given the truth. It is fixed by config, because a
  fitted C learned the simulator's vocabulary (`experiments/2026-11-15-entity-meanings.md`). C caps a single question
  at 0.51 bits with theta in {0.03, 0.97} (0.60 with theta in {0, 1}).
- **Prior**: popularity^gamma mixed with epsilon uniform. Tuning chose gamma 0, a flat prior.
- **Engine**: a category turn (soft evidence, p_cat 0.95), then per turn one Bayes update and one EIG argmax over theta,
  O(N·M), about 1 ms. It guesses when max posterior >= tau_guess (0.8) or the budget runs out.
- **Serving**: a frozen bundle on Cloud Run. The server is stateless: every request replays the client's transcript and
  must match the engine move for move, so a logged game is one the model really played.

## 4. Evaluation protocol (03)

- **Simulated player**: precomputed dense answers from an LLM that reads the entity's English Wikipedia article. Numeric
  cells Wikidata decides are answered from the fact, because 8B readers misread years. Answer noise rho replaces an
  answer with a uniform random one.
- **Independence**: the headline simulator is granite3.3:8b, a model family outside every labeler (qwen3, llama,
  claude). Results against the llama player are reported as same-family.
- **Pairing**: arms share targets and keyed noise (common random numbers). Noise is keyed by (seed, attempt, target,
  question), so two systems that ask the same question get the same answer.
- **Statistics**: paired success differences with a target-clustered bootstrap CI and a sign-flip p. Holm correction
  applies within each study's predeclared primary family; everything else is exploratory.
- **Knobs**: gamma and tau_guess are tuned on tuning entities only. Ablation studies freeze them, so there is no
  per-arm retuning.

## 5. Results

### 5.1 Headline (granite player, `2026-11-27-eval-full-granite`, 1,000 paired test games per row)

| Targets | rho | Full | Random question | Hard elimination | Half-split question |
|---|---|---|---|---|---|
| popularity | 0.0 | 0.724 [0.695, 0.751] | 0.125 | 0.565 | 0.711 |
| popularity | 0.1 | 0.644 [0.614, 0.673] | 0.088 | 0.437 | 0.634 |
| uniform | 0.0 | 0.712 [0.683, 0.739] | 0.103 | - | - |
| uniform | 0.1 | 0.638 [0.608, 0.667] | 0.079 | - | - |

Soft Bayesian updating beats hard elimination by 16-21 points, because noisy answers eliminate the target. EIG beats
the half-split heuristic only under a tight budget: -8.4 points for half-split at a 20-question cap, a tie at 30
(`experiments/2026-11-25-ablation-screen.md`).

### 5.2 Ablations (llama player unless noted; `experiments/2026-11-25-ablation-screen.md`)

| Arm | Contrast | Diff vs Full [95% CI] |
|---|---|---|
| A1 | Drop llm_b and player annotators (llama sim) | -0.084 [-0.113, -0.058] |
| A1 | Same, granite sim | -0.042 [-0.065, -0.018] |
| A1 | Raw LLM map, no reliability (granite sim) | -0.004 [-0.029, 0.022] |
| A2 | Article-only player instead of the Wikidata-numeric hybrid (sim change) | -0.23 to -0.28 |
| A3 | Drop Claude judge labels | -0.007 [-0.020, 0.005] |
| A5 | Half-split question at a 20-question cap | -0.084 [-0.115, -0.051] |
| A7 | No category evidence, sim misnames category 2/3 of the time | +0.021 [0.008, 0.035] |

### 5.3 Simulator leakage (A1, `experiments/2026-11-25-overcount-anchor-corpus-size.md`)

The llm_b and player annotators are llama3.1:8b, the same model as the original simulator. Against llama, dropping
them costs 8.4 points; against the independent granite player, 4.2. About half of their apparent value was agreement
with the simulator; the other half is real. Two more signs of leakage:
- Reliability weighting beats the raw LLM map by 2.8 points against llama but ties it against granite.
- Full scores 8 points lower against granite than against llama. Part of this gap is granite answering "don't know"
  more often, so it bounds the leak rather than measuring it.

Pinning the Dawid-Skene latent truth to Wikidata (instead of annotator consensus) cuts label log-loss on Wikidata-decided
test cells from 0.911 to 0.569 (AUC 0.714 to 0.836) and ties Full in games under both simulators. Label quality on
Wikidata cells does not predict game value, though. The best-labelled variant (anchored, without llama annotators)
still loses 3.9 points, because games are decided on the cells Wikidata cannot decide.

### 5.4 Correlated numeric evidence (V2)

Sibling numeric questions share one fact but update as independent evidence. Under a simulator where a numeric value is
misremembered by one threshold for a whole game (p 0.2), Full loses about 1.5 points. Tempering siblings after the first
answer (C^beta) loses 2-3 points even there, because thresholds sit near corpus deciles and each sibling still carries
information. The independence approximation is kept as a measured cost.

### 5.5 Corpus size (granite, `2026-11-27-eval-full-corpus-size`)

The prior is cut to the n most-linked entities; theta and questions stay fixed. Popularity targets, rho 0.1:

| n | Target coverage | Success on covered targets | Full on the same games |
|---|---|---|---|
| 100 | 0.094 | 0.947 | 0.894 |
| 400 | 0.385 | 0.829 | 0.706 |
| 1,200 | 0.830 | 0.693 | 0.660 |
| 1,585 | 1 | 0.644 | - |

Success on covered targets falls roughly 5-8 points per doubling of n. Expected real-world success is about
coverage(n) × success_covered(n). Coverage has to come from human free play: the logging exists, the data does not.

### 5.6 Exploratory: unweighted ensemble

A plain average of the qwen3 and llama raw maps beats Full by 6.2 points [3.4, 9.3] against granite (popularity,
rho 0.1), and by 4.8 [1.7, 7.5] on uniform targets. It is outside the primary family and needs a predeclared confirmation before it can replace Full.

## 6. Limitations

- **No human evaluation yet.** Card mode (cards dealt from test entities, weighted like the simulator's targets) and
  free-mode coverage logging are built and tested, but no study has been run. All numbers are simulator numbers.
- **One independent simulator.** granite is outside the labelers' families but shares the article-reading design and
  the Wikidata numeric substitution, so a sim-to-human gap remains.
- **Corpus is the famous end of Wikidata.** Success on covered targets falls with n, so these numbers do not transfer to
  a larger corpus.
- **Labels are LLM opinions.** The judge subset is small, and Wikidata-decided cells are not representative of the rest.

## 7. Reproducibility

`make corpus label adjudicate theta player eval` rebuilds every artifact. Wikidata and LLM responses are disk-cached, so
rebuilds run offline. Studies run as `make eval STUDY=configs/studies/<name>.yaml`. Every processed Parquet and run
carries `schema_version`, `config_hash` and `git_sha`. The granite player was generated as a tmux job on the GPU host
(`make player PLAYER=granite`, about 13 h).
