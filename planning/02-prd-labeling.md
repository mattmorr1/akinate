# 02 — PRD: Labeling & Prior Construction

**Workstream:** A (data & labeling), with B for the aggregation math · **Priority:** P0
**Depends on:** 01 (`entities`, `facts`, `questions`, gold inputs) · **Feeds:** 03 (`cells_prior`), 05 (calibration)

## 1. Goal
Produce `cells_prior.parquet`: for every (entity, question) cell, a prior mean `μ`, a prior strength `κ`, and provenance. Each cell fuses several noisy sources:

| Source | What it gives | Coverage | Noise |
|---|---|---|---|
| Wikidata (deterministic) | yes/no from facts | people and places, sparse | low precision error, high omission |
| Wikidata (absent value) | weak "no" when the property has *other* values | same | moderate |
| LLM (local, Ollama) | 5-level answer, ≥ 1 sample | every applicable cell | unknown → learned |
| McRae | positive-only, weighted by production frequency | things | low for positives; absence uninformative |
| AllenAI 20Q | 5-level human annotations | few cells (things) | human noise, which is what we want to model |
| Human games (later) | 5-level answers with revealed target | grows over time | handled online in 03 §9 |

The core idea: **treat every source as an annotator with a learned confusion matrix** (Dawid–Skene), learned from cells where sources overlap. LLM labels get calibrated against Wikidata and McRae where they co-occur, and that calibration then transfers to cells only the LLM covers.

## 2. LLM labeling

### 2.1 Model selection
- Run 2–3 candidate local instruct models in the 7–14B range through Ollama on the pilot subset (01 §8).
- Pick by (a) agreement with Wikidata gold per template family, (b) calibration against AllenAI human distributions (05 §2), and (c) throughput.
- Record the Ollama model tag **and digest** in every label row. A tag can move; the digest can't.

### 2.2 Prompt design (`aki/labeling/prompts/v1.txt`)
Key decisions:
- **Answer as a typical player, not an expert.** We are modeling what players say, not ground truth. "Is Einstein known for music?" should come back "probably not" even though he played violin.
- **Disambiguate with the description.** "Mercury (planet)" vs "Freddie Mercury".
- **Use the 5-level scale with definitions.** It matches the game's answer space, so LLM labels and player answers live in the same space.
- **Chunk questions** (B = 25–40 per call), keyed by short IDs. Shuffle the order per sample with a recorded seed so position bias is measurable.
- **Enforce structured output** with Ollama's `format` parameter (a JSON schema with enum values), then validate with pydantic.

```text
SYSTEM:
You are helping build a "20 questions" guessing game. For each question, answer the way a
typical well-informed adult player would answer if they were thinking of the given {category}.
Use exactly one of:
  "yes"           – clearly true
  "probably"      – mostly true, or true for most people's understanding
  "unknown"       – a typical player would not know, or it depends
  "probably_not"  – mostly false
  "no"            – clearly false
Answer based on common knowledge, not obscure facts. If a question doesn't make sense for this
{category}, answer the way a confused but cooperative player would (usually "no" or "unknown").

USER:
{category}: {label} — {description}
Questions:
q017: Is your person a musician?
q102: Was your person born before 1950?
...
Return JSON: {"answers": {"q017": "...", "q102": "...", ...}}
```

### 2.3 Sampling strategy
- **Default: k = 1** at temperature 0.7 for all applicable cells.
- **Variance subset: k = 3** (different shuffle seeds) on a stratified 15% of entities. This estimates the per-template-family label entropy, which sets `κ_llm` in §4.4.
- **Pilot: k = 5** for model selection and to measure position bias.

### 2.4 Applicability
Only label cells where the question's `applies_to` includes the entity's category. Non-applicable cells get a fixed prior learned in the pilot: label ~300 non-applicable cells, fit the answer distribution, and use its mean as `μ` with low `κ`.

### 2.5 Throughput budget
```
calls       = Σ_e ceil(M_applicable(e) / B) × k_e
time_hours  = calls × (prompt_tokens / prefill_tps + output_tokens / decode_tps) / parallelism / 3600
```
Rough planning numbers (replace with L-02 measurements): N = 2,000, M_applicable ≈ 200, B = 40, k = 1 (+2 on 15%), giving ≈ 13k calls. At ~6 s per call single-stream that's ~22 h, or ~6 h with 4-way parallelism (`OLLAMA_NUM_PARALLEL`).

If the measured rate is far off, levers in order of preference:
1. Run on a GPU node on BU's shared cluster.
2. Use a smaller model if pilot agreement holds.
3. Increase B to 60 if the pilot shows no accuracy drop at larger chunks.
4. Skip LLM labeling on cells with high-confidence Wikidata facts, except a 10% audit sample.

### 2.6 Caching & robustness
- **Cache key:** `sha256(model_digest, prompt_version, entity_id, sorted(question_ids), sample_idx, shuffle_seed)`.
- **Store:** `data/interim/label_cache.sqlite` (raw response, parsed answers, latency, token counts).
- **Validation failure:** retry once with only the missing or invalid keys; after a second failure, log and leave the cells unlabeled. Unknown keys are dropped.
- **Metrics:** parse-failure rate, latency, and tokens, all logged. Alert if parse failures exceed 2%.

## 3. Gold label construction (`labels_gold.parquet`)

| Rule | Emits |
|---|---|
| Categorical `(pid, value)`: entity has `value` (or a descendant within depth 3) for `pid` | source `wikidata`, answer 0, weight 1 |
| Categorical: entity has ≥ 1 value for `pid`, none matching | source `wikidata_absent`, answer 4, weight 1 |
| Categorical: entity has no value for `pid` | nothing (open world) |
| Numeric threshold: value present | source `wikidata`, answer 0 or 4, weight 1. Values within the fuzz band \|x − t\| < δ_p get **no** deterministic label; 04 models them. |
| McRae: feature listed with production frequency f | source `mcrae`, answer 0, weight f/30 |
| McRae: feature not listed | nothing |
| AllenAI: matched (subject, question) | source `allenai`, one row per annotator, weight 1 |
| Teammate spot-checks (§6) | source `human`, weight 1 |

`wikidata` and `wikidata_absent` are deliberately **separate sources** so the model learns how reliable absence is, rather than us assuming it.

## 4. Aggregation: Dawid–Skene with grouped confusion matrices

### 4.1 Model
For each cell (e, q), a latent binary truth `z ∈ {0, 1}`. Each source s, within question group g(q) (template family, e.g. `occupation_is`, `born_before`, `mcrae_feature`, `manual_physical`), has a confusion matrix

```
Π_{s,g}[z, a] = P(source s says a | truth z),   a ∈ A,   rows sum to 1
```

Binary sources only use codes 0 and 4; McRae only uses 0. The class prior is `ρ_{q,c} = P(z = 1)` for question q and entity category c.

The posterior for a cell with label set `L_eq = {(s, a, w)}`:

```
log P(z | L) ∝ log ρ_{q,c}(z) + Σ_{(s,a,w) ∈ L} w · log Π_{s,g}[z, a]
r_eq = P(z = 1 | L_eq)
```

### 4.2 EM
- **E-step:** compute `r_eq` for all labeled cells (vectorized over a sparse long table).
- **M-step:**
  ```
  Π_{s,g}[z, a] ∝ λ_{s}[z, a] + Σ_{cells, labels from s in g} w · P(z | L) · 1[label = a]
  ρ_{q,c}       = (a_ρ + Σ_{e ∈ c} r_eq) / (a_ρ + b_ρ + n_{q,c})
  ```
  `λ_s` are Dirichlet pseudo-counts per row (see the initialization table).
- **Convergence:** relative change in log-likelihood < 1e-6 or 200 iterations.
- **Label switching:** initialize from gold-heavy sources and assert `Π[1,0] > Π[0,0]` for every source after fitting ("yes" is more likely when the truth is yes).

| Source | Dirichlet prior λ (row z=1 / row z=0, over yes, probably, unknown, probably_not, no) |
|---|---|
| wikidata | strong diagonal: (50, 0, 0, 0, 1) / (1, 0, 0, 0, 50) |
| wikidata_absent | weak: only "no" emitted; learn P(absent \| z=1) vs P(absent \| z=0) |
| mcrae | positive-only: learn P(listed \| z=1) vs P(listed \| z=0) |
| llm:* | mild diagonal: (4, 2, 1, 0.5, 0.5) / (0.5, 0.5, 1, 2, 4) |
| allenai, human | mild diagonal as for llm |

### 4.3 Grouping & sparsity
- Groups g = template family. Merge any group with < 200 overlapping labeled cells into its `kind` (categorical / numeric / feature / manual), so every Π has enough support.
- Report the effective sample size per (s, g) in the QA report.

### 4.4 From posterior to prior (μ, κ)
- `μ_eq = r_eq` for labeled cells.
- `κ_eq` is the pseudo-count strength, i.e. how many player answers it takes to override the prior:
  ```
  κ_eq = clip( κ_min + Σ_{(s,a,w) ∈ L_eq} w · ι_{s,g},  κ_min, κ_max )
  ```
  `ι_{s,g}` is the mutual information between z and a under `Π_{s,g}` (in nats, scaled by a global constant η), so informative sources add more strength. Defaults: κ_min = 2, κ_max = 50, η tuned in 05 §2.3 on held-out human answers.

**Known simplification (document in the write-up):** μ is a posterior over *binary truth* and is used as the mean of θ, the *probability that a player says yes*. Graded questions ("Is it big?") are therefore partly absorbed by the emission matrix C (03 §4). v2 could make z graded.

## 5. Unlabeled cells: hierarchical base rates + embedding model
For cells with no labels at all:

1. **Empirical-Bayes base rate.** For question q and fine class k (the entity's most specific P31 class, or its McRae category), fit a Beta-binomial across classes by method of moments on the `r_eq` of labeled cells:
   ```
   p_{q,k} = (a_q + Σ_{e ∈ k, labeled} r_eq) / (a_q + b_q + n_{q,k})
   ```
   with weak strength `κ_base = 2`.
2. **Embedding model prediction** `μ_embed` from 03 §5, with strength `κ_embed` set from its held-out calibration.
3. **Pool by pseudo-counts:**
   ```
   μ = (κ_base · p_{q,k} + κ_embed · μ_embed) / (κ_base + κ_embed),   κ = κ_base + κ_embed
   ```

The same pooling applies to labeled cells if we choose to blend the embedding model there too (ablation in 05).

Provenance JSON: `{"ds": κ_ds, "base_rate": κ_base, "embed": κ_embed, "sources": ["wikidata","llm:<tag>"]}`.

## 6. QA & audits (`reports/labeling_qa.md`)
1. **LLM vs Wikidata confusion** per template family. This is the headline labeling-quality table.
2. **Position bias:** answer distribution by position within a chunk, plus a χ² test.
3. **Self-consistency:** entropy across the k = 3 samples per family.
4. **Yes-bias:** the LLM's P(yes) on cells Wikidata marks false.
5. **Human spot-check:** 200 cells stratified by source mix, labeled independently by both teammates. Report Cohen's κ between teammates and between each teammate and the DS posterior. These rows also go into `labels_gold` as `human`.
6. **Recovery test:** on synthetic data with known Π and ρ, EM recovers Π within 0.05 L1 per row.

## 7. Tickets

### L-01 Ollama client, prompts, cache
- **Outputs:** `aki/labeling/ollama_client.py` (async httpx, JSON-schema `format`, timeouts), `prompts/v1.txt`, `cache.py` (sqlite).
- **Acceptance:** 100% cache hit on rerun; schema-invalid responses retried once; unit tests with a mocked server.

### L-02 Pilot labeling + model selection ⭐ start here
- **Inputs:** pilot subset (01 §8), 2–3 candidate models, k = 5.
- **Outputs:** `reports/pilot_labeling.md` with per-model agreement vs Wikidata, throughput (prefill/decode tokens per second, s/call), parse-failure rate, position-bias test, and the non-applicable answer distribution.
- **Acceptance:** a model chosen with written justification; a throughput-based estimate for the full run.

### L-03 Gold label builder
- **Outputs:** `labels_gold.parquet` per the §3 rules.
- **Acceptance:** fuzz-band cells excluded; absent vs no-value logic unit-tested; counts per source in the data card.

### L-04 Full labeling runner
- **Outputs:** `labels_llm.parquet`, `make label`.
- **Acceptance:** resumable (kill -9 mid-run, restart, no duplicate calls); progress bar with ETA; applicability filter; variance subset with k = 3.

### L-05 Dawid–Skene EM ⭐ can start now on synthetic data
- **Outputs:** `aki/labeling/dawid_skene.py` with `fit(labels_long, groups, priors) -> DSResult(Pi, rho, r, loglik_trace)`.
- **Acceptance:** recovery test (§6.6) passes; log-likelihood monotone non-decreasing; handles weights and positive-only sources; under 30 s on 2M label rows.

### L-06 Empirical-Bayes base rates
- **Outputs:** `aki/labeling/base_rates.py`.
- **Acceptance:** method-of-moments fit tested on simulated Beta-binomial data; graceful fallback when a class has < 3 members (back off to the category).

### L-07 Prior assembly
- **Outputs:** `cells_prior.parquet` (dense N×M), `make prior`.
- **Acceptance:** no NaNs; μ ∈ [0.01, 0.99] after clipping; κ ∈ [κ_min, κ_max]; provenance parses as JSON; histogram of μ by source mix in the QA report.

### L-08 Labeling QA report
- **Outputs:** `reports/labeling_qa.md` covering all §6 sections.
- **Acceptance:** regenerated by `make label-qa`; figures saved to `reports/figures/`.

## 8. Risks
| Risk | Mitigation |
|---|---|
| LLM answers as an expert, not a player | Prompt framing; calibrate against AllenAI human distributions; measure with human spot-checks |
| LLM yes-bias / sycophancy | Learned confusion matrices absorb systematic bias; monitor yes-bias metric |
| Too little overlap to learn Π_llm for some groups | Group merging (§4.3); add human spot-check cells in weak groups |
| Throughput | §2.5 levers; measure in pilot before committing |
| μ conflates truth uncertainty with graded truth | Documented simplification; emission C absorbs some; v2 graded latent |
