# 04 — PRD: On-Demand Question Synthesis (Template-Based, No LLM)

**Workstream:** B · **Priority:** P1 (design now, build after S-06)
**Depends on:** 01 (templates, facts, ancestors), 02 (prior builder, DS reliabilities), 03 (EIG, selection)

## 1. Goal
Each turn, generate new candidate questions tailored to the current belief, so the effective question bank grows to fit the posterior instead of staying fixed. Candidates come only from Wikidata properties plus templates. No LLM is involved. Candidates compete with bank questions under the same EIG / Thompson selection (03 §7).

**Defensible novelty claim (for the write-up):** synthesis from a structured knowledge base at inference time, with (a) categorical values chosen by posterior mass, (b) numeric thresholds at the posterior-weighted median, and (c) per-property fuzziness learned from gameplay to model imprecise player knowledge.

## 2. Candidate generation (per turn)
Run on the top-K entities from 03 §7.2 (K ≤ 500).

### 2.1 Categorical candidates
For each whitelisted item-valued property p (01 §4.2):
1. Collect values v, plus ancestors within depth ≤ 3, held by any top-K entity.
2. Compute the posterior mass `m_v = Σ_{e ∈ topK} π(e) · 1[e has v]`.
3. Keep values with `m_v ∈ [0.15, 0.85]` that aren't already asked or already in the bank. Rank by `|m_v − 0.5|` and keep the top 100.
4. Build the candidate's θ̄ column with the **shared cell-prior function** (§5):

| Entity's facts for p | μ | κ source |
|---|---|---|
| has v (or a descendant) | 1 − ε_has, ε_has from DS `Π_wikidata` | DS reliability |
| has other values, not v | from DS `Π_wikidata_absent` | DS reliability |
| no values for p | base rate `p_{q,k}` (02 §5), blended with the embedding model | κ_base + κ_embed |

`m_v` here only counts entities with known facts. Entities with unknown values contribute through their base rate when EIG is computed. This is the right behavior, not a bug.

### 2.2 Numeric candidates
For each whitelisted numeric property p with a template:
1. Work in the transformed space x' = transform(x): identity for years, log10 for population and area.
2. Compute the **posterior-weighted median** t\* of x' over top-K entities with known values, plus the 0.35 and 0.65 weighted quantiles. That gives 3 candidates per property.
3. **Round to a human-friendly value:**
   - years: nearest 5 (nearest 10 if \|t\| > 1000 years ago)
   - counts: a 1–2–5 series (1M, 2M, 5M, 10M …)
   - heights and elevations: 2 significant figures

   Rendering uses the rounded threshold and θ is computed from it, so the text and the math always agree.
4. **Fuzzy θ for "x greater than t" templates** (reverse the sign for "before" / "less than"):
   ```
   θ[e] = σ( (x'_e − t) / τ_p )                            if x_e known
   θ[e] = mean_{e' ∈ class(e), x_{e'} known} σ( (x'_{e'} − t) / τ_p )   otherwise (class-conditional marginal)
   ```
   with κ for known-x cells set from the DS reliability of the `wikidata` source, and κ_base for marginalized ones.

### 2.3 Hierarchy and redundancy
Ancestor values give coarse questions ("musician?") and descendants give fine ones ("drummer?"). EIG picks the granularity automatically. After a "no" to a coarse question, descendant candidates have low θ̄ for most surviving entities and naturally score low. No special pruning is needed. Do deduplicate by `(template_id, pid, value_qid | rounded threshold)`.

### 2.4 Budget
Generation plus θ̄ column construction under 30 ms. At most 200 synthesized candidates per turn, scored jointly with the bank in one EIG call.

## 3. Promotion and persistence
- When a synthesized candidate is **asked**, persist it to `data/processed/synth_questions.parquet` (append-only), keyed by its stable `question_key` (00 §5), e.g. `born_before|P569||1965`. Game logs and online counts (03 §9) reference this key.
- Within a running game, a synthesized candidate gets a temporary column index past M; it never escapes the process.
- `make refit` merges promoted synth questions into `questions.parquet` with `source = synth` and reassigns dense `question_id`s.
- Never-asked candidates are discarded at the end of the turn.

## 4. Fuzziness parameters τ_p

### 4.1 Prior
`log τ_p ~ Normal(log τ0_p, 0.5²)`, with hand-set τ0 in transformed units:

| Property | Transform | τ0 |
|---|---|---|
| P569 birth year | identity | 8 years |
| P570 death year | identity | 8 years |
| P571 inception | identity | 15 years |
| P1082 population | log10 | 0.15 |
| P2046 area | log10 | 0.2 |
| P2044 elevation | log10 | 0.1 |
| P2048 height | identity (m) | 0.05 (people), 10 (structures) |

These are starting guesses. 05 checks that τ recovery works in simulation before we trust learned values.

### 4.2 Learning (MAP)
During `make refit`, for each property p, take every human-game observation (x'_{e\*}, t, a) where a numeric question on p was asked and the target's value is known:
```
ℓ_p(log τ) = Σ_obs log[ θ(τ) C[1,a] + (1 − θ(τ)) C[0,a] ] + log Normal(log τ; log τ0_p, 0.5²)
θ(τ) = σ( ± (x'_{e*} − t) / τ )
```
Maximize with `scipy.optimize.minimize_scalar` over log τ (bounded within ±3 of log τ0). Report the effective number of observations per property. With fewer than 20 observations, the prior dominates by design.

### 4.3 Validation in simulation
The simulated player (05 §3) answers numeric questions with its own τ_true. Check that MAP recovers τ_true within 25% after 300 relevant observations.

## 5. Shared cell-prior function
To keep offline priors and online candidates consistent, both L-07 (02) and synthesis call one function:
```python
def cell_prior(entity_ids, question_spec, facts_index, ds_result, base_rates, embed_model, tau) -> (mu, kappa)
```
Any change to prior logic happens there once.

## 6. Tickets

### Q-01 Shared `cell_prior` function
Refactor out of L-07. **Acceptance:** L-07 output is unchanged after the refactor (golden-file test).

### Q-02 Categorical candidate generator
**Acceptance:**
- mass filter and dedupe tested
- ancestor values included
- ≤ 100 candidates
- under 15 ms at K = 500

### Q-03 Numeric candidates + rounding + fuzzy θ
**Acceptance:**
- weighted-quantile function tested against a brute-force version
- rounding tested for each property family
- θ monotone in x for a fixed t
- class-marginal fallback for missing x

### Q-04 τ_p prior + MAP fit
**Acceptance:** recovery test on simulated observations (§4.3); bounded optimization; report of τ_p per property.

### Q-05 Synth registry + promotion
**Acceptance:**
- stable `question_key`s across restarts
- append-only
- refit merges without key collisions

### Q-06 Ablation switches
`synth: {enabled, categorical, numeric}` config flags, consumed by 05's ablations.

## 7. Risks
| Risk | Mitigation |
|---|---|
| Synthesized questions are unnatural ("Was your person born before 1965?") | That one is natural; also apply a render blacklist for awkward property/value combos; human review of the 200 most-asked synth questions |
| Wikidata gaps make candidates look more informative than they are | Unknown-value entities use base rates, not "no"; DS-learned absence reliability |
| τ_p unidentifiable with few games | Strong prior; report effective observations; τ only matters near the threshold |
| Candidate explosion | Mass filters + caps; profiling in S-10 |
