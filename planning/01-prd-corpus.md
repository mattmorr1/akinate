# 01 — PRD: Corpus (Entities, Facts, Question Bank, Gold Sources)

**Workstream:** A (data & labeling) · **Priority:** P0 · **Depends on:** — · **Feeds:** 02, 03, 04, 05

## 1. Goal
Produce the four offline tables everything else is built on: `entities`, `facts`, `questions`, and the gold-source inputs to `labels_gold`. These must be reproducible from raw downloads and must document their missingness, because missingness drives the prior model in 02/03.

## 2. Scope

**In scope (v1)**
- ~1,500–2,000 entities across three categories:
  - **People**: ~700, real and notable
  - **Places**: ~500 (countries, major cities, landmarks, natural features)
  - **Things**: ~400–500, anchored on the McRae concept set
- Wikidata facts for a whitelisted property set.
- A static question bank of ~400–600 questions from templates plus ~100 manual questions.
- Ingestion of McRae feature norms and the AllenAI Twenty Questions data.

**Out of scope (v1)**
- Fictional characters.
- Non-English labels.
- Entities without a Wikidata QID, except McRae things that don't map.
- Sensitive properties. The following are **never** turned into questions: religion (P140), ethnic group (P172), sexual orientation (P91), manner/cause of death (P1196, P509), medical conditions (P1050). Exclude people born after 2008 (minors).

## 3. Entity selection

### 3.1 People
- **Candidate pool:** `?item wdt:P31 wd:Q5` ranked by `wikibase:sitelinks`.
- **Diversity quotas** prevent a pool that is 60% politicians. Bucket by occupation group via P106 (with P279 closure): politicians, athletes, musicians, actors/filmmakers, writers, scientists/inventors, historical rulers/military, business, other. Cap each bucket at ~15% and fill from the next-highest sitelinks.
- **Minimum:** sitelinks ≥ 60. Tune so the tail is still recognizable to a US college student; spot-check 50 random entries from the bottom decile.

### 3.2 Places
- Sovereign states (`wdt:P31 wd:Q3624078`): all, ~190, cap at 120 by sitelinks.
- Cities (`wdt:P31/wdt:P279* wd:Q515`) with population > 1M or sitelinks ≥ 80: ~200.
- Landmarks and natural features: tourist attractions (Q570116), mountains (Q8502), rivers (Q4022), lakes (Q23397), buildings/structures with sitelinks ≥ 60: ~180.

### 3.3 Things
- Start from the McRae concept list (541 concepts).
- Map each concept to a Wikidata QID with `wbsearchentities` plus P31/P279 sanity checks. McRae disambiguates homonyms (e.g. `bat_(animal)` vs `bat_(baseball)`); carry that into the query.
- Write the mapping to `data/interim/mcrae_qid_map.csv` with a `confidence` column. A human reviews every row below 0.8 confidence (~30 min of work).
- Concepts that don't map stay in the set with `qid = mcrae:<concept>`. They get no Wikidata facts and rely on McRae plus LLM labels.

### 3.4 Popularity
Store `sitelinks` for all entities and optionally `pageviews_365d` from the Wikimedia pageviews REST API, for the enwiki article. 03 §2 turns these into `log_prior`.

## 4. Wikidata access

- **Endpoint:** WDQS (`https://query.wikidata.org/sparql`) with a descriptive `User-Agent` (project name + contact email). WDQS enforces a 60 s timeout per query.
- **Fallback:** large full scans like "all humans ordered by sitelinks" may time out on WDQS. Use the QLever Wikidata endpoint for those, or slice by occupation bucket.
- **Batching:** fact queries use `VALUES ?item { … }` with ≤ 200 QIDs per request.
- **Caching:** every raw response is written to `data/raw/wikidata/<sha256(query)>.json` and reused on rerun.
- **Retries:** exponential backoff on 429/5xx, respect `Retry-After`, max 4 concurrent requests.

### 4.1 Truthy vs full statements
Use truthy `wdt:` for item-valued properties, which returns best-rank values only. For quantities, use the normalized value path `p:Pxxx/psv:Pxxx/wikibase:quantityNormalized/wikibase:quantityAmount` so units are SI. Dates come from `wdt:` as `xsd:dateTime`. Convert to fractional year, keep BCE as negative, and drop the day/month when the precision is year-level or coarser.

### 4.2 Property whitelist

| Category | Property | Kind | Notes |
|---|---|---|---|
| all | P31 instance of, P279 subclass of | categorical | expanded with ancestors (§5) |
| people | P106 occupation | categorical | multi-valued; hierarchy-expanded |
| people | P27 country of citizenship | categorical | multi-valued |
| people | P21 sex or gender | categorical | as recorded |
| people | P569 date of birth | numeric (year) | |
| people | P570 date of death | numeric (year) | "alive?" derived (§6.3) |
| people | P641 sport, P136 genre, P1303 instrument | categorical | |
| people | P39 position held | categorical | whitelist of notable positions only |
| people | P166 award received | categorical | whitelist: Nobel prizes, Academy Award, Grammy, Olympic medals, etc. |
| people | P2048 height | numeric (m) | sparse; still useful for athletes |
| places | P17 country, P30 continent | categorical | |
| places | P1082 population | numeric | log10 scale for thresholds |
| places | P2044 elevation, P2046 area, P2048 height | numeric | SI normalized |
| places | P571 inception | numeric (year) | |
| places | P625 coordinates | numeric (lat, lon) | → hemisphere questions |
| places | P1376 capital of | categorical | → "is it a capital city?" |
| places | P463 member of | categorical | whitelist: EU, NATO, UN, G7 … |
| things | P186 made from material, P366 has use | categorical | sparse; LLM and McRae carry most of this |

Store everything in `facts.parquet` (long format, see 00 §5).

## 5. Class hierarchy closure
Many questions are only good at a coarser level ("musician?" is more useful than "jazz bassist?").

- For every class QID appearing in P31 or P106 values, fetch P279 ancestors up to depth 3.
- Store as `data/processed/class_ancestors.parquet` (`qid`, `ancestor_qid`, `depth`).
- An entity matches a categorical question `(pid, value)` if any of its values for `pid` has `value` as itself or an ancestor within depth ≤ 3.
- Guard against pathological hierarchy: drop ancestors that cover > 40% of entities in that category (e.g. "person", "entity") and cap fan-out per class at 20.

## 6. Question bank

### 6.1 Template specification (`configs/templates.yaml`)
```yaml
- id: occupation_is
  pid: P106
  kind: categorical
  applies_to: [person]
  text: "Is your person a {value_label}?"     # article handled by renderer (a/an)
  value_selection:
    min_support: 15            # ≥ 15 entities have this value (after closure)
    max_support_frac: 0.5      # ≤ 50% of category; else question is near-useless
    max_values: 60
- id: born_before
  pid: P569
  kind: numeric
  applies_to: [person]
  text: "Was your person born before {threshold_label}?"
  thresholds: deciles          # static bank: deciles of the property's distribution
  transform: identity          # or log10 for population
- id: population_over
  pid: P1082
  kind: numeric
  applies_to: [place]
  text: "Does it have a population over {threshold_label}?"
  transform: log10
  thresholds: deciles
```

The renderer handles articles, pluralization, and threshold labels, rounding to human-friendly values such as 1950 or 1 million. **Thresholds are rounded before facts are evaluated**, so the question text and the logic always agree.

### 6.2 Coverage targets
| Source | Target count |
|---|---|
| Wikidata categorical | 250–400 |
| Wikidata numeric (static deciles) | 60–100 |
| McRae features (top features by number of concepts listing them) | ~120 |
| Manual boolean questions | ~100 |

Manual questions cover what Wikidata can't, e.g. "Is it alive?" (things), "Can you hold it in one hand?", "Is it found in a kitchen?", "Is your person known for comedy?". They are labeled by the LLM plus gold sources (02).

### 6.3 Derived questions
- **"Is your person alive?":** yes if no P570 **and** birth year > 1910. Unknown if no P570 and born ≤ 1910. No if P570 exists.
- **Hemisphere:** from P625 latitude and longitude.
- **"Is it a capital city?":** P1376 exists.

### 6.4 Question applicability
`applies_to` restricts which categories a question is meaningful for. For a non-applicable pair (e.g. "born before 1950?" for the Eiffel Tower), 02 sets the prior to the player's expected behavior, a high P("no") or P("don't know"). Never exclude the entity. Players do sometimes get the category wrong in their head.

## 7. Gold sources

### 7.1 McRae feature norms
- **Input:** the concept–feature file distributed with McRae et al. (2005). Columns include concept, feature, and production frequency (number of 30 participants who listed it).
- **Map features to questions:** normalize the feature string, e.g. `has_legs` → "Does it have legs?" and `used_for_cutting` → "Is it used for cutting?". Keep features listed for ≥ 5 concepts.
- **Gold labels:** a listed feature becomes `answer = 0 (yes)`, `weight = prod_freq / 30`.
- ⚠️ **Do not emit negative labels for unlisted features.** Feature norms are free recall. Participants rarely list obvious features (e.g. "has a heart" for a dog), so absence is weak evidence at best. 02 handles absence as missing.

### 7.2 AllenAI Twenty Questions
- **Input:** github.com/allenai/twentyquestions. Inspect the schema first. Expected contents: a subject, a yes/no question, the original asker's answer, and crowd annotations on a five-point frequency scale (always / usually / sometimes / rarely / never).
- **Map to codes:** always → 0, usually → 1, sometimes → 2, rarely → 3, never → 4.
- **Uses:**
  1. **Emission matrix C:** the spread of human annotations for the same (subject, question) pair estimates answer noise (03 §4).
  2. **LLM calibration set:** run the labeling LLM on a sample of these pairs as asked, out of our bank, and compare to the human distribution (05 §2).
  3. **Gold labels** where the subject maps to one of our things and the question matches a bank question (fuzzy text match ≥ 0.9 cosine on embeddings, manually confirmed).
- Check the license and cite it in the write-up.

## 8. Tickets

### D-01 Wikidata client
- **Inputs:** none.
- **Outputs:** `aki/data/wikidata.py` with `sparql(query) -> list[dict]`, `search_entities(label) -> list[dict]`, and response caching plus retry/backoff.
- **Acceptance:** cached rerun makes zero network calls; recorded-response tests; QLever fallback switch in config.

### D-02 Entity selection (people, places)
- **Inputs:** `configs/entities.yaml` (quotas, thresholds).
- **Outputs:** `data/interim/entities_people.parquet`, `entities_places.parquet`.
- **Acceptance:** quotas respected; report of the bucket distribution; the bottom-decile spot-check list exported to CSV for review.

### D-03 McRae ingestion + QID mapping
- **Outputs:** `data/interim/mcrae_concepts.parquet`, `mcrae_features.parquet`, `mcrae_qid_map.csv`.
- **Acceptance:** ≥ 85% of concepts mapped at confidence ≥ 0.8; homonyms resolved; unmapped concepts listed.

### D-04 Facts extraction
- **Inputs:** entity QIDs, property whitelist.
- **Outputs:** `facts.parquet`.
- **Acceptance:** units normalized (spot-check 20 heights, elevations, and areas); dates to fractional years including BCE; per-property coverage table (fraction of entities with ≥ 1 value) saved to `reports/data_card.md`.

### D-05 Class hierarchy closure
- **Outputs:** `class_ancestors.parquet`.
- **Acceptance:** depth ≤ 3; > 40% ancestors pruned; unit test where "singer" reaches "musician".

### D-06 Template engine + static question bank
- **Inputs:** `configs/templates.yaml`, facts, ancestors, McRae features, `configs/manual_questions.yaml`.
- **Outputs:** `questions.parquet`.
- **Acceptance:** support filters applied; no duplicate texts; every question has non-empty `applies_to`; renderer tests for articles and threshold rounding.

### D-07 AllenAI ingestion
- **Outputs:** `data/interim/allenai_20q.parquet` (subject, question, answer codes from annotators, n_annotators), plus a subject → entity mapping for things.
- **Acceptance:** code mapping tested; inter-annotator spread summary in the data card.

### D-08 Corpus build + data card
- **Outputs:** `entities.parquet` (dense `entity_id`), `make corpus`, `reports/data_card.md` (counts per category, per-property coverage, question counts per source, missingness heatmap).
- **Acceptance:** a full rebuild from cache takes under 2 minutes; IDs are stable across reruns given the same config.

### Pilot subset (do first, this week)
40 people, 30 places, and 30 things, with 60 questions (30 Wikidata-derived, 15 McRae, 15 manual). This is the input for L-01 to L-03 and the 05 pilot calibration.

## 9. Risks
| Risk | Mitigation |
|---|---|
| WDQS timeouts on large scans | QLever fallback; bucket slicing |
| Thing mapping ambiguity | Confidence score + manual review; keep unmapped things |
| Wikidata incompleteness (open world) | Never emit "false" from absence; per-property missingness feeds the prior |
| Temporal facts (citizenship changes, population over time) | Truthy best-rank values; accept the noise; the LLM and human answers correct it |
| Popularity skew toward US/Europe | Diversity quotas; report geographic distribution in the data card |
