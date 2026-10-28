# Pilot corpus v0
**Date:** 2026-10-28 · **Tickets:** D-01, D-04/D-06 (pilot slice), 01 §8 · **Data:** see `reports/pilot_data_card.md`

## Question
Can we build the 01 §8 pilot (40 people / 30 places / 30 things, ~60 questions) end to end from Wikidata with the 00 §5 contracts?
How much hand curation does label -> QID resolution need?

## Setup
`make pilot` with `configs/pilot.yaml`, `templates.yaml`, `manual_questions.yaml` and `wikidata.yaml`, against WDQS.

## Result
- 100 entities, 2,651 facts and 57 questions (27 Wikidata-template, 30 manual). There is no McRae file yet, so 15 `manual_feature` questions stand in for the McRae ones.
- **Resolution:** with only the first-search-hit rule and a category check, 13 of 30 *things* resolved wrong ("apple" went to Apple Inc., "car" to the constellation Carina, "telephone" to a Lady Gaga single).
  Requiring things to be a class (has P279) or a taxon fixed 10 of them. Five pins remain: cat, elephant, chair, Sydney and Grand Canyon.
  Every pick goes to `data/interim/pilot/resolution.csv` for review.
- **Rebuild:** offline from the cache in about 1 s. The outputs match exactly apart from `created_at`.
- **Coverage (data card):** person P106/P27/P569 at 100%, P570 at 62% (the rest are alive), height at 42%. Place population at 67%, continent at 67% (landmarks often lack P30).
  Things have almost no useful Wikidata facts, which confirms that LLM and McRae labels must carry them (01 §4.2).
- **Popularity:** sitelinks is a weak proxy for things and some people. Serena Williams (125) and Meryl Streep (134) rank below obscure places, and "bottle" ranks at 117.

## Decision
- Keep the class-or-taxon rule for things. At full scale (D-03), McRae -> QID mapping gets its own confidence score per 01 §3.3.
- `pageviews_365d` is worth fetching before tuning gamma (03 §2 / 05). Sitelinks alone will mis-rank the things.
- Question-bank issues to fix in D-05 and D-06, not the pilot:
  - Without class closure we get both "actor" and "film actor".
  - "autobiographer" passes the support filter but is useless.
  - P27 splits "United Kingdom" from "United Kingdom of Great Britain and Ireland".
  - US citizenship is filtered out by `max_support_frac` at N=40.
- `capital_city` (P1376) also fires for sub-national capitals (Sydney, Mumbai, Toronto). Decide in L-0x whether players read it as a national capital.
- **Next:** L-01 Ollama client, then L-02 pilot labeling on this corpus.
