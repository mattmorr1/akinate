# 06 — PRD: Demo App & Game Logging

**Workstream:** D · **Priority:** P2 (start week 4; the logging schema is fixed now)
**Depends on:** 03 (`GameEngine`), 00 §5 (`games.parquet`)

## 1. Goal
A Streamlit app for playing the game live, used for the demo and the human study. It doubles as the data-collection front end for online learning.

## 2. Features

### v1 (demo)
- Category hint selector (person / place / thing / not sure), which sets a soft prior multiplier and does not hard-filter.
- One question at a time, with five answer buttons (Yes / Probably / Don't know / Probably not / No) and Undo for the last answer. Undo replays the transcript from scratch; the update is commutative, so this is exact.
- A guess screen: "Is it **X**?" with the Wikidata image if available, plus Yes/No. On No, continue (03 §8).
- On loss or quit: "Who were you thinking of?" with search over entity labels, or "not in your list" plus free text. This reveals the target for online learning and out-of-set logging.

### v1 (study)
- A study mode with the condition (B2 / Full) assigned by randomized order and a session ID.
- A suggested-targets mode (05 §6).

### Debug panel (toggle)
- Top-10 posterior bar chart with live updates.
- The EIG of the chosen question vs the runner-up.
- Whether the question was synthesized, with its provenance.
- Posterior entropy per turn.

This panel is the best demo asset. It makes the Bayesian machinery visible.

## 3. Architecture
- `st.session_state` holds the `GameEngine` (03 §10) per session.
- `ModelState` is loaded once with `st.cache_resource`, read-only in the app.
- Online learning does **not** run in the app process. Finished games are appended to `data/processed/games/` as one Parquet file per game, and `make refit` applies them offline (03 §9). This keeps the app stateless and the model reproducible.
- No LLM calls (CLAUDE.md rule).

## 4. Logging contract
One row per turn in `games.parquet` (00 §5), plus a per-game header:

| field | notes |
|---|---|
| `game_id` | uuid4 |
| `session_id` | study session (nullable) |
| `condition` | `B2` \| `Full` \| `demo` |
| `mode` | `free` \| `suggested` |
| `category_hint` | nullable |
| `outcome` | `win` \| `loss` \| `quit` |
| `n_turns`, `n_guesses` | |
| `target_entity_id` / `target_free_text` | revealed target |
| `model_version`, `config_hash` | from `ModelState.meta` |

No IP addresses, names, or other personal data.

## 5. Tickets

### A-01 Engine-backed game page
**Acceptance:**
- a full game is playable
- undo is exact (replay test)
- turn latency under 200 ms end to end

### A-02 Guess + reveal flow
**Acceptance:**
- target search over labels with fuzzy matching
- out-of-set free text is logged

### A-03 Debug panel
**Acceptance:**
- the posterior chart updates every turn
- synth provenance is displayed

### A-04 Study mode
**Acceptance:**
- randomized condition order is logged
- suggested-targets mode works
- the session ends after 2 games

### A-05 Game log writer
**Acceptance:**
- schema-validated against `aki/data/schema.py`
- atomic file writes
- a quit mid-game still writes a partial log
