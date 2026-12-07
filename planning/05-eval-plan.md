# 05 — Paper evaluation plan: pinned v6, v4 vs v6 decomposition, model families, BU SCC batch job

**Status:** plan only (2026-12-05), no code. Synthesized from two independent drafts (bo2 attempts A and B).
**Paper under audit:** `paper/` at `9424307` (branch `chore/run-artifact-diff-noise`, first added in `68c55b8`). Line
references are `paper/sections/<file>.tex:<line>` at that commit. Tickets (§10) extend the 00 §9 index.

Goal: every number in the paper comes from one pinned, clean-tree SGE job DAG whose outputs the paper `\input`s.
Today the numbers come from about 15 dirty-tree runs across four simulators, two θ generations and two player families,
and several tables are typed by hand.

---

## 0. TL;DR

- **Six main-text claims do not come from v6 under the granite player**, though the text says they do. The worst:
  RQ1 LLM asker (llama player, 2026-11-03 engine, n=100), corpus size (v4 θ), and averaging vs DS (another run's Holm
  family). Plus an arithmetic error and a protocol/discussion contradiction on test reuse.
- **v6 is not pinned.** Run and bundle are `810ae31-dirty`, and Full is whatever `theta.npy` is on disk at eval time.
- **`make eval` is pure NumPy** over the stored granite dense answers. GPU is needed only for LLM-asker games, the
  live/dense check and an optional second player. Pinning v6 is hash verification, never re-labeling.
- **Model families (decided: lean qwen).** qwen3 = knowledge side (labeler, qwen-only θ arm, LLM asker); granite3.3 =
  the only evaluator (dense and live player). v6 stays the frozen headline. RQ1 becomes the thesis test: the same qwen3
  as asker vs as labeler under the engine. A literal single family for all three roles is rejected (§3).
- **SCC:** DAG of SGE jobs with `-hold_jid`; GPU tasks start a private Ollama with pinned digests; CPU array for evals;
  one reduce job writes `paper/generated/*`. A pilot (E-13) measures real costs before the full run.
- **Stats:** 5 fresh seed replicates + uniform census (k=5), B=10⁴, two-level bootstrap, 5 predeclared Holm contrasts,
  TOST (±2 pts) for every "did not help" row.

---

## 1. Findings that change the design

1. **Evaluation needs no LLM.** `aki.eval.run` reads `labels_player_granite.parquet` (`src/aki/eval/run.py:269-297`).
   Re-labeling would *break* the pin: answers change under another runtime or quantization.
2. **The guard refuses a shared family, but only by exact tag.** `check_independence` (`run.py:250-258`) raises when the
   player labeled θ, yet `qwen2.5:7b` passes against a `qwen3:8b` labeler and `deepseek-r1` (qwen/llama distill) passes.
3. **Dirty provenance everywhere.** v6 bundle `810ae31-dirty`, v4 `d853cd7-dirty`; every cited run is `-dirty`. The v6
   manifest `config_hash` (bb21ca2e…) differs from its source run (ab897bfc…). `config.py:27` counts untracked files,
   so the first array task's new run dir marks every later task dirty.
4. **Full is not tied to the bundle.** `run.py:335-349` builds Full from the local `theta.npy`; nothing asserts it equals
   `data/bundles/v6/theta.npy` (`0a886e…`).
5. **v4 vs v6 is confounded.** The `v4 bundle` arm differs in θ (DS over qwen3 + judge, fit with llama3.1 `llm_b` and
   llama player annotators), γ (0 vs 0.7) and exclusions (43 vs 53). The paper calls it "1 LLM + judge"
   (`results.tex:98`) and footnotes only the exclusions (`results.tex:106`).
6. **The primary Holm family is degenerate and cross-run.** In v5-cand "Raw map − Full" ≡ 0, p=1, because v6 *is* the
   raw map. The reported Holm p=0.006 comes from ens3 (Full = DS). `protocol.tex:35` calls it declared in advance.
7. **The LLM-asker path is not the main eval's player.** `guesser.py:125` answers with live single-question calls
   (no Wikidata numeric hybrid, no `rho_kind` slip, draws from the policy rng at `guesser.py:82`); `eval.yaml:31` still
   has `player.model: llama3.1:8b`; `guesser.py:101` overrides `AKI_OLLAMA_HOST`; `eval.yaml:41` runs the asker on CPU.
   Today's sign-flip p floors at 1/(B+1) ≈ 10⁻³ (`stats.py:24-27`), so "McNemar p<10⁻⁵" is not reproducible.
8. **Array-job races.** Run dir `<date>-eval-<corpus><slug>` (`run.py:492-493`) collides for same-day same-slug tasks
   and splits across midnight; every run rewrites `reports/eval.md` (`run.py:517`).
9. **Stale config.** `Makefile:48` `RUN ?=` points at the v4 run next to `VERSION ?= v6`; `eval.yaml:36` lists
   `gemma3:12b` as an independent player though gemma2 now labels θ; `planning/04-report.md` still describes v4.

---

## 2. Paper audit

Severity: **H** = misstates provenance or is wrong; **M** = right but unpinned, underpowered or confounded;
**L** = cosmetic. Flags: MIX (mixed families/simulators), PIN (unpinned/dirty/other run), V46 (v4/v6 confound),
N (small n), CI (missing/unpaired CI), HAND (typed or hard-coded), HIST (llama-era evidence quoted as v6).

| # | Sev | Where | Claim | Actual source | Defect | Flags |
|---|---|---|---|---|---|---|
| F1 | H | `results.tex:2` fn, `:139-141`, `:174-180`; `intro.tex:40`; `make_plots.py:114` | Corpus size is "v6, granite" | `2026-11-27-eval-full-corpus-size`, θ `af5ec6…` = **v4**, γ=0 | Wrong system | V46 PIN |
| F2 | H | `abstract.tex:3,8`; `intro.tex:9-10`; `results.tex:7-32`; `discussion.tex:61,127` | LLM asker 5%/4% vs engine 36%, McNemar p<10⁻⁵ | `2026-11-03-guesser-{free,bank}`: qwen3 asker, **llama3.1 live player**, old engine, n=100, ρ=0, `139f7c4-dirty` | Not the main simulator or system; p not reproducible; "≈13/≈22 questions" ≠ `metrics.json` (10.4, successes only) | MIX N PIN HAND |
| F3 | H | `results.tex:100,106,159-162`; `abstract.tex:11` | Average beats DS +4.0, "predeclared, Holm p=0.006" | `2026-11-29-eval-full-ens3` (θ `00b812…`, Full = DS) | Finding 6 | PIN |
| F4 | H | `protocol.tex:10` vs `discussion.tex:47` | "Fixed before the final release was chosen" | v6 picked after test-split results for three candidates (`experiments/2026-11-29-phase12-ensemble-gemma2.md`) | Self-contradiction | — |
| F5 | H | `method.tex:34` | "1,585 × 335 = 190,440 cells" | 1,585 × 335 = 530,975; 190,440 is the **category-applicable** count | Arithmetic | — |
| F6 | H | `results.tex:98-99,152-154`; tab:ledger (b1); `abstract.tex:11`; `conclusion:133` | v6 vs v4 +8.3 [5.0, 11.6], "1 LLM + judge" | v5-cand `v4 bundle` arm | Finding 5; `shares_sim_model: None` | V46 |
| F7 | M | `protocol.tex:21` | "Names the right category 90% of the time" | `p_cat_sim: 0.9` (`eval.yaml:12`) | A configured knob presented as measured | — |
| F8 | M | `results.tex:205-208`; `appendix.tex:96`; `make_plots.py:135-136` | Oracle flips 2% → −15 pts; article-only −27 | Flip curve **hard-coded** from an ad hoc script (`experiments/2026-11-12-dense-player-eval.md:16-18`, llama, masks era, t_max 20); article-only from `2026-11-25-a2-*` (llama, v4 θ) | Not regenerable; simulator unnamed | HAND HIST |
| F9 | M | `results.tex:156,211-212`; `discussion.tex:16,35` | Removing llama −4.2; EIG +8.4 at cap 20; "6–8 pts"; category turn −1.5 to −2.1 | `a1-granite` (v4 θ); `a5-cap{20,30}`, `a7-*` (llama, v4 θ) | v4/llama-era effects quoted as v6 properties | HIST V46 |
| F10 | M | `results.tex:155-157` | qwen+gemma+judge .705; qwen+llama .712 | `2026-11-29-eval-full-llm-c` (θ `458048…`) | Another run, no paired CI | PIN CI |
| F11 | M | `results.tex:183`; `discussion.tex:96` | qwen3 vs Wikidata: people .639, places .828 | `reports/label_audit.md`, pre-gemma, llama "player" column | Stale | PIN |
| F12 | M | `method.tex:40-56` tab:labels | Answer mix per source | No generator in repo | Untraceable | HAND |
| F13 | M | `results.tex:184`; tab:secondary | 24.2% of targets never solved | Popularity sampling: most targets get one game | Mostly "lost its only game"; needs census k≥3 | N |
| F14 | M | `results.tex:93-96,145-149,157,169-170`; `discussion.tex:18,103`; gray rows | γ, fitted C, judge, third family, all questions "did not help" | CIs include 0 at n=1,000 (±1.5–2.4) | No equivalence test | CI |
| F15 | M | `protocol.tex:34` | "Paired CIs about half as wide" | Not computed | Unverified | CI |
| F16 | M | all v6 numbers; `results.tex:115` | Single split, seed 0; EIG−B4 gap 3.3 → 6.4 with ρ | v5-cand | No seed variance; gap trend is an unpaired cell difference; test seeds reused from selection | PIN CI |
| F17 | M | `results.tex:168`; tab:labelq | log-loss .475, AUC .864, agreement .919; lower half anchored/consensus | v5-cand + `2026-11-25-a1-anchored` (v4 era, 18,176 vs 18,338 cells) | Two θ generations in one table | MIX HAND |
| F18 | M | fig:simswap, `results.tex:187-203`; `abstract.tex:13`; `conclusion:138` | llama-label systems lose 8.1–10.7 vs 2.8–5.7 | a1-* (llama) vs granite, a1-granite (v4 θ, γ=0, τ=0.8) | Leak demo by design, but no v6 analogue | HIST |
| F19 | L | `make_plots.py:14,114,160-163`; fig:cum, fig:rank | Run names hard-coded; traces gitignored | — | Plots silently diverge on rerun | PIN |
| F20 | L | `method.tex:13-36`; `abstract.tex:5-6` | 1,585 / 282 / 335 / 26,212 / 78,778 / 571,320 / 8,990 | data card, labeler logs | Typed by hand (regenerate as a consistency check) | HAND |

**Most suspect, in order:** F2, F6, F1, F3, F9 (cap-20 EIG in the v6 ranking), F8/F12 (hard-coded or hand-typed).

---

## 3. Model families (decision: F1, lean qwen)

The literal reading ("one family for labeler, player and asker") **cannot run** (the guard raises), **invalidates the
headline** (v6 θ contains qwen3, llama3.1, gemma2), and **contradicts the paper's own lesson** (`conclusion:138`,
`results.tex:197-203`: a shared family inflated an ablation from 4.2 to 8.4 pts). The consistency the paper needs is
*one fixed family per role, identical in every number, with the player disjoint from θ*.

| | **F1: qwen = knowledge, granite = evaluator (chosen)** | F2: granite for all three | F3: qwen for all three |
|---|---|---|---|
| Labeler | existing qwen3 labels; qwen-only θ arm (`drop: [llm_b, llm_c, claude]`), no new labeling | new granite labels → θ_granite = v7 | existing qwen3 |
| Player | granite3.3:8b dense (exists, pinned) **and** live | needs a 6th family to stay leak-free | new qwen dense player |
| Asker | qwen3:8b; optional qwen3:32b (larger-asker row, `discussion.tex:61`) | granite | qwen3 |
| Guard | passes | refuses without `--diagnostic-allow-shared` | refuses for v6 and every arm |
| Leak | none on θ; asker and player families differ | labeler = player: +4–5 pts inflation | v6 itself leaked |
| New GPU work | asker games only | + relabel 190,440 cells, new bundle, retune | + qwen dense player |
| Paper validity | headline intact; RQ1 = thesis test | every RQ rerun on a new system | headline invalid |

F2 survives only as a labeled diagnostic under L-04 (θ_granite under the granite player vs a second independent player),
so the paper can quote the leak size.

**VRAM (Ollama Q4_K_M, f16 KV, 8k ctx).** qwen3:8b ≈5.2 GB + ≈1.2 GB/slot; granite3.3:8b ≈4.9 GB + ≈1.3 GB/slot
(40 L × 8 KV heads × 128 × 2 × 2 B ≈ 164 KB/token). Co-loaded with 4 slots each ≈ 20 GB → V100-32G, A40, L40S, A100.
Separately on V100-16G works. qwen3:32b ≈20 GB + KV → `gpu_memory=40G`.

---

## 4. ExecutionPlan

<ExecutionPlan>

**Objective.** Freeze v6 as a hash-pinned baseline, regenerate every paper number from one SGE DAG on BU SCC under F1,
and emit generated tables and macros. Atomic tickets: pins → runner safety → stats → asker → studies + registry →
SCC package → reduce → pilot → full run → paper rewrite.

**BlastRadius** (no other file changes):

| File | Change | Ticket |
|---|---|---|
| `configs/canonical.yaml` (new) | sha256 of bundle files (v4, v6), `theta_sha256`, every `labels_*.parquet`, corpus/split; Ollama digests (qwen3:8b, granite3.3:8b) | E-06 |
| `src/aki/eval/pins.py` (new) | `verify(canonical.yaml)`: refuse a dirty tree or any hash/digest mismatch; write `pins.json` into the run dir | E-06 |
| `src/aki/config.py` | `git_sha` uses `--untracked-files=no` | E-06 |
| `src/aki/eval/run.py` | `eval.full_from: <bundle>` (Full = bundle replay, sha asserted); `--run-dir` / `AKI_RUNS_DIR`, `AKI_RUN_DATE`, `--no-report`; reference overrides `{path, gamma, exclude}` (`from_bundle`); variant `oracle_flip`; family-level guard via `eval.families`; `--diagnostic-allow-shared` (stamped into provenance and `shares_sim_model`); `seeds.list`; call `pins.verify` | E-06, E-07 |
| `src/aki/eval/stats.py` | replicate pooling with two-level (target × seed) bootstrap; B configurable (10⁴); exact McNemar and exact sign-flip for n ≤ 500; TOST; one Holm family across a declared list of (run, contrast); paired/unpaired CI ratio | E-08 |
| `src/aki/eval/guesser.py` | model, host, options from config with `AKI_OLLAMA_HOST`; bank answers from the **dense hybrid** matrix on keyed `u` (same function as `run.simulator`); live granite only for free text, noise keyed by `hash(text)`; `rho_kind`; seeds and n; `--run-dir`; Full taken from J1 traces; J9 live/dense sampler | E-09 |
| `src/aki/eval/paper.py` (new) | reduce: registry + pooled runs → `paper/generated/{claims.json, macros.tex, tab_*.tex, plot_*.tex, diff.md}`; fails if a row resolves to 0 or >1 values or a non-`historical` row's θ ≠ v6 | E-12 |
| `configs/paper.yaml` (new) | claim registry (§8 rows → run, system, targets, ρ, metric) | E-10 |
| `configs/eval.yaml` | `player.model: granite3.3:8b`; drop `players.gemma`; `families:` map; `guesser:` block (qwen3:8b, GPU, n, ρ); `bootstrap: 10000`; `fixed:` from the v6 manifest | E-07, E-09 |
| `configs/studies/paper-*.yaml` (new) | `canonical`, `tune`, `corpus`, `cap20`, `cap30`, `cat`, `a2-{article,hybrid}-{slip,noslip}`, `oracle`, `leak-llama`, `asker-{free,bank}`, `player2` | E-10 |
| `jobs/scc/{env.sh,stage.sh,ollama_up.sh,ollama_task.sh,eval_task.sh,reduce.sh,submit.sh}` (new) | SGE package (§7) | E-11 |
| `Makefile` | `RUN ?=` → v5-cand; targets `pins`, `paper-eval`, `paper-reduce`, `scc-stage`, `scc-submit`, `scc-pull` | E-06, E-11 |
| `tests/test_{pins,run,stats,guesser,paper}.py` | per-change unit tests (§10 acceptance) | each |
| `CLAUDE.md`, `planning/00-architecture-overview.md` §9, `planning/03-…md` adoption table, `train/README.md` | `jobs/` layout row, ticket rows, seed-tagged run dirs | E-06, E-11, E-14 |
| `experiments/2026-12-XX-paper-eval-scc.md` (new) | pilot + full-run entry | E-13, E-14 |
| `paper/figures/make_plots.py`, `paper/sections/*.tex` (paper branch) | read `paper/generated/*`; macros replace hand numbers; text fixes F1–F20 | E-15 |

**NonGoals.**
1. **No re-labeling, no new θ for the headline, no engine change.** v6 labels and `theta.npy` stay byte-identical and
   are only verified by hash. No vLLM client (it changes answers and loses the digest-keyed cache, `ollama.py:65`).
2. **No human study and no app/serving changes.** Test-split reuse (F4) is reduced with fresh seeds and disclosed; a
   fresh-entity holdout (D-09) is optional and post-deadline.

</ExecutionPlan>

---

## 5. Option matrices

All throughput figures are **[est]** until E-13 replaces them. Local basis: ≈2 s/call on matt-pc's 8 GB GPU
(`experiments/2026-11-01`), ≈4 s/call for qwen relabel (`experiments/2026-11-15-entity-meanings`).

### 5.1 LLM runtime inside an SCC job

| | **R1: Ollama per job (chosen)** | R2: vLLM server per job | R3: tunnel to matt-pc |
|---|---|---|---|
| Code change | none beyond the `guesser.py:101` fix (`AKI_OLLAMA_HOST` read at `ollama.py:29`) | new client, guided JSON, new cache key | none |
| Digest / cache parity | identical if blobs are rsynced from matt-pc; asserted against parquet `model_digest` | none: fp16 HF ≠ Q4 GGUF | identical |
| Throughput, 8B, A100 | ≈4–6 in flight, ≈250–400 tok/s | ≈2–3k tok/s | ≈13 h per dense pass |
| Risk | static binary needs a new enough driver (A4) | CUDA build; V100 lacks bf16 | home uptime; ≈30–40 h for RQ1 |

vLLM's batching only pays off for relabeling (a non-goal); asker games are latency-bound single streams.

### 5.2 Job topology

| | T1: one GPU job, sequential | **T2: DAG, GPU tasks + CPU array + reduce via `-hold_jid` (chosen)** | T3: long-lived server job + clients |
|---|---|---|---|
| Wall (after queue) | ≈20–30 h, near GPU `h_rt` ceiling | ≈4–8 h | ≈T2 + queue coupling |
| GPU-h | GPU idles through CPU stages | asker only | + idle server |
| Failure blast radius | everything | one task (`qmod -cj` / resubmit `-t <id>`) | server dies → all clients fail |
| Hazards | none | requires findings 3 and 8 fixed (E-06, E-07) | cross-node ports (A6) |
| Complexity | lowest | moderate | highest |

### 5.3 Seeds, n and paired statistics

Engine cost ≈40 ms/game/core (A9, measured in E-06). Paired SE from v5-cand: EIG−B4 ±1.95 at n=1,000.

| | N1: status quo | N2: 5 fresh target+response seed replicates × 1,000 | **N3: N2 for popularity + uniform census k=5 (chosen)** |
|---|---|---|---|
| Games / condition (pop / uni) | 1,000 / 1,000 | 5,000 / 5,000 | 5,000 / 5,545 (1,109 × 5) |
| Games, canonical (≈28 systems × 2 × 3 ρ) | 168k | 840k | 886k |
| CPU-h | 1.9 | 9.3 | 9.8 |
| Wilson half-width at .73 | ±2.8 | ±1.2 nominal, ±1.5–1.8 clustered | ±1.2 (uniform has no target-sampling variance) |
| Paired Δ half-width: EIG−B4 / fitted C / v6−v4 | 1.9 / 2.3 / 3.3 | ≈0.9–1.1 / 1.0 / 1.5–1.8 (upper bound on gain; A11) | same; 1,109 distinct clusters |
| p floor | 10⁻³ | 10⁻⁴ + exact McNemar | same |
| TOST ±2 on gray rows (F14) | undecidable | decidable if true Δ within ±1 | decidable; all-fail meaningful (F13) |
| Seeds reused from v6 selection | yes (optimistic) | no | no |

**Analysis plan, committed in `configs/paper.yaml` (`family: primary|tost`) before J1 is submitted (merging E-10 is the preregistration):**
- **Primary family (Holm, pop ρ=0.1, pooled replicates):**
  P1 v6 − v4 bundle as served; P2 v6 − B4 half-split; P3 v6 − DS (same 4 sources);
  P4 v6 − B3 elimination; P5 engine on qwen-only θ − qwen3 asker (free mode).
- **Equivalence family (TOST, ±2 pts, 90% CI):** γ=0, fitted C, −judge, −llm_c, all 335 questions, t_max 25.
- **Everything else is exploratory** and labeled. CIs: two-level bootstrap (resample targets, keep all their seeds and
  attempts). The degenerate "Raw map − Full" contrast is removed.

### 5.4 The story: one player, one table per question

Every number in the paper comes from one evaluator: the granite3.3:8b player (dense table, keyed answer noise ρ).
Askers never share granite's family, and θ never does either. qwen3 labels θ and is also the LLM asker, so the RQ1
pairing is "the same model's knowledge, used two ways".

| RQ | Table | Systems (all on the same keyed games) | ρ | n per replicate × reps | Test |
|---|---|---|---|---|---|
| RQ1 can it beat a plain LLM? | Benchmark (`Bench*` macros) | qwen3 asker (free, bank; 32b), Ours (v6), Ours on qwen-only θ, B0 random, B2 prior, B3 elimination, B4 half-split | 0, .1, .2 | 200 × 5 (pop) + 200 × 5 (uniform) | P5 Holm at ρ .1; others paired CI + exact McNemar |
| RQ2 what does the engine buy? | Ledger a | Full vs B0, B3, B4, B2, t_max 20/25, γ=0, fitted C | 0, .1, .2 | 1,000 × 5 | P2, P4 Holm; γ, C, t_max TOST ±2 |
| RQ3 what does the knowledge base buy? | Ledger b, v4→v6 ladder | v4 as served, v4 θ @ v6 knobs, DS, calibrated, LOFO, qwen-only | .1 | 1,000 × 5 | P1, P3 Holm; −judge, −gemma, all-q TOST |
| RQ4 where are the limits? | Corpus, category, flips, caps | corpus top-n, p_cat, oracle flips, cap 20/30, article vs hybrid | 0, .1 | 1,000 × 5 | exploratory, CIs only |

The benchmark table reports success, mean questions (`BenchTurns*`), success@20 and first-guess rate per system.

**Why these n (measured on the X0 v6 traces, popularity ρ .1, 80% power):** the smallest primary effect is P2
(+2.8 pts, SD of paired difference 0.33), which needs about 1,600 games under Holm-5. The hardest TOST (fitted C,
SD 0.35) needs about 2,600. 1,000 × 5 = 5,000 pooled games cover both with margin for target clustering. LLM vs
engine gaps (≥ 30 pts) need about 20 games. The LLM asker's own rate (about 5%) is the binding constraint: 200 per
replicate gives ±3 pts, and pooled over 5 replicates (1,000 games) gives ±1.4 pts.

---

## 6. Experiments (arms)

All arms use `full_from: data/bundles/v6`, `fixed: {gamma: 0.7, tau_guess: 0.8}` (no retuning, so no further test
reuse), the granite dense hybrid player, keyed CRN, and replicate seeds 1..5 unless noted.

| Job | Arm | Study | Systems / factor | Seeds × n | Compute |
|---|---|---|---|---|---|
| J0 | X0 pin | none: `make eval` at tag `paper-eval-v1`, v5-cand config | exact replay of `2026-11-29-eval-full-v5-cand` + engine micro-benchmark | seed 0 × 1,000 | CPU 2 h |
| J1 | X1 canonical | `paper-canonical` | Full, B0, B2, B3, B4, γ=0, t_max 20/25, fitted C, calibrated c, −judge, all questions, Ensemble llm+llm_b; **v4 ladder** (§6.1); **qwen-only θ ± judge**; LOFO −qwen/−llama/−gemma | N3 | CPU ≈10 h (array) |
| J1t | tuning grid | `paper-tune` | γ × τ grid on the tuning split | 1 × 1,000 | CPU 0.5 h |
| J2 | X5 corpus size | `paper-corpus` | corpus_n ∈ {100, 200, 400, 800, 1200} on **v6** | 5 × 1,000 | CPU 0.5 h |
| J3 | X2 strict caps | `paper-cap{20,30}` (`extend: 0`) | Full, B4, B0 | 5 × 1,000 pop ρ.1 | CPU 0.5 h |
| J4 | X3 category | `paper-cat` | p_cat_sim ∈ {0.9, 0.7, 1/3} × model p_cat ∈ {0.95, 1/3} | 5 × 1,000 | CPU 0.5 h |
| J5 | X4 numeric | `paper-a2-*` | hybrid vs article-only × numeric slip {0, 0.1}; same labels | 5 × 1,000 | CPU 0.5 h |
| J6 | X6 oracle | `paper-oracle` | θ = raw map of granite's own answers; flips {0, 2, 5, 10, 15, 20}%, ρ=0, t_max {20, 30}; replaces `make_plots.py:136` (old curve kept as historical) | 5 × 1,000 | CPU 0.5 h |
| J7 | X7 leakage | `paper-leak-llama` (`--diagnostic-allow-shared`, llama player) | X1 θ constructions (incl. v6 − llama) vs the same contrast under granite; paired via `make compare` | 1 × 1,000 | CPU 0.5 h |
| J8 | X8 LLM asker | `paper-asker-{free,bank}` | qwen3:8b × {free, bank} × {pop ρ.1, uni ρ.1: 300 each; pop ρ0, uni ρ0: 100 each}; vs v6 **and** qwen-only-θ engine; bank answers from the dense table so it pairs with J1 r=1; optional qwen3:32b free | 1 × 800 per mode | GPU (§9) |
| J9 | X8b live/dense | E-09 sampler | 2,000 applicable cells: live single-question granite vs dense 40-batch granite; plus a 250-cell cross-hardware relabel check (A10) | — | GPU 0.5 h |
| JR | X9 label tables | `aki.eval.paper` | answer mix per source (tab:labels), per-category agreement vs Wikidata for every source incl. gemma and granite, v6 θ truth quality, corpus counts, capacity at θ∈{.03,.97} | — | CPU min |
| J10 | L-04 (opt.) | `paper-player2` | 2nd disjoint player (olmo2:13b or phi4:14b, not deepseek-r1 distills) → dense labels → J1-lite primary family; hosts the F2 diagnostic | 1 × 1,000 | GPU ≈4 h |

**Honest lower bound for RQ1.** The asker gets article-reading answers to its free-text numeric questions while the
engine gets Wikidata facts for its numeric questions, which favors the engine. tab:guesser shows both engine rows
(hybrid and J5 article-only).

### 6.1 v4 vs v6 decomposition (all in J1, paired on identical games)

| Arm | θ | γ | Excl. | Isolates |
|---|---|---|---|---|
| v6 (Full) | raw map, 4 sources | 0.7 | 53 | headline |
| v4 bundle as served | v4 DS | 0 | 43 | the paper's "previous release" contrast (P1) |
| v4 θ @ v6 knobs (`from_bundle`) | v4 DS | 0.7 | 53 | θ-only effect |
| v6 θ @ γ=0 | v6 | 0 | 53 | prior effect |
| DS, qwen + judge (no llama annotators) | DS | 0.7 | 53 | un-leaked v4-style θ |
| raw qwen + judge → + gemma → + llama | raw map | 0.7 | 53 | per-family increment ladder |
| DS, same 4 sources | DS | 0.7 | 53 | combiner effect, in-run (P3) |
| LOFO ×3 | v6 minus {qwen, llama, gemma} | 0.7 | 53 | per-family value (replaces F10, F9's −4.2) |

Do not presuppose the sign: if the ladder shows v4 → v6 is mostly γ or the question set, the abstract is rewritten.

### 6.2 Supplementary arms (option B, 2026-12-07; `SUPPL=1`, tag `paper-eval-v2`, same date and pins)

A soundness review after J1–J9 were submitted found the free-mode pair confounded (the asker heard live granite, the
engines its dense table: 0.81 exact agreement), selection bias untouched by replicates (v6 was chosen on test-split
games, and replicates replay the same entities), and paper claims still from llama-era or unregistered runs. These arms
run beside the main job from their own checkout (`SCC_DIR=akinate-suppl`), so its pending tasks keep their code.

| Arm | Study / mode | Fixes | Compute |
|---|---|---|---|
| S | `paper-tuneset` (`target_split: tune`) | selection bias: J1's systems on the 476 tuning entities; also writes `label_quality` (tab:labelq) | CPU 5 reps |
| R2 | `paper-temper`, `paper-temper-shift` | sibling tempering at v6 under granite (was V2, llama era), plain and correlated simulator | CPU 5 + 5 |
| W | `paper-leak-ladder` | fig:simswap at v6: six constructions under llama, paired with J1's granite games | CPU 5 reps |
| L | `guesser live` | engines (Full, qwen-only θ) on the free games' targets with live granite answers on dense's keyed slips: like-for-like with the free asker | GPU 5 × 1 GPU |

P5 moved from free to bank mode (paired on the table) before any J8 result; free mode is reported as C02 live rows.
The reduce now checks each pinned run's engine, C and log prior against the bundle (`pins.bundle_drift`), compares
`pins_sha256` rather than the whole `pins.json` (code may differ across tags; the shas are printed), and refuses
dirty-tree runs.

---

## 7. Job design on BU SCC

### 7.1 DAG

```
J0 pins+X0 (CPU) ──┬─> J1 canonical  -t 1-N  (CPU)   replicates × system groups
                   ├─> J1t, J2..J7           (CPU arrays)
                   ├─> J8 asker      -t 1-4  (GPU)   qwen3:8b × {free,bank} × {pop,uni}; opt. qwen3:32b
                   ├─> J9 live/dense         (GPU)
                   └─> J10 player2 (opt.)    (GPU → CPU)
J1..J10 ─(-hold_jid)─> JR reduce (CPU): pins re-check, pooling, Holm/TOST, paper/generated/*, diff.md
```

```sh
J0=$(qsub -terse -P $PROJ -N pins jobs/scc/eval_task.sh pins)
J1=$(qsub -terse -P $PROJ -N canon -t 1-35 -hold_jid $J0 jobs/scc/eval_task.sh paper-canonical | cut -d. -f1)
J8=$(qsub -terse -P $PROJ -N asker -t 1-4 -l gpus=1 -l gpu_c=7.0 -hold_jid $J0 jobs/scc/ollama_task.sh asker | cut -d. -f1)
qsub -P $PROJ -N reduce -hold_jid $J1,$J8,... jobs/scc/reduce.sh
```

### 7.2 SCC specifics (Ax = assumption, §11)

- **Scheduler (SGE).** `#$ -P <project>` (A1), `-N`, `-j y`, `-o logs/`, `-l h_rt=…`, `-t` arrays (`$SGE_TASK_ID`
  selects replicate × system group), `-hold_jid` / `-hold_jid_ad` for the DAG. `qstat -u $USER`, `qdel`, `qrsh`.
- **GPU tasks.** Default to a big GPU: `-l gpus=1 -l gpu_c=8.0 -l gpu_memory=48G` (L40S / A40 / A6000 / A100 / H200; `GPU_MEM=80G` for A100/H200), so
  any one of qwen3:8b, granite or qwen3:32b fits a GPU; `-pe omp 4`. SCC GPUs are Exclusive_Process (E-13): one CUDA
  context, so one model, per GPU. Free mode (live granite player) therefore takes 2 GPUs, one Ollama each.
  Source: https://www.bu.edu/tech/support/research/software-and-programming/gpu-computing/
- **CPU tasks.** `-pe omp 1` (`run()` is single-threaded, `run.py:471`), `-l mem_per_core=4G` (A2).
- **Software.** `module load python3/3.12.x` (A3) or user-side `uv` with `UV_CACHE_DIR=/projectnb/<proj>/$USER/uv-cache`
  (home quota ≈10 GB); `uv sync --frozen` on a login node, `UV_OFFLINE=1` in tasks. Ollama: RCS module if present (A5),
  else the static binary in `/projectnb/<proj>/bin`; no `module load cuda` needed (bundled runtime, A4).
- **Per-task Ollama.** `OLLAMA_HOST=127.0.0.1:$((20000 + JOB_ID % 20000 + SGE_TASK_ID))`, `OLLAMA_MODELS=/projectnb/…`,
  `OLLAMA_NUM_PARALLEL=4`, `OLLAMA_MAX_LOADED_MODELS=2`, `OLLAMA_KEEP_ALIVE=-1`, `OLLAMA_NOPRUNE=1`. Poll `/api/tags`
  ≤120 s, **assert digests equal `canonical.yaml` and the parquet `model_digest`**, export `AKI_OLLAMA_HOST`,
  `trap 'kill $OLLAMA_PID' EXIT`. Never `ollama pull` in a job; mismatch aborts.
- **Storage.** Code: `git clone` at tag `paper-eval-v1` in `/projectnb/<proj>/$USER/akinate`. `make scc-stage` rsyncs
  (`--checksum`) `data/{processed/full,bundles/v4,bundles/v6,raw/wikipedia}` and the LLM cache `data/interim/llm`
  (≈380 MB, cache hits on reruns) from the laptop, and Ollama blobs from matt-pc's `~/.ollama/models` (granite ≈4.9 GB,
  qwen3 ≈5.2 GB). Tasks copy `processed` and `bundles` to node-local `$TMPDIR`; the LLM cache stays on `/projectnb`
  (A7). Runs write under `AKI_RUNS_DIR`; `make scc-pull` brings them back.
- **Offline.** Tasks set `UV_OFFLINE=1`, `HF_HUB_OFFLINE=1` and make no outbound calls (A6). A missing Wikipedia article
  fails the task rather than fetching.
- **Provenance.** Clean tagged checkout required (after the `config.py:27` fix); `submit.sh` sets `AKI_RUN_DATE` once;
  each task gets a unique slug `paper-<arm>-r<k>`; array tasks use `--no-report`, only JR writes `reports/eval.md`.
  `pins.json`, node name, `nvidia-smi --query-gpu=name,memory.total`, Ollama version and digests go in each run dir.

---

## 8. Claim → experiment → artifact

Each row is an entry in `configs/paper.yaml`; `aki.eval.paper` resolves it to `(run_dir, system, targets, ρ, metric) →
value [CI]`. Outputs in `paper/generated/`; `diff.md` lists every row old → new. Rows tagged `historical` are exempt
from the v6 sha check and are cited from frozen run dirs in an appendix marked "development history, not comparable".

| ID | Paper location | Claim (current) | Audit | Regenerated by | Artifact |
|---|---|---|---|---|---|
| C01 | abstract:3, intro:9-10, tab:guesser | LLM asker 5% free / 4% bank | F2 | J8 | `tab_guesser.tex` |
| C02 | abstract:8, results:24, concl:127 | engine 36% vs LLM 5%, p<10⁻⁵ | F2 | J8 vs J1 r=1 (v6 and qwen-only θ), exact McNemar | `tab_guesser.tex`, P5 |
| C03 | results:25 | LLM uses all 3 guesses ≥97% | N | J8 transcripts | `claims.json` |
| C04 | abstract:5, method:13-20 | 1,585 entities (700/500/385), 335 q (212/123), 53 excluded → 282 | F20 | J0 / JR | `macros.tex` |
| C05 | abstract:6, method:31, concl:139 | 104,990 template cells; 26,212 decided; 78,778 open | F20 | JR | `macros.tex` |
| C06 | method:34, intro:47 | 190,440 cells per labeler; "1,585×335" | F5 | JR (count applicable) + text fix | `macros.tex` |
| C07 | method:35-36 | 571,320 answers, 0 parse failures; judge 8,990 cells / 20 q | F20 | JR (parquet metadata) | `macros.tex` |
| C08 | tab:labels | answer mix per source and player | F12 | JR | `tab_labels.tex` |
| C09 | protocol:13 | 476 tuning / 1,109 test | — | J0 | `split.json` hash |
| C10 | protocol:21 | player names category 90% | F7 | text: "configured at 0.9"; J4 sensitivity | — |
| C11 | protocol:32-34 | Wilson ±2.8; paired CIs about half as wide | F15 | JR CI ratio | `claims.json:stats.paired_ratio` |
| C12 | protocol:35 | predeclared primary contrasts | F3 | J1 with §5.3 family | `metrics.json#primary` |
| C13 | abstract:10, tab:headline, results:66-71, discussion:103 | Full .790/.727/.659; uni .727; CI [.699, .754]; B0 .130; B2 .003 | F16 | J1 pooled | `tab_headline.tex` |
| C14 | results:73-76, fig:rho | −6.5 pts per 10% ρ; B3 68.3 → 39.6 | F16 | J1 | `plot_rho.tex` |
| C15 | abstract:11, ledger a, results:113-114 | soft update +19.3, q̄ −11.4 | — | J1 P4 | `tab_ledger.tex` |
| C16 | ledger a, results:115-121 | EIG vs B0 +59.7; vs B4 +2.8 (Holm .020); gap 3.3 → 6.4 with ρ | F16 | J1 P2; gap as a paired interaction with CI | `tab_ledger.tex` |
| C17 | ledger a, results:131, discussion:17 | budget 30 vs 25 +1.3; vs 20 +3.1, −6.9 q | — | J1 | `tab_ledger.tex` |
| C18 | ledger a gray, results:145-149, discussion:18,103 | γ −1.0; fitted C +1.7; grid .733–.750 | F14 | J1 TOST; grid from J1t | `tab_ledger.tex` |
| C19 | abstract:11, ledger b, results:152-154, concl:133 | v6 vs v4 +8.3, ahead in 6/6 by 6.6–10.1 | F6 | J1 P1 + §6.1 ladder | `tab_v4v6.tex` (new) |
| C20 | results:155 | qwen+gemma+judge .705 | F10 | J1 ladder (in-run, paired) | `tab_v4v6.tex` |
| C21 | results:156 | removing llama from v4 −4.2 | F9 | J1 LOFO on v6 | `tab_v4v6.tex` |
| C22 | abstract:11, ledger b, results:159-162 | average vs DS +4.0 (Holm .006) | F3 | J1 P3 (in-run) | `tab_ledger.tex` |
| C23 | ledger b, results:164 | average vs calibrated +3.4 | — | J1 | `tab_ledger.tex` |
| C24 | ledger b gray, results:157,169-170 | 3 LLMs vs qwen+llama +1.5; judge +0.2; 282 vs 335 −0.3 | F14 | J1 TOST | `tab_ledger.tex` |
| C25 | results:168, tab:labelq 1-4, discussion:6 | log-loss .475, Brier .158, AUC .864, agreement 91.9% | F17 | J1 report sections | `tab_labelq.tex` |
| C26 | tab:labelq 5-9 | anchored/consensus DS truth quality | F17 | J1 `anchor: true` variants on v6 sources; old rows → historical | `tab_labelq.tex` |
| C27 | results:119-131, fig:cum, fig:rank, discussion:39 | 1.4% by q10, 18.0% by q20; forced 21.1/13.0/8.5; ranks 245 → 30 → 7 → 1 | F16 F19 | J1 traces (all replicates; hash in `pins.json`) | `plot_cumulative.tex`, `plot_rank.tex` |
| C28 | results:175-180, fig:corpus | 94.7% at 9.4% coverage; n=1200 83.0% / 69.3%; −4.4 to −8.6 per doubling | F1 | J2 | `plot_corpus.tex` |
| C29 | results:182, tab:secondary | person .657 / place .816 / thing .704; s@20; wrong-sure | F16 | J1 | `tab_secondary.tex` |
| C30 | results:183, discussion:96 | qwen3 vs Wikidata: people .639, places .828 | F11 | JR (`aki.labeling.audit` on pinned labels, all sources) | `tab_labels.tex` |
| C31 | results:184 | 24.2% never solved | F13 | J1 uniform census k=5 | `tab_secondary.tex` |
| C32 | abstract:13, results:187-203, fig:simswap, concl:138 | llama-label systems lose 8.1–10.7 vs 2.8–5.7 | F18 | J7 on v6 constructions; v4 dumbbell → historical | `plot_simswap.tex` |
| C33 | results:205-206, fig:flip | 2% flips −15 pts; 10% → 43.9% | F8 | J6 | `plot_flip.tex` |
| C34 | results:207-208 | article-only −27; "born before 1980" 19% vs 90% | F8 | J5 + JR per-question yes-rate vs Wikidata | `tab_ablation.tex` |
| C35 | results:211, discussion:16,35 | cap20 EIG +8.4; cap30 +1.1; "6–8 pts" | F9 | J3 | `tab_ablation.tex` |
| C36 | results:212 | category turn −1.5 to −2.1; mask 2% vs 38% | F9 | J4 (masks: historical, engine no longer has them) | `tab_ablation.tex` |
| C37 | results:213, tab:negative | decaying τ, Bayes-risk, stacks, V2 tempering | historical | not rerun; keep "Sim" column | — |
| C38 | protocol:10, discussion:47 | test reuse | F4 | text fix + fresh replicate seeds; optional D-09 | — |
| C39 | tab:history | development trajectory | historical | append the J1 row; each row tagged with its simulator | `tab_history.tex` |
| C40 | appendix game box | Bill Gates game | — | J1 r=1 traces (`Q5284`, pop ρ0) | `box_game.tex` |
| C41 | method:88 | ≤0.5 bits/answer; ≈21 q for 10.6 bits | — | JR capacity at θ∈{.03,.97} | `macros.tex` |
| C42 | — (new) | live vs dense answer agreement | — | J9 | `claims.json:player.live_dense_agreement` |

---

## 9. Cost and wall clock [est until E-13]

| Stage | Resource | Units | Est. | Basis |
|---|---|---|---|---|
| J0 pins + X0 | 1 core | ≈90k games | 2 h | 40 ms/game (A9) |
| J1…J7 | CPU arrays, 1 core/task | ≈1.1M games | ≈1 h wall; ≈15–25 core-h | N3 |
| J8 asker | 4 GPU tasks | ≈1,600 games × ≈25 calls ≈ 40k asker + ≈20k live-player calls (free) | E-13: 8b free ≈1.5 GPU-h, bank ≈1.1 per replicate; 32b free ≈9 per replicate; ≈40 GPU-h total | 261 s (8b) / 1,618 s (32b) per 120 free games |
| J9 | 1 GPU | 2,250 calls | 0.5 GPU-h | — |
| J10 (opt.) | GPU → CPU | 5,455 dense calls | ≈4 GPU-h | — |
| JR | 1 core | — | 10–30 min | — |
| **Total** | | | **≈4–8 h wall after queue; ≈6–20 GPU-h (+opt.); ≈20–30 core-h** | queue wait excluded (A5) |

---

## 10. Tickets (ordered)

| ID | Ticket | Depends | Acceptance |
|---|---|---|---|
| E-06 | **Pin v6.** `configs/canonical.yaml`, `aki.eval.pins`, Ollama digest assertion, `eval.full_from` (bundle replay, sha asserted), `fixed` from the manifest, `config.py` untracked fix, `Makefile` RUN; tag `paper-eval-v1`; X0 + engine micro-benchmark; 00 §9 rows | — | `make pins` refuses a dirty tree and any mismatched sha/digest; v6 `theta_sha256 0a886e…` verified; X0 `test` rows equal v5-cand to 1e-12; benchmark recorded |
| E-07 | **Runner safety and arms.** `--run-dir`/`AKI_RUNS_DIR`, `AKI_RUN_DATE`, `--no-report`; reference overrides (`from_bundle`), `oracle_flip`; family-level guard via `eval.families`; `--diagnostic-allow-shared` | E-06 | two concurrent same-day runs do not collide; guard refuses `qwen2.5` vs `qwen3`; X1 dry run (`n_games: 20`) builds all systems |
| E-08 | **Stats.** replicate pooling, two-level bootstrap, B=10⁴, exact McNemar / sign-flip for n ≤ 500, TOST, cross-run Holm over a declared list, CI ratio | — | `tests/test_stats.py`: pooled CI equals single run when R=1; known-answer TOST and Holm; CI coverage on synthetic paired data |
| E-09 | **Guesser v2.** config-driven model/host (env respected), dense-hybrid bank answers on keyed `u`, live granite free text with keyed noise, seeds/n/ρ, Full from J1 traces, J9 sampler; `eval.yaml` player and guesser fixes | E-07 | bank answers identical to `run.simulator` on the same keys; bank games pair with J1 r=1 by (target, rep); a fake Ollama asserts the env host; 5-game smoke against local Ollama |
| E-10 | **Studies and registry.** `configs/studies/paper-*.yaml`, `configs/paper.yaml`, primary + TOST families in `paper.yaml` (git sha in every `pins.json` covers it) | E-07, E-08 | each overlay resolves; primary systems exist (`run.py:463` raises otherwise). **Merging is the preregistration** |
| E-11 | **SCC package.** `jobs/scc/*`, `make scc-stage/scc-submit/scc-pull`, `CLAUDE.md` layout row; verify A1–A8 | E-06…E-10 | `submit.sh --dry-run` prints the DAG; `qsub -now n` passes; one CPU and one GPU task finish on SCC |
| E-12 | **Reduce.** `aki.eval.paper` → `paper/generated/*` (claims, macros, tables, plots, `diff.md`); `make_plots.py` reads it | E-08, E-10 | every §8 row resolves to exactly one value; non-`historical` rows assert the v6 sha |
| E-13 | **Pilot on SCC.** r=1, n=200, 20 asker games per cell; measure s/call, core-h per run, VRAM, live/dense agreement, cross-hardware drift | E-11, E-12 | every [est] in §5 and §9 replaced by a measurement in the experiments entry; go/no-go |
| E-14 | **Full run** (F1, T2, N3) at `paper-eval-v1`, plus §6.2 arms at `paper-eval-v2`; experiments entry; 00 §9 and 03 adoption tables | E-13 | all jobs green; `pins_sha256` identical across tasks; `claims.json` complete, no unresolved rows; `make paper-plots` from the same runs |
| E-15 | **Paper rewrite** (paper branch): macros replace hand numbers; reframe RQ1 as the thesis test; v4/v6 decomposition; text fixes F1–F20; historical appendix | E-14 | no hand-typed result outside history tables; `latexmk` passes |
| L-04 | *(opt.)* second disjoint player family (olmo2:13b or phi4:14b) → `labels_player_<fam>` → J1-lite primary family; hosts the F2 diagnostic | E-11 | family ∉ {qwen, llama, gemma, granite, claude}; 0% parse failures; ranking stability across two players (`discussion.tex:65`) |
| D-09 | *(opt., post-deadline)* ≈300 freshly admitted entities as an unseen test (03 §Validation 3) | — | separate slice; labeled by the v6 labelers; reported separately |

---

## 11. Risks, stop conditions and assumptions

**Stop conditions.**
- **X0 does not reproduce v5-cand bit for bit.** Diff `split.json.labels_sha256`, numpy/polars versions and the dirty
  diff behind `810ae31`. No v6 number is cited until X0 matches or the drift is explained in the experiments entry.
- **J9 live/dense agreement < 90%.** Free-mode asker sees a different simulator than bank mode; report both and pair
  only bank mode with J1.
- **Digest mismatch on SCC** → abort, never re-pull.
- **The ladder attributes v4 → v6 mostly to γ or exclusions** → rewrite the abstract's "+8.3 from several families".

| ID | Assumption | Check | Resolve in |
|---|---|---|---|
| A1 | A DS340 `-P` project with GPU access and `/projectnb` quota > 2 GB | `qconf -sprjl`; TA | E-11 |
| A2 | Resource names `gpus`, `gpu_c`, `gpu_memory`, `mem_per_core` | `qconf -sc \| grep -iE 'gpu\|mem'` | E-11 |
| A3 | `python3/3.12.x` module exists | `module avail python3` | E-11 |
| A4 | Node driver supports the Ollama static build's CUDA 12 runtime | `nvidia-smi` in `qrsh -l gpus=1` | E-11 |
| A5 | RCS `ollama` module (else user binary); L40S/A100 queue wait acceptable, fallback V100-32G | `module avail ollama`; `qstat -g c` | E-11 |
| A6 | Compute nodes may lack internet; design is offline regardless | — | — |
| A7 | `aki.net` disk cache is safe for concurrent writers on `/projectnb` | code read + stress test | E-11 |
| A8 | GPU `h_rt` ceiling ≥ 12 h; SU caps for class projects | TechWeb, `acctool` | E-11 |
| A9 | ≈40 ms per engine game per core | X0 micro-benchmark | E-06 |
| A10 | ≈0.25–1 s per asker call; Q4 temp-0 output stable across GPU models | J8/J9 pilot | E-13 |
| A11 | ≈25 LLM calls per asker game; ≥50% of paired variance within targets | 2026-11-03 transcripts; pilot | E-13 |
| A12 | olmo2:13b / phi4:14b available at a pinnable digest | `ollama show` | L-04 |

**Open decisions:** (a) qwen3:32b asker row in scope? Decided: yes, 3 replicates (n = 600 per cell). (b) L-04 in scope? (c) confirm the five primary contrasts in §5.3
before E-10 merges.
