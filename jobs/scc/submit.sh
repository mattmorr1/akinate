#!/bin/bash -l
# Submit the 05 §7.1 DAG from a clean tagged checkout on an SCC login node: J0 pins -> CPU and GPU arrays -> JR reduce.
# --dry-run prints the qsub lines; SCC_PROJECT must be set (env.sh). PILOT=1: E-13 lists, own runs dir, no reduce.
# SUPPL=1: suppl- lists into the same runs dir, no reduce (set AKI_RUN_DATE to the main run's; REPO to its checkout).
# MISSING=1: only tasks whose run dir under AKI_RUN_DATE lacks metrics.json (resubmit a partly failed array).
# ONLY=cpu: drop the GPU lists (their tasks may still be running, so MISSING would duplicate them).
source "$(dirname "$0")/env.sh"
set -euo pipefail
cd "$REPO"
dry=$([ "${1:-}" = --dry-run ] && echo echo || true)
[ -z "$(git status --porcelain --untracked-files=no)" ] || { echo "tracked files changed: commit first" >&2; exit 1; }
uv sync --frozen -q  # with the module python tasks load: array tasks must not race to rebuild .venv
export AKI_RUN_DATE=${AKI_RUN_DATE:-$(date +%F)} ASKER_STUDY=paper-asker
pre=
[ -z "${PILOT:-}" ] || { pre=pilot-; export ASKER_STUDY=paper-asker-pilot AKI_RUNS_DIR=$BASE/pilot-runs; }
[ -z "${SUPPL:-}" ] || pre=suppl-
out=$BASE/logs/$pre$AKI_RUN_DATE-$(git rev-parse --short HEAD)
mkdir -p "$out" "$AKI_RUNS_DIR"
jobs/scc/expand.sh "jobs/scc/${pre}studies.txt" > "$out/cpu.tasks"
jobs/scc/expand.sh "jobs/scc/${pre}askers.txt" > "$out/askers.all"  # free = live player: 2 GPUs (exclusive mode)
[ "${ONLY:-}" != cpu ] || : > "$out/askers.all"
[ -z "${MISSING:-}" ] || for f in cpu.tasks askers.all; do jobs/scc/missing.sh "$out/$f" > "$out/$f.m"; mv "$out/$f.m" "$out/$f"; done
grep -v '^free ' "$out/askers.all" > "$out/gpu.tasks" || true; grep '^free ' "$out/askers.all" > "$out/gpu2.tasks" || true
n() { wc -l < "$out/$1.tasks" | tr -d " "; }
q=(qsub -terse -P "$SCC_PROJECT" -o "$out" -V)
id() { if [ -n "$dry" ]; then echo "$*" >&2; echo "J$RANDOM"; else "$@" | cut -d. -f1; fi; }
j0=$(id "${q[@]}" -N aki-pins -l h_rt=1:00:00 jobs/scc/reduce.sh --pins-only)
jc=$([ "$(n cpu)" -gt 0 ] && id "${q[@]}" -N aki-cpu -t "1-$(n cpu)" -hold_jid "$j0" jobs/scc/eval_task.sh "$out/cpu.tasks" || echo none)
gpu() { [ "$(n "$1")" -gt 0 ] && id "${q[@]}" -N "aki-$1" -t "1-$(n "$1")" "${@:2}" ${GPU_MEM:+-l gpu_memory=$GPU_MEM} \
  -hold_jid "$j0" jobs/scc/ollama_task.sh "$out/$1.tasks" || echo none; }
jg=$(gpu gpu) jg2=$(gpu gpu2 -l gpus=2)
hold=$(echo "$jc $jg $jg2" | tr " " "\n" | grep -v none | paste -sd, -)
jr=$([ -n "$pre" ] && echo none || id "${q[@]}" -N aki-reduce -hold_jid "${hold:-$j0}" jobs/scc/reduce.sh)
echo "AKI_RUN_DATE=$AKI_RUN_DATE logs=$out jobs: pins=$j0 cpu=$jc gpu=$jg gpu2=$jg2 reduce=$jr"
