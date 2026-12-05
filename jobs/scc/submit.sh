#!/bin/bash -l
# Submit the 05 §7.1 DAG from a clean tagged checkout on an SCC login node: J0 pins -> CPU and GPU arrays -> JR reduce.
# --dry-run prints the qsub lines; SCC_PROJECT must be set (env.sh). PILOT=1: E-13 lists, own runs dir, no reduce.
source "$(dirname "$0")/env.sh"
set -euo pipefail
cd "$REPO"
dry=$([ "${1:-}" = --dry-run ] && echo echo || true)
[ -z "$(git status --porcelain --untracked-files=no)" ] || { echo "tracked files changed: commit first" >&2; exit 1; }
uv sync --frozen -q  # with the module python tasks load: array tasks must not race to rebuild .venv
export AKI_RUN_DATE=${AKI_RUN_DATE:-$(date +%F)} ASKER_STUDY=paper-asker
pre=
[ -z "${PILOT:-}" ] || { pre=pilot-; export ASKER_STUDY=paper-asker-pilot AKI_RUNS_DIR=$BASE/pilot-runs; }
out=$BASE/logs/$pre$AKI_RUN_DATE-$(git rev-parse --short HEAD)
mkdir -p "$out" "$AKI_RUNS_DIR"
jobs/scc/expand.sh "jobs/scc/${pre}studies.txt" > "$out/cpu.tasks"
jobs/scc/expand.sh "jobs/scc/${pre}askers.txt" > "$out/gpu.tasks"
n() { wc -l < "$out/$1.tasks" | tr -d " "; }
q=(qsub -terse -P "$SCC_PROJECT" -o "$out" -V)
id() { if [ -n "$dry" ]; then echo "$*" >&2; echo "J$RANDOM"; else "$@" | cut -d. -f1; fi; }
j0=$(id "${q[@]}" -N aki-pins -l h_rt=1:00:00 jobs/scc/reduce.sh --pins-only)
jc=$(id "${q[@]}" -N aki-cpu -t "1-$(n cpu)" -hold_jid "$j0" jobs/scc/eval_task.sh "$out/cpu.tasks")
jg=$(id "${q[@]}" -N aki-gpu -t "1-$(n gpu)" ${GPU_MEM:+-l gpu_memory=$GPU_MEM} -hold_jid "$j0" jobs/scc/ollama_task.sh "$out/gpu.tasks")
jr=$([ -n "$pre" ] && echo none || id "${q[@]}" -N aki-reduce -hold_jid "$jc,$jg" jobs/scc/reduce.sh)
echo "AKI_RUN_DATE=$AKI_RUN_DATE logs=$out jobs: pins=$j0 cpu=$jc gpu=$jg reduce=$jr"
