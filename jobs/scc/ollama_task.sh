#!/bin/bash -l
#$ -j y
#$ -pe omp 4
#$ -l gpus=1
#$ -l gpu_c=8.0
#$ -l gpu_memory=80G
#$ -l h_rt=24:00:00
# GPU array task: line $SGE_TASK_ID of the task file is `mode asker rep` (agree: asker and rep are -). Fallback when
# the 80G queue stalls: qsub -l gpu_c=7.0 -l gpu_memory=24G (05 §7.2, A5).
source "${REPO:?qsub -V exports REPO}/jobs/scc/env.sh"  # spooled copy: no dirname $0
set -euo pipefail
read -r mode asker rep < <(sed -n "${SGE_TASK_ID:-1}p" "$1")
export RUN_LOG=$(dirname "$1")
source "$REPO/jobs/scc/ollama_up.sh" granite3.3:8b $([ "$asker" = - ] || echo "$asker")
args=(--study configs/studies/paper-asker.yaml)
[ "$asker" = - ] || args+=(--asker "$asker")
[ "$rep" = - ] || args+=(--rep "$rep")
aki aki.eval.guesser "$mode" "${args[@]}"
