#!/bin/bash -l
#$ -j y
#$ -l avx2
#$ -pe omp 4
#$ -l gpus=1
#$ -l gpu_c=8.0
#$ -l gpu_memory=48G
#$ -l h_rt=24:00:00
# GPU array task: line $SGE_TASK_ID of the task file is `mode asker rep` (agree: asker and rep are -). 48G fits qwen3:8b,
# granite or qwen3:32b (q4) per GPU on L40S/A40/A6000/A100/H200; free mode gets 2 (submit.sh); GPU_MEM=80G = A100/H200.
source "${REPO:?qsub -V exports REPO}/jobs/scc/env.sh"  # spooled copy: no dirname $0
set -euo pipefail
cpuok
pin
read -r mode asker rep < <(sed -n "${SGE_TASK_ID:-1}p" "$1")
export RUN_LOG=$(dirname "$1") OMP_NUM_THREADS=$NSLOTS OPENBLAS_NUM_THREADS=$NSLOTS MKL_NUM_THREADS=$NSLOTS
source "$REPO/jobs/scc/ollama_up.sh" granite3.3:8b $([ "$asker" = - ] || echo "$asker")
args=(--study "configs/studies/${ASKER_STUDY:-paper-asker}.yaml")
[ "$asker" = - ] || args+=(--asker "$asker")
[ "$rep" = - ] || args+=(--rep "$rep")
aki aki.eval.guesser "$mode" "${args[@]}"
