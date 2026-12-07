# Sourced by GPU tasks as `ollama_up.sh PLAYER [ASKER]`: one private Ollama per assigned GPU on a free port, digests
# checked against canonical.yaml. Two GPUs: player on the first (AKI_OLLAMA_HOST), asker on the second (AKI_ASKER_HOST).
OLLAMA_BIN=$(command -v ollama) || { echo "no ollama on PATH or in $BASE/bin (A5)" >&2; exit 2; }
# SCC GPUs are Exclusive_Process: a second CUDA probe zeroes the device, and Vulkan then offers the unassigned GPUs (the
# reaper kills those). One CUDA library = one probe; no Vulkan/ROCm; one model (one runner context) per GPU.
[ -n "${CUDA_VISIBLE_DEVICES:-}" ] || { echo "no CUDA_VISIBLE_DEVICES: SGE assigned no GPU" >&2; exit 4; }
pin  # here, not in ollama_task.sh: qsub spools the task script at submit, this file is read at run time
export CUDA_DEVICE_ORDER=PCI_BUS_ID OLLAMA_VULKAN=0 GGML_VK_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= HIP_VISIBLE_DEVICES=
export OLLAMA_LLM_LIBRARY=cuda_v12 OLLAMA_SCHED_SPREAD=0
echo "$(hostname) CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES" >&2
nvidia-smi --query-gpu=index,pci.bus_id,name,memory.total --format=csv,noheader -i "$CUDA_VISIBLE_DEVICES" >&2
nocuda() {  # an exclusive GPU already held by another context: SGE exit 99 requeues (another node), 5 tries then fail
  nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv -i "$CUDA_VISIBLE_DEVICES" >&2
  tries=$(( $(cat "$RUN_LOG/retry-$JOB_ID-${SGE_TASK_ID:-0}" 2>/dev/null || echo 0) + 1 ))
  echo "$tries" > "$RUN_LOG/retry-$JOB_ID-${SGE_TASK_ID:-0}"
  echo "Ollama found no CUDA device on $(hostname) GPU $1 (would run on CPU), try $tries/5" >&2
  exit $((tries < 5 ? 99 : 6)); }
IFS=, read -ra GPUS <<< "$CUDA_VISIBLE_DEVICES"
HOSTS=() OLOGS=() OLLAMA_PIDS=()
trap 'kill "${OLLAMA_PIDS[@]}" 2>/dev/null' EXIT
for k in "${!GPUS[@]}"; do  # one at a time: concurrent discovery probes race on exclusive GPUs (E-13, scc-701)
  HOSTS+=("127.0.0.1:$(python3 -c 'import socket; s = socket.socket(); s.bind(("", 0)); print(s.getsockname()[1])')")
  OLOGS+=("$RUN_LOG/ollama-$JOB_ID-${SGE_TASK_ID:-0}-$k.log")
  CUDA_VISIBLE_DEVICES=${GPUS[k]} OLLAMA_HOST=${HOSTS[k]} "$OLLAMA_BIN" serve > "${OLOGS[k]}" 2>&1 &
  OLLAMA_PIDS+=($!)
  for _ in $(seq 120); do curl -sf "http://${HOSTS[k]}/api/tags" >/dev/null && break; sleep 1; done
  for _ in $(seq 60); do grep -q 'inference compute' "${OLOGS[k]}" && break; sleep 1; done
  grep -q 'inference compute.*library=CUDA' "${OLOGS[k]}" || nocuda "${GPUS[k]}"
done
export OLLAMA_HOST=${HOSTS[0]} AKI_OLLAMA_HOST=http://${HOSTS[0]} AKI_ASKER_HOST=http://${HOSTS[-1]}
ok_bus=$(nvidia-smi --query-gpu=pci.bus_id --format=csv,noheader -i "$CUDA_VISIBLE_DEVICES" | tr '\n' ' ')
TASK_PID=$$
( while kill -0 "${OLLAMA_PIDS[@]}" 2>/dev/null; do  # watchdog: a runner on an unassigned GPU fails the task at once
    kids=" $(for p in "${OLLAMA_PIDS[@]}"; do pgrep -P "$p"; done | tr '\n' ' ') "
    nvidia-smi --query-compute-apps=pid,gpu_bus_id --format=csv,noheader | while IFS=', ' read -r pid bus; do
      [[ $kids == *" $pid "* && $ok_bus != *"$bus"* ]] && { echo "runner $pid on unassigned GPU $bus" >&2
        kill "${OLLAMA_PIDS[@]}" "$TASK_PID"; exit 5; }; done
    sleep 15; done ) &
pinned() { aki aki.eval.pins digests "$@" >/dev/null || { echo "Ollama digests differ from pins at $1" >&2; exit 3; }; }
if [ ${#GPUS[@]} -gt 1 ] && [ $# -gt 1 ]; then pinned "$AKI_OLLAMA_HOST" "$1"; pinned "$AKI_ASKER_HOST" "$2"
else pinned "$AKI_OLLAMA_HOST" "$@"; fi
"$OLLAMA_BIN" --version >&2
