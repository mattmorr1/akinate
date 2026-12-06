# Sourced by GPU tasks: one private Ollama per task on a unique port, digests asserted against canonical.yaml before use.
OLLAMA_BIN=$(command -v ollama) || { echo "no ollama on PATH or in $BASE/bin (A5)" >&2; exit 2; }
export OLLAMA_HOST=127.0.0.1:$((20000 + JOB_ID % 20000 + ${SGE_TASK_ID:-0} % 1000))
export AKI_OLLAMA_HOST=http://$OLLAMA_HOST
# SCC GPUs are Exclusive_Process: a second CUDA probe zeroes the device, and Vulkan then offers the unassigned GPUs (the
# reaper kills those). One CUDA library = one probe; no Vulkan/ROCm; one model (one runner context) per GPU.
[ -n "${CUDA_VISIBLE_DEVICES:-}" ] || { echo "no CUDA_VISIBLE_DEVICES: SGE assigned no GPU" >&2; exit 4; }
export CUDA_DEVICE_ORDER=PCI_BUS_ID OLLAMA_VULKAN=0 GGML_VK_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= HIP_VISIBLE_DEVICES=
export OLLAMA_LLM_LIBRARY=cuda_v12 OLLAMA_SCHED_SPREAD=0
echo "$(hostname) CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES" >&2
nvidia-smi --query-gpu=index,pci.bus_id,name,memory.total --format=csv,noheader -i "$CUDA_VISIBLE_DEVICES" >&2
"$OLLAMA_BIN" serve > "$RUN_LOG/ollama-$JOB_ID-${SGE_TASK_ID:-0}.log" 2>&1 &
OLLAMA_PID=$!
trap 'kill $OLLAMA_PID 2>/dev/null' EXIT
ok_bus=$(nvidia-smi --query-gpu=pci.bus_id --format=csv,noheader -i "$CUDA_VISIBLE_DEVICES" | tr '\n' ' ')
TASK_PID=$$
( while kill -0 "$OLLAMA_PID" 2>/dev/null; do  # watchdog: a runner on an unassigned GPU fails the task at once
    kids=" $(pgrep -P "$OLLAMA_PID" | tr '\n' ' ') "
    nvidia-smi --query-compute-apps=pid,gpu_bus_id --format=csv,noheader | while IFS=', ' read -r pid bus; do
      [[ $kids == *" $pid "* && $ok_bus != *"$bus"* ]] && { echo "runner $pid on unassigned GPU $bus" >&2
        kill "$OLLAMA_PID" "$TASK_PID"; exit 5; }; done
    sleep 15; done ) &
for _ in $(seq 120); do curl -sf "$AKI_OLLAMA_HOST/api/tags" >/dev/null && break; sleep 1; done
olog=$RUN_LOG/ollama-$JOB_ID-${SGE_TASK_ID:-0}.log
for _ in $(seq 60); do grep -q 'inference compute' "$olog" && break; sleep 1; done
nocuda() {  # an exclusive GPU already held by another context: SGE exit 99 requeues (another node), 3 tries then fail
  nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv -i "$CUDA_VISIBLE_DEVICES" >&2
  tries=$(( $(cat "$RUN_LOG/retry-$JOB_ID-${SGE_TASK_ID:-0}" 2>/dev/null || echo 0) + 1 ))
  echo "$tries" > "$RUN_LOG/retry-$JOB_ID-${SGE_TASK_ID:-0}"
  echo "Ollama found no CUDA device on $(hostname) (would run on CPU), try $tries/3" >&2; exit $((tries < 3 ? 99 : 6)); }
grep -q 'inference compute.*library=CUDA' "$olog" || nocuda
aki aki.eval.pins digests "$AKI_OLLAMA_HOST" "$@" >/dev/null || { echo "Ollama digests differ from pins" >&2; exit 3; }
{ nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; "$OLLAMA_BIN" --version; } >&2
