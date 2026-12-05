# Sourced by GPU tasks: one private Ollama per task on a unique port, digests asserted against canonical.yaml before use.
OLLAMA_BIN=$(command -v ollama) || { echo "no ollama on PATH or in $BASE/bin (A5)" >&2; exit 2; }
export OLLAMA_HOST=127.0.0.1:$((20000 + JOB_ID % 20000 + ${SGE_TASK_ID:-0} % 1000))
export AKI_OLLAMA_HOST=http://$OLLAMA_HOST
"$OLLAMA_BIN" serve > "$RUN_LOG/ollama-$JOB_ID-${SGE_TASK_ID:-0}.log" 2>&1 &
OLLAMA_PID=$!
trap 'kill $OLLAMA_PID 2>/dev/null' EXIT
for _ in $(seq 120); do curl -sf "$AKI_OLLAMA_HOST/api/tags" >/dev/null && break; sleep 1; done
aki aki.eval.pins digests "$AKI_OLLAMA_HOST" "$@" >/dev/null || { echo "Ollama digests differ from pins" >&2; exit 3; }
{ nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; "$OLLAMA_BIN" --version; } >&2
