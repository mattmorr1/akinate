#!/bin/bash
# Laptop side (make scc-stage): ship the tag as a git bundle, sync the env, push pinned inputs and Ollama blobs (matt-pc
# -> bu via this machine); PULL models (unpinned) are fetched on the login node. Needs an open `ssh bu` master.
# SCC_DIR=x: a second checkout beside akinate/ sharing its data (links), so a running job's pending tasks keep their code.
set -euo pipefail
: "${SCC_PROJECT:?set SCC_PROJECT}" "${TAG:?set TAG (e.g. paper-eval-v1)}"
BASE=/projectnb/$SCC_PROJECT/students/${SCC_USER:-mattmorr} DIR=${SCC_DIR:-akinate} MODELS=${MODELS:-qwen3:8b granite3.3:8b} PULL=${PULL:-qwen3:32b}
git bundle create - "$TAG" --tags | ssh bu "mkdir -p $BASE/ollama/models $BASE/runs $BASE/logs && cat > $BASE/akinate.bundle"
ssh bu "set -e; cd $BASE; export PATH=$BASE/bin:\$HOME/.local/bin:\$PATH
  command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
  command -v ollama >/dev/null || curl -fsSL https://ollama.com/download/ollama-linux-amd64.tar.zst | zstd -dc | tar x -C $BASE
  [ -d $DIR ] || git clone -q akinate.bundle $DIR
  cd $DIR && git fetch -qf ../akinate.bundle "refs/tags/*:refs/tags/*" && git checkout -qf $TAG && UV_CACHE_DIR=$BASE/uv-cache uv sync --frozen -q"
if [ "$DIR" != akinate ]; then  # inputs and blobs are already staged: link them, verified by the pins job
  ssh bu "cd $BASE/$DIR && for d in processed bundles raw interim; do ln -sfn $BASE/akinate/data/\$d data/\$d; done
    git rev-parse --short HEAD && ls -l data"; exit 0; fi
rsync -az --timeout=120 --checksum --relative data/processed/full data/bundles/v4 data/bundles/v6 data/raw/wikipedia \
  data/interim/llm "bu:$BASE/akinate/"  # openrsync (macOS) ignores the ./ anchor: paths keep data/
files=$(ssh matt-pc "cd /mnt/c/Users/*/.ollama/models && python3 -c '
import json, sys
for m in sys.argv[1:]:
    n, t = m.split(\":\"); p = f\"manifests/registry.ollama.ai/library/{n}/{t}\"; print(p)
    j = json.load(open(p)); print(*(\"blobs/\" + l[\"digest\"].replace(\":\", \"-\") for l in [j[\"config\"], *j[\"layers\"]]))
' $MODELS")
src=$(ssh matt-pc 'echo /mnt/c/Users/*/.ollama/models') cache=${OLLAMA_CACHE:-$HOME/.cache/aki-ollama}
echo $files | tr ' ' '\n' > "${TMPDIR:-/tmp}/aki-ollama-files"  # two resumable hops: matt-pc drops long streams
rsync -a --partial --timeout=120 --files-from="${TMPDIR:-/tmp}/aki-ollama-files" "matt-pc:$src/" "$cache/"
rsync -a --partial --timeout=120 --files-from="${TMPDIR:-/tmp}/aki-ollama-files" "$cache/" "bu:$BASE/ollama/models/"
[ -z "$PULL" ] || ssh bu "export OLLAMA_MODELS=$BASE/ollama/models OLLAMA_HOST=127.0.0.1:\$((30000 + RANDOM % 9000))
  $BASE/bin/ollama serve >/dev/null 2>&1 & p=\$!; sleep 5; for m in $PULL; do $BASE/bin/ollama pull \$m; done; kill \$p"
ssh bu "cd $BASE/akinate && git rev-parse --short HEAD && du -sh $BASE/ollama/models data"
