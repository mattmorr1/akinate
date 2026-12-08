export UV_CACHE_DIR ?= $(TMPDIR)/uv-cache
.PHONY: data pilot corpus label label-b adjudicate theta stack audit articles player mine eval compare guesser infra bundle serve upload \
	deploy test lint sast pins paper-eval paper-reduce paper-plots scc-stage scc-submit scc-pull

DATA_URL ?= https://github.com/mattmorr1/akinate/releases/download/data-v1
data:  ## release inputs (corpus, labels, theta, judge CSV, bundles v4/v6) -> data/, checksum-verified
	mkdir -p data && cd data && curl -fsSL -O $(DATA_URL)/akinate-data.tar.gz -O $(DATA_URL)/SHA256SUMS && \
	  shasum -a 256 -c SHA256SUMS && tar -xzf akinate-data.tar.gz -C .. && rm akinate-data.tar.gz SHA256SUMS

pilot:  ## pilot corpus -> data/processed/pilot/, reports/pilot_data_card.md
	uv run python -m aki.data.pilot

corpus:  ## full corpus -> data/processed/full/, reports/data_card.md
	uv run python -m aki.data.corpus

label:  ## LLM labels (Ollama on matt-pc via `ssh -N -L 11435:127.0.0.1:11434 matt-pc`)
	uv run python -m aki.labeling.runner llm

label-b:  ## simulator LLM
	uv run python -m aki.labeling.runner llm_b

stack:  ## supervised theta candidates: cross-validated log-loss on gold cells -> reports/stack.md
	uv run python -m aki.model.stack

adjudicate:  ## blind judge CSV (configs/labeling.yaml adjudicate) -> labels_claude.parquet, a theta annotator
	uv run python -m aki.labeling.adjudicate

theta:  ## calibration + theta.npy, reports/calibration.md
	uv run python -m aki.model.theta

audit:  ## offline label audit (no LLM/network) -> reports/label_audit.md, data/interim/audit/questions.parquet
	uv run python -m aki.labeling.audit

articles:  ## enwiki article text per entity -> data/raw/wikipedia/ (player sim source; free, cached)
	uv run python -m aki.data.wikipedia

player:  ## dense player answers (Ollama on matt-pc, hours) -> labels_player.parquet; `sim: player` evals need it
	uv run python -m aki.eval.player $(PLAYER)

mine:  ## question mining: LLM proposals for look-alike clusters, ranked by in-cluster EIG -> data/interim/mine/
	uv run python -m aki.labeling.mine

eval:  ## simulated players, reports/eval.md; SLUG=x -> train/runs/<date>-eval-<corpus>-x/; STUDY=configs/studies/y.yaml
	uv run python -m aki.eval.run $(SLUG) $(if $(STUDY),--study $(STUDY)) $(if $(REP),--rep $(REP))

compare:  ## paired B - A on two eval runs' traces (same targets and noise keys): A=run_dir B=run_dir
	uv run python -m aki.eval.stats $(A) $(B)

guesser:  ## LLM asker vs the engine on the player sim: MODE=bank|free|agree [ASKER=tag STUDY=... REP=r]
	uv run python -m aki.eval.guesser $(MODE) $(if $(STUDY),--study $(STUDY)) $(if $(ASKER),--asker $(ASKER)) \
	  $(if $(REP),--rep $(REP))

pins:  ## verify configs/canonical.yaml (corpus, theta, bundles, label digests); refuses a dirty tree
	uv run python -m aki.eval.pins verify

paper-eval:  ## CPU arms locally, sequentially (jobs/scc/studies.txt); SCC runs the same list as an array
	jobs/scc/expand.sh jobs/scc/studies.txt | while read -r s r; do \
	  uv run python -m aki.eval.run --no-report --study configs/studies/$$s.yaml $$([ $$r = 0 ] || echo --rep $$r) \
	  || exit 1; done

paper-reduce:  ## configs/paper.yaml claims from pooled runs -> paper/generated/{claims.json,macros.tex,diff.md}
	uv run python -m aki.eval.paper

paper-plots:  ## paper/figures/*.tex from the same pooled runs (AKI_RUN_DATE=<run date>)
	uv run python paper/figures/make_plots.py

SCC_PROJECT ?= ds340
SCC_BASE = /projectnb/$(SCC_PROJECT)/students/mattmorr
TAG ?= paper-eval-v1
scc-stage:  ## git bundle of TAG, inputs and Ollama blobs -> SCC (needs `ssh -fN bu` open; SCC_PROJECT=...)
	SCC_PROJECT=$(SCC_PROJECT) TAG=$(TAG) SCC_DIR=$(SCC_DIR) jobs/scc/stage.sh

SCC_DIR ?= akinate
scc-submit:  ## the paper DAG on SCC (ARGS=--dry-run; PILOT=1 pilot; SUPPL=1 suppl- arms; MISSING=1 gaps of AKI_RUN_DATE)
	ssh bu 'export SCC_PROJECT=$(SCC_PROJECT) GPU_MEM=$(GPU_MEM) PILOT=$(PILOT) SUPPL=$(SUPPL) MISSING=$(MISSING) ONLY=$(ONLY) AKI_RUN_DATE=$(AKI_RUN_DATE) \
	  REPO=$(SCC_BASE)/$(SCC_DIR); $(SCC_BASE)/$(SCC_DIR)/jobs/scc/submit.sh $(ARGS)'

scc-pull:  ## SCC run dirs -> train/runs/
	rsync -az bu:$(SCC_BASE)/runs/ train/runs/

VERSION ?= v6
RUN ?= train/runs/2026-11-29-eval-full-v5-cand
SERVICE ?= aki
COHORT ?= open
REGION ?= us-east1
PROJECT ?= mattmorr
BUCKET ?= $(PROJECT)-aki-bundles
SA = aki-run@$(PROJECT).iam.gserviceaccount.com

infra:  ## one-time GCP setup: APIs, Firestore, bundle bucket, least-privilege runtime service account
	gcloud services enable run.googleapis.com cloudbuild.googleapis.com artifactregistry.googleapis.com \
	  firestore.googleapis.com storage.googleapis.com --project $(PROJECT)
	gcloud firestore databases create --location $(REGION) --project $(PROJECT)
	gcloud storage buckets create gs://$(BUCKET) --location $(REGION) --uniform-bucket-level-access --project $(PROJECT)
	gcloud iam service-accounts create aki-run --display-name "akinate Cloud Run" --project $(PROJECT)
	gcloud projects add-iam-policy-binding $(PROJECT) --member serviceAccount:$(SA) --role roles/datastore.user \
	  --condition None
	gcloud storage buckets add-iam-policy-binding gs://$(BUCKET) --member serviceAccount:$(SA) \
	  --role roles/storage.objectViewer
	gcloud projects add-iam-policy-binding $(PROJECT) --condition None --role roles/run.builder --member \
	  serviceAccount:$$(gcloud projects describe $(PROJECT) --format='value(projectNumber)')-compute@developer.gserviceaccount.com

bundle:  ## frozen serving bundle -> data/bundles/$(VERSION)/ (theta + tuned knobs of $(RUN))
	uv run python -m aki.app.bundle $(VERSION) $(RUN)

serve:  ## local server on :8080, games -> data/games/
	AKI_BUNDLE=data/bundles/$(VERSION) uv run uvicorn --factory aki.app.server:from_env --port 8080 --reload

upload:  ## copy a bundle to gs://$(BUCKET)/$(VERSION)/
	gcloud storage cp -r data/bundles/$(VERSION) gs://$(BUCKET)/

deploy:  ## Cloud Run, scale-to-zero: make deploy VERSION=v1 [SERVICE=aki-study COHORT=study]
	gcloud run deploy $(SERVICE) --source . --region $(REGION) --project $(PROJECT) --quiet --allow-unauthenticated \
	  --execution-environment gen2 --service-account $(SA) --memory 1Gi --cpu-boost --min-instances 0 \
	  --max-instances 3 \
	  --add-volume name=bundles,type=cloud-storage,bucket=$(BUCKET),readonly=true \
	  --add-volume-mount volume=bundles,mount-path=/bundles \
	  --set-env-vars AKI_BUNDLE=/bundles/$(VERSION),AKI_COHORT=$(COHORT),AKI_FIRESTORE=games

test:  ## pytest
	uv run pytest -q

lint:  ## ruff + pyright --strict
	uv run ruff check src tests && uv run pyright

sast:  # dead code + semgrep rules, metrics off (no project data leaves the machine)
	uvx deadcode src && uvx semgrep scan --metrics=off --error --config p/python --config p/secrets \
		--config p/dockerfile src configs Dockerfile Makefile
