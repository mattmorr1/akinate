export UV_CACHE_DIR ?= $(TMPDIR)/uv-cache
.PHONY: pilot corpus label label-b adjudicate theta stack audit articles player mine eval compare guesser infra bundle serve upload \
	deploy test lint sast

pilot:  ## planning/01 §8 pilot corpus -> data/processed/pilot/, reports/pilot_data_card.md
	uv run python -m aki.data.pilot

corpus:  ## 01 §3 full corpus -> data/processed/full/, reports/data_card.md
	uv run python -m aki.data.corpus

label:  ## 02 §1 LLM labels (Ollama on matt-pc via `ssh -N -L 11435:127.0.0.1:11434 matt-pc`)
	uv run python -m aki.labeling.runner llm

label-b:  ## simulator LLM (02 §5)
	uv run python -m aki.labeling.runner llm_b

stack:  ## supervised theta candidates: cross-validated log-loss on gold cells -> reports/stack.md
	uv run python -m aki.model.stack

adjudicate:  ## blind judge CSV (configs/labeling.yaml adjudicate) -> labels_claude.parquet, a theta annotator
	uv run python -m aki.labeling.adjudicate

theta:  ## 02 §2 calibration + theta.npy, reports/calibration.md
	uv run python -m aki.model.theta

audit:  ## offline label audit (no LLM/network) -> reports/label_audit.md, data/interim/audit/questions.parquet
	uv run python -m aki.labeling.audit

articles:  ## E-04 enwiki article text per entity -> data/raw/wikipedia/ (player sim source; free, cached)
	uv run python -m aki.data.wikipedia

player:  ## E-04 dense player answers (Ollama on matt-pc, hours) -> labels_player.parquet; `sim: player` evals need it
	uv run python -m aki.eval.player $(PLAYER)

mine:  ## question mining: LLM proposals for look-alike clusters, ranked by in-cluster EIG -> data/interim/mine/
	uv run python -m aki.labeling.mine

eval:  ## 02 §5 simulated players, reports/eval.md; SLUG=x -> train/runs/<date>-eval-<corpus>-x/; STUDY=configs/studies/y.yaml
	uv run python -m aki.eval.run $(SLUG) $(if $(STUDY),--study $(STUDY))

compare:  ## paired B - A on two eval runs' traces (same targets and noise keys): A=run_dir B=run_dir
	uv run python -m aki.eval.stats $(A) $(B)

guesser:  ## E-05 LLM guesser vs the player sim: MODE=bank|free -> train/runs/<date>-guesser-<mode>/
	uv run python -m aki.eval.guesser $(MODE)

VERSION ?= v6
RUN ?= train/runs/2026-11-15-eval-full-tmax30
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

bundle:  ## A-02 frozen serving bundle -> data/bundles/$(VERSION)/ (theta + tuned knobs of $(RUN))
	uv run python -m aki.app.bundle $(VERSION) $(RUN)

serve:  ## A-02 local server on :8080, games -> data/games/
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
