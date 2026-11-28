"""Offline audit of a frozen eval configuration; writes diagnostics, never model artifacts.

Run from the repo root: .venv/bin/python experiments/2026-11-15-capability-audit.py
Outputs: data/interim/capability_audit/{summary.json,entities.csv} (gitignored).
The alternatives are sensitivity checks on the existing test set, not a new validation set.
Runs against the eval API of commit 054bdec; keyed noise (2026-11-25) changed run() and the answer signature.
"""

import hashlib
import json
from dataclasses import replace

import numpy as np
import polars as pl
import yaml

from aki import config
from aki.data.schema import CATEGORIES, category_codes, split
from aki.eval.run import run, targets
from aki.model import engine as en
from aki.model.prior import log_prior
from aki.model.theta import applicable, assemble, fit_reliability, matrix


def main() -> None:
    root = config.ROOT
    source = root / "train/runs/2026-11-15-eval-full-claude-prune"
    saved = yaml.safe_load((source / "config.yaml").read_text())
    m, ec, tuned = saved["model"], saved["eval"], saved["tuned"]
    corpus, tc = root / m["corpus_dir"], m["theta"]
    ents, qs = (pl.read_parquet(corpus / f"{n}.parquet") for n in ("entities", "questions"))
    full = np.load(corpus / "theta.npy").astype(np.float64)
    digest = hashlib.sha256(full.astype(np.float32).tobytes()).hexdigest()
    if digest != saved["provenance"]["theta_sha256"]:
        raise ValueError("theta changed since the audited run; select its matching saved artifacts first")
    wd = pl.read_parquet(corpus / "labels_wikidata.parquet")
    labs = [pl.read_parquet(corpus / f"labels_{s}.parquet") for s in tc["sources"]]
    article = matrix(pl.read_parquet(corpus / "labels_player.parquet"), qs, ents.height)
    numeric = matrix(wd.filter(pl.col("source") == "wikidata").join(
        qs.filter(pl.col("kind") == "numeric"), on="question_key", how="semi"), qs, ents.height)
    fallback = np.where(applicable(ents, qs), 2, 4)
    article = np.where(article >= 0, article, fallback)
    hybrid = np.where(numeric >= 0, numeric, article)
    C = en.emission(m["emission"]["C"], m["emission"]["floor"])
    cfg = replace(en.EngineConfig.from_dict(m["engine"]), tau_guess=tuned["tau_guess"])
    never = en.excluded(qs["question_key"].to_list(), m["exclude_questions"])
    cat, sl = category_codes(ents), ents["sitelinks"].to_numpy().astype(np.float64)
    lp = log_prior(sl, tuned["gamma"], m["prior"]["epsilon"])
    tune, test = split(ents, ec["tune_frac"], np.random.default_rng(ec["seed"]))
    extra = np.where(qs["kind"].to_numpy() == "numeric", 0.1, 0.0)

    def answer(A, slip):
        def one(rng, t, j, rho):
            return int(rng.integers(5)) if rng.random() < rho + slip[j] else int(A[t, j])
        return one

    # Verify that the custom setup reproduces the archived headline before comparing alternatives.
    tg = targets(test, sl, ec["gamma_sim"], ec["n_games"], ec["seed"], True)
    reproduced, _ = run(tg, full, en.h_theta(full, C), C, lp, cfg, answer(hybrid, extra), 0.0,
                        ec["seed"], cat, ec["p_cat_sim"], never=never)
    archived = json.loads((source / "metrics.json").read_text())
    expected = next(x["success"] for x in archived["test"]
                    if x["system"] == "Full" and x["targets"] == "popularity" and x["rho"] == 0)
    assert float(reproduced.mean()) == expected

    raw = assemble(ents, qs, wd, labs, tc["raw_map"], tc).astype(np.float64)
    rc = tc["reliability"]
    rel = fit_reliability(ents, qs, corpus, tc["sources"],
                          {**rc, "annotators": [x for x in rc["annotators"] if x != "llm_b"]}, ec)
    dedup = assemble(ents, qs, wd, labs, tc["raw_map"], tc, rel).astype(np.float64)
    variants = [
        ("full_hybrid_numeric_slip", full, hybrid, extra, 0.0),
        ("full_hybrid_no_numeric_slip", full, hybrid, np.zeros(qs.height), 0.0),
        ("full_article_only", full, article, np.zeros(qs.height), 0.0),
        ("raw_hybrid_numeric_slip", raw, hybrid, extra, 0.0),
        ("dedup_hybrid_numeric_slip", dedup, hybrid, extra, 0.0),
        ("full_hybrid_numeric_and_global_slip", full, hybrid, extra, 0.1),
    ]
    summary = {"source_run": str(source.relative_to(root)), "theta_sha256": digest,
               "replicates": 5, "test_entities": len(test), "tuning_entities": len(tune),
               "reproduced_archived_success": float(reproduced.mean()), "variants": {}}
    rows = []
    for name, T, A, slip, rho in variants:
        H, results = en.h_theta(T, C), []
        for rep in range(5):
            results.append(run(test, T, H, C, lp, cfg, answer(A, slip), rho, 41000 + rep,
                               cat, ec["p_cat_sim"], never=never))
        ok, turns = (np.stack([r[k] for r in results]) for k in (0, 1))
        rates = ok.mean(0)
        stats = {"success": float(ok.mean()), "mean_questions_all": float(turns.mean()),
                 "mean_questions_success": float(turns[ok].mean()),
                 "zero_of_five": int((rates == 0).sum()), "five_of_five": int((rates == 1).sum()),
                 "by_category": {c: float(ok[:, cat[test] == k].mean()) for k, c in enumerate(CATEGORIES)}}
        summary["variants"][name] = stats
        for i, entity_id in enumerate(test):
            e = ents.row(int(entity_id), named=True)
            rows.append({"variant": name, "entity_id": int(entity_id), "label": e["label"],
                         "qid": e["qid"], "category": e["category"], "wins": int(ok[:, i].sum()),
                         "games": 5, "mean_questions": float(turns[:, i].mean())})
        print(name, json.dumps(stats), flush=True)

    # Same binary fingerprint is a triage signal; equal soft rows are the stronger identifiability problem.
    fingerprints = {}
    for k, c in enumerate(CATEGORIES):
        ids = np.flatnonzero(cat == k)
        fingerprints[c] = {}
        for label, T in (("binary", full[:, ~never] > 0.5), ("exact_soft", full[:, ~never])):
            _, inverse, counts = np.unique(T[ids], axis=0, return_inverse=True, return_counts=True)
            fingerprints[c][label] = [ents[ids[inverse == g]]["label"].to_list()
                                      for g in np.flatnonzero(counts > 1)]
    summary["fingerprints"] = fingerprints
    summary["files_sha256"] = {f.name: hashlib.sha256(f.read_bytes()).hexdigest()
                               for f in [corpus / "entities.parquet", corpus / "questions.parquet",
                                         corpus / "labels_wikidata.parquet", corpus / "labels_player.parquet",
                                         *(corpus / f"labels_{s}.parquet" for s in tc["sources"]),
                                         corpus / "labels_llm_b.parquet"]}
    out = root / "data/interim/capability_audit"
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    pl.DataFrame(rows).write_csv(out / "entities.csv")
    print(f"Diagnostics -> {out}")


if __name__ == "__main__":
    main()
