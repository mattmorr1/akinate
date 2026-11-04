"""Theta table (L-03, planning/02 §2): Wikidata labels, LLM calibration against them, and theta.npy assembly.

Open world: absence of a claim never yields a Wikidata 'no'. `wikidata_absent` rows feed calibration only.
"""

from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import polars as pl

from aki import config
from aki.data import closure, schema

ALIVE_BORN_AFTER = 1910  # 01 §6.3: no P570 and born after this -> alive; earlier -> unknown
YES, NO = 0, 4
type F64 = npt.NDArray[np.float64]


def _derived(f: pl.DataFrame) -> dict[str, pl.DataFrame]:
    """template_id -> (entity_id, yes) for derived booleans; entities without a decidable fact are absent."""
    life = (f.filter(pl.col("pid").is_in(["P569", "P570"])).group_by("entity_id")
            .agg(died=(pl.col("pid") == "P570").any(), born=pl.col("value_num").filter(pl.col("pid") == "P569").max()))
    return {
        "alive": life.filter(pl.col("died") | (pl.col("born") > ALIVE_BORN_AFTER))
                     .select("entity_id", (~pl.col("died")).alias("yes")),
        "capital_city": f.filter(pl.col("pid") == "P1376").select("entity_id").unique().with_columns(yes=pl.lit(True)),
        "northern_hemisphere": f.filter(pl.col("pid") == "P625_lat").group_by("entity_id")
                                .agg((pl.col("value_num").median() > 0).alias("yes")),
    }


def wikidata_labels(ents: pl.DataFrame, facts: pl.DataFrame, qs: pl.DataFrame, templates: list[dict[str, Any]]
                    ) -> pl.DataFrame:
    """Labels on applicable cells: categorical match -> yes (other values only -> wikidata_absent no), numeric vs
    threshold, derived booleans per 01 §6.3. `facts` should already be class-closed (closure.expand)."""
    cells = (qs.explode("applies_to").join(ents.select("entity_id", "category"), left_on="applies_to",
                                           right_on="category")
             .select("entity_id", "question_key", "template_id", "kind", "pid", "value_qid", "threshold"))
    items = facts.filter(pl.col("value_qid").is_not_null()).select("entity_id", "pid", "value_qid").unique()
    cat = (cells.filter(pl.col("kind") == "categorical")
           .join(items.select("entity_id", "pid").unique(), on=["entity_id", "pid"])
           .join(items.with_columns(hit=pl.lit(True)), on=["entity_id", "pid", "value_qid"], how="left")
           .select("entity_id", "question_key", pl.col("hit").fill_null(False).alias("yes")))
    below = {t["id"] for t in templates if t.get("yes_if") == "below"}
    vals = (facts.filter(pl.col("value_num").is_not_null()).group_by("entity_id", "pid")
            .agg(pl.col("value_num").median()))
    num = (cells.filter(pl.col("kind") == "numeric").join(vals, on=["entity_id", "pid"])
           .select("entity_id", "question_key", pl.when(pl.col("template_id").is_in(list(below)))
                   .then(pl.col("value_num") < pl.col("threshold")).otherwise(pl.col("value_num") > pl.col("threshold"))
                   .alias("yes")))
    derived = _derived(facts)
    boo = [cells.filter(pl.col("template_id") == t).join(d, on="entity_id").select("entity_id", "question_key", "yes")
           for t, d in derived.items()]
    out = pl.concat([
        cat.with_columns(source=pl.when("yes").then(pl.lit("wikidata")).otherwise(pl.lit("wikidata_absent"))),
        *(d.with_columns(source=pl.lit("wikidata")) for d in [num, *boo]),
    ])
    return out.select("entity_id", "question_key", "source",
                      pl.when("yes").then(YES).otherwise(NO).cast(pl.Int8).alias("answer")).sort("entity_id",
                                                                                                  "question_key")


def logloss(p: F64, z: F64) -> float:
    return float(-np.mean(z * np.log(p) + (1 - z) * np.log(1 - p)))


RULES = {"pooled": None, "per_source": None, "per_kind": "kind", "raw": None}  # rule -> column c is grouped by


def calibrate(wd: pl.DataFrame, llm: pl.DataFrame, qs: pl.DataFrame, holdout: float, rng: np.random.Generator,
              raw: list[float], rule: str) -> tuple[F64, dict[str, Any]]:
    """c[q, a] = P(Wikidata true | LLM said a) per question, add-one smoothed per group, fit on a random split of
    overlap cells (same split for every rule). Non-pooled rules map manual questions (no Wikidata) through raw;
    rule raw maps every LLM answer through raw (the fit is still reported)."""
    by = RULES[rule]
    j = (llm.join(wd.select("entity_id", "question_key", (pl.col("answer") == YES).alias("z")),
                  on=["entity_id", "question_key"])
         .join(qs.select("question_key", (pl.col(by) if by else pl.lit("all")).alias("group")), on="question_key"))
    a, z, grp = j["answer"].to_numpy().astype(np.intp), j["z"].to_numpy().astype(np.float64), j["group"].to_numpy()
    test = rng.random(len(a)) < holdout
    fit = {k: (np.bincount(a[~test & m], weights=z[~test & m], minlength=5) + 1)
              / (np.bincount(a[~test & m], minlength=5) + 2) for k in sorted(set(grp)) if (m := grp == k).any()}
    qgrp = qs[by].to_list() if by else ["all"] * qs.height
    manual_raw = rule != "pooled"
    c = np.array([raw if rule == "raw" or (manual_raw and s == "manual") else fit[k]
                  for k, s in zip(qgrp, qs["source"], strict=True)])
    row = dict(zip(qs["question_key"], range(qs.height), strict=True))  # c rows follow qs order
    pred = c[j["question_key"].replace_strict(row, return_dtype=pl.Int64).to_numpy(), a]
    base = float(z[~test].mean())
    rel = [{"group": k, "answer": x, "n_train": int(((grp == k) & ~test & (a == x)).sum()), "c": float(fit[k][x]),
            "n_test": int(((grp == k) & test & (a == x)).sum()),
            "observed_test": float(z[(grp == k) & test & (a == x)].mean()) if ((grp == k) & test & (a == x)).any()
            else float("nan"), "raw_map": raw[x]} for k in fit for x in range(5)]
    return c, {
        "rule": rule, "n_overlap": len(a), "n_train": int((~test).sum()), "n_test": int(test.sum()),
        "n_manual_raw": int((qs["source"] == "manual").sum()) if manual_raw else 0,
        "logloss": {"calibrated": logloss(pred[test], z[test]), "raw_map": logloss(np.asarray(raw)[a[test]], z[test]),
                    "base_rate": logloss(np.full(int(test.sum()), base), z[test])},
        "reliability": rel, "joined": j,
    }


def applicable(ents: pl.DataFrame, qs: pl.DataFrame) -> npt.NDArray[np.bool_]:
    cats = ents["category"].to_numpy()
    return np.stack([np.isin(cats, app) for app in qs["applies_to"].to_list()], axis=1)


def assemble(ents: pl.DataFrame, qs: pl.DataFrame, wd: pl.DataFrame, llm: pl.DataFrame, c: npt.ArrayLike,
             cfg: dict[str, Any]) -> npt.NDArray[np.float32]:
    """First rule wins (02 §2): Wikidata yes/no, then c[question, LLM answer] (c is [5] or [M, 5]), then theta_na,
    else unlabeled."""
    theta = np.where(applicable(ents, qs), float(cfg["unlabeled"]), float(cfg["na"])).astype(np.float32)
    col = dict(zip(qs["question_key"], qs["question_id"], strict=True))

    def idx(d: pl.DataFrame) -> tuple[npt.NDArray[np.int32], npt.NDArray[np.int64]]:
        return d["entity_id"].to_numpy(), d["question_key"].replace_strict(col, return_dtype=pl.Int64).to_numpy()

    e, q = idx(llm)
    theta[e, q] = np.broadcast_to(np.asarray(c, np.float32), (qs.height, 5))[q, llm["answer"].to_numpy()]
    hard = wd.filter(pl.col("source") == "wikidata")
    theta[idx(hard)] = np.where(hard["answer"].to_numpy() == YES, cfg["wd_yes"], cfg["wd_no"])
    return theta


def _md(rows: list[dict[str, Any]]) -> str:
    def fmt(v: object) -> str:
        return f"{v:.3f}" if isinstance(v, float) else str(v)

    return "\n".join(["| " + " | ".join(rows[0]) + " |", "|" + "---|" * len(rows[0])]
                     + ["| " + " | ".join(fmt(v) for v in r.values()) + " |" for r in rows])


def report(rep: dict[str, Any], wd: pl.DataFrame, theta: npt.NDArray[np.float32], qs: pl.DataFrame,
           ents: pl.DataFrame, prov: dict[str, str]) -> str:
    j: pl.DataFrame = rep["joined"].join(qs.select("question_key", "kind"), on="question_key").join(
        ents.select("entity_id", "category"), on="entity_id")
    agree = pl.when(pl.col("z")).then(pl.col("answer") <= 1).otherwise(pl.col("answer") >= 3)

    def by(k: str) -> str:
        return _md(j.group_by(k).agg(pl.len().alias("n"), agree.mean().alias("agreement"),
                                     pl.col("z").mean().alias("frac_true")).sort(k).to_dicts())

    src = wd.group_by("source").len().sort("source").to_dicts()
    return "\n\n".join([
        "# LLM calibration against Wikidata", "Generated by `make theta`. Do not edit by hand.",
        "\n".join(f"- **{k}**: `{v}`" for k, v in prov.items()),
        f"Rule `{rep['rule']}`. Overlap cells: {rep['n_overlap']} ({rep['n_train']} fit, {rep['n_test']} held out); "
        f"{rep['n_manual_raw']} manual questions use the raw map. `c[a]` = P(Wikidata true | LLM answered a) per "
        "group, add-one smoothed. Answer codes: 0 yes, 1 probably, 2 unknown, 3 probably not, 4 no.",
        "## Held-out log-loss (lower is better)", _md([{k: round(v, 4) for k, v in rep["logloss"].items()}]),
        "## Reliability", _md(rep["reliability"]),
        "## Agreement by question kind", by("kind"), "## Agreement by category", by("category"),
        "## Wikidata labels by source", _md(src),
        f"## Theta coverage\n{theta.shape[0]} entities x {theta.shape[1]} questions; mean theta {theta.mean():.3f}.",
    ]) + "\n"


def load(corpus: Path) -> tuple[pl.DataFrame, pl.DataFrame, npt.NDArray[np.float64]]:
    """(entities, questions, theta as float64) for the engine; float64 so EIG mat-vecs don't upcast every turn."""
    return (pl.read_parquet(corpus / "entities.parquet"), pl.read_parquet(corpus / "questions.parquet"),
            np.load(corpus / "theta.npy").astype(np.float64))


def main() -> None:
    cfg, tmpl = config.load("model.yaml"), config.load("templates.yaml")
    corpus = config.ROOT / cfg["corpus_dir"]
    ents, qs, facts = (pl.read_parquet(corpus / f"{n}.parquet") for n in ("entities", "questions", "facts"))
    if (anc_path := corpus / "class_ancestors.parquet").exists():
        facts = closure.expand(facts, pl.read_parquet(anc_path))
    llm = pl.read_parquet(corpus / "labels_llm.parquet")
    wd = wikidata_labels(ents, facts, qs, tmpl)
    tc = cfg["theta"]
    c, rep = calibrate(wd, llm, qs, tc["holdout_frac"], np.random.default_rng(cfg["seed"]), tc["raw_map"], tc["rule"])
    theta = assemble(ents, qs, wd, llm, c, tc)
    prov = {"config_hash": config.config_hash(cfg, tmpl), "git_sha": config.git_sha()}
    schema.write(wd, corpus / "labels_wikidata.parquet", schema.LABELS, **prov)
    np.save(corpus / "theta.npy", theta)
    np.save(corpus / "calibration_c.npy", c)
    out = config.ROOT / "reports/calibration.md"
    out.write_text(report(rep, wd, theta, qs, ents, {**prov, "llm": llm["source"][0], "corpus": cfg["corpus_dir"]}))
    print(f"theta {theta.shape} rule={tc['rule']} -> {corpus / 'theta.npy'}; {rep['logloss']}")


if __name__ == "__main__":
    main()
