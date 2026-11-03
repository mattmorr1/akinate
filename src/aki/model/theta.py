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


def calibrate(wd: pl.DataFrame, llm: pl.DataFrame, holdout: float, rng: np.random.Generator, raw: list[float]
              ) -> tuple[F64, dict[str, Any]]:
    """c[a] = P(Wikidata true | LLM said a), add-one smoothed, fit on a random split of overlap cells; the rest
    scores calibrated vs raw map vs base rate."""
    j = llm.join(wd.select("entity_id", "question_key", (pl.col("answer") == YES).alias("z")),
                 on=["entity_id", "question_key"])
    a, z = j["answer"].to_numpy().astype(np.intp), j["z"].to_numpy().astype(np.float64)
    test = rng.random(len(a)) < holdout
    n_tr = np.bincount(a[~test], minlength=5).astype(np.float64)
    c = (np.bincount(a[~test], weights=z[~test], minlength=5) + 1) / (n_tr + 2)
    base = float(z[~test].mean())
    n_te = np.bincount(a[test], minlength=5)
    obs = np.bincount(a[test], weights=z[test], minlength=5) / np.maximum(n_te, 1)
    return c, {
        "n_overlap": len(a), "n_train": int((~test).sum()), "n_test": int(test.sum()),
        "logloss": {"calibrated": logloss(c[a[test]], z[test]), "raw_map": logloss(np.asarray(raw)[a[test]], z[test]),
                    "base_rate": logloss(np.full(int(test.sum()), base), z[test])},
        "reliability": [{"answer": k, "n_train": int(n_tr[k]), "c": float(c[k]), "n_test": int(n_te[k]),
                         "observed_test": float(obs[k]), "raw_map": raw[k]} for k in range(5)],
        "joined": j,
    }


def applicable(ents: pl.DataFrame, qs: pl.DataFrame) -> npt.NDArray[np.bool_]:
    cats = ents["category"].to_numpy()
    return np.stack([np.isin(cats, app) for app in qs["applies_to"].to_list()], axis=1)


def assemble(ents: pl.DataFrame, qs: pl.DataFrame, wd: pl.DataFrame, llm: pl.DataFrame, c: npt.ArrayLike,
             cfg: dict[str, Any]) -> npt.NDArray[np.float32]:
    """First rule wins (02 §2): Wikidata yes/no, then c[LLM answer], then theta_na, else unlabeled."""
    theta = np.where(applicable(ents, qs), float(cfg["unlabeled"]), float(cfg["na"])).astype(np.float32)
    col = dict(zip(qs["question_key"], qs["question_id"], strict=True))

    def idx(d: pl.DataFrame) -> tuple[npt.NDArray[np.int32], npt.NDArray[np.int64]]:
        return d["entity_id"].to_numpy(), d["question_key"].replace_strict(col, return_dtype=pl.Int64).to_numpy()

    theta[idx(llm)] = np.asarray(c, np.float32)[llm["answer"].to_numpy()]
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
        f"Overlap cells: {rep['n_overlap']} ({rep['n_train']} fit, {rep['n_test']} held out). "
        "`c[a]` = P(Wikidata true | LLM answered a), add-one smoothed. Answer codes: 0 yes, 1 probably, 2 unknown, "
        "3 probably not, 4 no.",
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
    c, rep = calibrate(wd, llm, tc["holdout_frac"], np.random.default_rng(cfg["seed"]), tc["raw_map"])
    theta = assemble(ents, qs, wd, llm, c, tc)
    prov = {"config_hash": config.config_hash(cfg, tmpl), "git_sha": config.git_sha()}
    schema.write(wd, corpus / "labels_wikidata.parquet", schema.LABELS, **prov)
    np.save(corpus / "theta.npy", theta)
    np.save(corpus / "calibration_c.npy", c)
    out = config.ROOT / "reports/calibration.md"
    out.write_text(report(rep, wd, theta, qs, ents, {**prov, "llm": llm["source"][0], "corpus": cfg["corpus_dir"]}))
    print(f"theta {theta.shape} -> {corpus / 'theta.npy'}; c = {np.round(c, 3).tolist()}; {rep['logloss']}")


if __name__ == "__main__":
    main()
