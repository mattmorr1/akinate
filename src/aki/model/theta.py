"""Theta table (L-03, planning/02 §2): Wikidata labels, LLM-vs-Wikidata calibration report, theta.npy assembly.
Open world: a missing claim never yields a Wikidata no; `wikidata_absent` rows feed calibration only."""

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import polars as pl

from aki import config
from aki.data import closure, schema
from aki.report import header, md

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


def wikidata_labels(ents: pl.DataFrame, facts: pl.DataFrame, qs: pl.DataFrame, templates: list[dict[str, Any]],
                    manual_map: dict[str, dict[str, list[str]]] | None = None) -> pl.DataFrame:
    """Labels on applicable cells: categorical match -> yes (other values only -> wikidata_absent no), numeric vs
    threshold, derived booleans per 01 §6.3, and positive-only manual_wikidata hits. `facts` should be class-closed."""
    cells = (qs.explode("applies_to").join(ents.select("entity_id", "category"), left_on="applies_to",
                                           right_on="category")
             .select("entity_id", "question_key", "template_id", "kind", "pid", "value_qid", "threshold"))
    items = facts.filter(pl.col("value_qid").is_not_null()).select("entity_id", "pid", "value_qid").unique()
    cat = (cells.filter(pl.col("kind") == "categorical")
           .join(items.select("entity_id", "pid").unique(), on=["entity_id", "pid"])
           .join(items.with_columns(hit=pl.lit(True)), on=["entity_id", "pid", "value_qid"], how="left")
           .select("entity_id", "question_key", "template_id", "pid", "value_qid", pl.col("hit").fill_null(False)
                   .alias("yes")))
    exclusive = [t["id"] for t in templates if t.get("absent_means_no")]  # single-valued pid: another value decides no
    # a broader or overlapping value (Americas) is not evidence against its parts: those cells stay unknown
    ov = [(str(t["pid"]), v, q) for t in templates
          for v, vs in dict[str, list[str]](t.get("overlaps") or {}).items() for q in vs]
    over = pl.DataFrame(ov, schema=dict.fromkeys(["pid", "have", "value_qid"], pl.String), orient="row")
    vague = items.join(over, left_on=["pid", "value_qid"], right_on=["pid", "have"]).select(
        "entity_id", "pid", pl.col("value_qid_right").alias("value_qid"), vague=pl.lit(True)).unique()
    cat = cat.join(vague, on=["entity_id", "pid", "value_qid"], how="left").filter(
        pl.col("yes") | pl.col("vague").is_null()).drop("pid", "value_qid", "vague")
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
    man_rules = [(k, p, q) for k, spec in (manual_map or {}).items() for p in spec["pids"] for q in spec["qids"]]
    man = ([items.join(pl.DataFrame(man_rules, schema=dict.fromkeys(["question_key", "pid", "value_qid"], pl.String),
                                    orient="row"), on=["pid", "value_qid"])
            .select("entity_id", "question_key").unique()
            .join(cells.select("entity_id", "question_key"), on=["entity_id", "question_key"], how="semi")
            .with_columns(yes=pl.lit(True))] if man_rules else [])
    out = pl.concat([
        cat.with_columns(source=pl.when(pl.col("yes") | pl.col("template_id").is_in(exclusive)).then(pl.lit("wikidata"))
                         .otherwise(pl.lit("wikidata_absent"))).drop("template_id"),
        *(d.with_columns(source=pl.lit("wikidata")) for d in [num, *boo, *man]),
    ])
    return out.select("entity_id", "question_key", "source",
                      pl.when("yes").then(YES).otherwise(NO).cast(pl.Int8).alias("answer")).sort("entity_id",
                                                                                                  "question_key")


def logloss(p: F64, z: F64) -> float:
    return float(-np.mean(z * np.log(p) + (1 - z) * np.log(1 - p)))


def calibrate(wd: pl.DataFrame, llm: pl.DataFrame, holdout: float, rng: np.random.Generator, raw: list[float]
              ) -> tuple[F64, dict[str, Any]]:
    """c[a] = P(Wikidata true | LLM said a), add-one smoothed, fit on a random split of overlap cells. Reported and
    kept as an eval ablation only: theta uses the raw map, which wins against the article-reading player."""
    j = llm.join(wd.select("entity_id", "question_key", (pl.col("answer") == YES).alias("z")),
                 on=["entity_id", "question_key"])
    a, z = j["answer"].to_numpy().astype(np.intp), j["z"].to_numpy().astype(np.float64)
    test = rng.random(len(a)) < holdout
    c = (np.bincount(a[~test], weights=z[~test], minlength=5) + 1) / (np.bincount(a[~test], minlength=5) + 2)
    rel = [{"answer": x, "n_train": int((~test & (a == x)).sum()), "c": float(c[x]),
            "n_test": int((test & (a == x)).sum()),
            "observed_test": float(z[test & (a == x)].mean()) if (test & (a == x)).any() else float("nan"),
            "raw_map": raw[x]} for x in range(5)]
    return c, {
        "n_overlap": len(a), "n_train": int((~test).sum()), "n_test": int(test.sum()),
        "logloss": {"calibrated": logloss(c[a[test]], z[test]), "raw_map": logloss(np.asarray(raw)[a[test]], z[test]),
                    "base_rate": logloss(np.full(int(test.sum()), float(z[~test].mean())), z[test])},
        "reliability": rel, "joined": j,
    }


def applicable(ents: pl.DataFrame, qs: pl.DataFrame) -> npt.NDArray[np.bool_]:
    cats = ents["category"].to_numpy()
    return np.stack([np.isin(cats, app) for app in qs["applies_to"].to_list()], axis=1)


def matrix(lab: pl.DataFrame, qs: pl.DataFrame, n: int) -> npt.NDArray[np.int8]:
    """[N, M] answer codes from a labels_* frame; -1 where the source has no answer."""
    out = np.full((n, qs.height), -1, np.int8)
    col = dict(zip(qs["question_key"], qs["question_id"], strict=True))
    out[lab["entity_id"].to_numpy(), lab["question_key"].replace_strict(col, return_dtype=pl.Int64).to_numpy()] = \
        lab["answer"].to_numpy()
    return out


type Rel = tuple[F64, F64, F64]  # prior P(true) [M], sens P(yes | true) [M, S], spec P(no | false) [M, S]


def _log_odds(A: npt.NDArray[np.int8], p: F64, sens: F64, spec: F64) -> F64:
    """logit P(true | firm answers of the S sources in A[..., M, S]); probably counts as firm, unknown as missing."""
    y, n = ((A >= 0) & (A <= 1)).astype(np.float64), (A >= 3).astype(np.float64)
    return (np.log(p / (1 - p)) + (y * np.log(sens / (1 - spec))).sum(-1)
            + (n * np.log((1 - sens) / spec)).sum(-1))


def reliability(A: npt.NDArray[np.int8], iters: int, strength: float, clip: Sequence[float],
                Z: npt.NDArray[np.int8] | None = None) -> Rel:
    """Two-coin Dawid-Skene per question on A[N, M, S] (EM over the latent truth). Per-question rates shrink toward the
    source's pooled rate with `strength` pseudo-counts; clipping keeps every source at least a coin flip.
    Z[N, M] (1 yes, 0 no, -1 unknown) pins the latent truth where known: rates are scored against it, not consensus."""
    obs = ((A >= 0) & (A != 2)).astype(np.float64)
    y, n, any_obs = ((A >= 0) & (A <= 1)).astype(np.float64), (A >= 3).astype(np.float64), obs.max(-1)
    def pin(w: F64) -> F64:
        return w if Z is None else np.where(Z >= 0, Z.astype(np.float64), w) * any_obs
    w = pin((y.sum(-1) + 0.5) / (obs.sum(-1) + 1) * any_obs)
    p = sens = spec = np.empty(0)
    lo, hi = float(clip[0]), float(clip[1])
    for _ in range(iters):
        p = np.clip((w.sum(0) + 1) / (any_obs.sum(0) + 2), 1e-3, 1 - 1e-3)
        a1, b1 = (w[..., None] * y).sum(0), (w[..., None] * obs).sum(0)
        a0, b0 = ((1 - w)[..., None] * n).sum(0), ((1 - w)[..., None] * obs).sum(0)
        sens = np.clip((a1 + strength * a1.sum(0) / b1.sum(0)) / (b1 + strength), lo, hi)
        spec = np.clip((a0 + strength * a0.sum(0) / b0.sum(0)) / (b0 + strength), lo, hi)
        w = pin(1 / (1 + np.exp(-_log_odds(A, p, sens, spec))) * any_obs)
    return p, sens, spec


def assemble(ents: pl.DataFrame, qs: pl.DataFrame, wd: pl.DataFrame, llms: Sequence[pl.DataFrame], c: npt.ArrayLike,
             cfg: dict[str, Any], rel: Rel | None = None) -> npt.NDArray[np.float32]:
    """First rule wins (02 §2): Wikidata yes/no, then the LLM sources covering the cell, then theta_na, else unlabeled.
    LLM cells: mean of c[answer] (disagreement lands near 0.5), or with `rel` the Dawid-Skene posterior per question."""
    theta = np.where(applicable(ents, qs), float(cfg["unlabeled"]), float(cfg["na"])).astype(np.float32)
    col = dict(zip(qs["question_key"], qs["question_id"], strict=True))

    def idx(d: pl.DataFrame) -> tuple[npt.NDArray[np.int32], npt.NDArray[np.int64]]:
        return d["entity_id"].to_numpy(), d["question_key"].replace_strict(col, return_dtype=pl.Int64).to_numpy()

    if rel is not None:
        A = np.stack([matrix(d, qs, theta.shape[0]) for d in llms], -1)
        post = 1 / (1 + np.exp(-_log_odds(A, *rel)))
        theta = np.where((A >= 0).any(-1), np.clip(post, cfg["wd_no"], cfg["wd_yes"]), theta).astype(np.float32)
    else:
        s, n, cm = np.zeros(theta.shape, np.float32), np.zeros(theta.shape, np.float32), np.asarray(c, np.float32)
        for d in llms:
            e, q = idx(d)
            s[e, q] += cm[d["answer"].to_numpy()]
            n[e, q] += 1
        theta = np.where(n > 0, s / np.maximum(n, 1), theta)
    hard = wd.filter(pl.col("source") == "wikidata")
    theta[idx(hard)] = np.where(hard["answer"].to_numpy() == YES, cfg["wd_yes"], cfg["wd_no"])
    return theta


def fit_reliability(ents: pl.DataFrame, qs: pl.DataFrame, corpus: Path, sources: Sequence[str], rc: dict[str, Any],
                    ecfg: dict[str, Any]) -> Rel:
    """Fit on the eval's tuning entities only, over rc['annotators']; return the rates of theta's own `sources`.
    rc['anchor']: pin the latent truth to Wikidata's yes/no on the tuning cells it decides."""
    tune, _ = schema.split(ents, ecfg["tune_frac"], np.random.default_rng(ecfg["seed"]))
    ann = list[str](rc["annotators"])
    if missing := [s for s in sources if s not in ann]:
        raise ValueError(f"theta sources {missing} are not among reliability annotators {ann}")
    A = np.stack([matrix(schema.read_labels(corpus / f"labels_{a}.parquet", ents), qs, ents.height)[tune] for a in ann],
                 -1)
    wd = schema.read_labels(corpus / "labels_wikidata.parquet", ents).filter(pl.col("source") == "wikidata")
    Z = np.where((W := matrix(wd, qs, ents.height)[tune]) < 0, -1, (W == YES).astype(np.int8)).astype(np.int8) \
        if rc.get("anchor") else None
    p, sens, spec = reliability(A, rc["iters"], rc["strength"], rc["clip"], Z)
    k = [ann.index(s) for s in sources]
    return p, sens[:, k], spec[:, k]


def report(rep: dict[str, Any], wd: pl.DataFrame, theta: npt.NDArray[np.float32], qs: pl.DataFrame,
           ents: pl.DataFrame, prov: dict[str, str]) -> str:
    j: pl.DataFrame = rep["joined"].join(qs.select("question_key", "kind"), on="question_key").join(
        ents.select("entity_id", "category"), on="entity_id")
    agree = pl.when(pl.col("z")).then(pl.col("answer") <= 1).otherwise(pl.col("answer") >= 3)

    def by(k: str) -> str:
        return md(j.group_by(k).agg(pl.len().alias("n"), agree.mean().alias("agreement"),
                                     pl.col("z").mean().alias("frac_true")).sort(k).to_dicts())

    src = wd.group_by("source").len().sort("source").to_dicts()
    return "\n\n".join([
        *header("LLM calibration against Wikidata", "make theta", prov),
        f"Overlap cells: {rep['n_overlap']} ({rep['n_train']} fit, {rep['n_test']} held out). `c[a]` = P(Wikidata "
        "true | LLM answered a), add-one smoothed; reported only, theta maps LLM answers through `raw_map`. "
        "Answer codes: 0 yes, 1 probably, 2 unknown, 3 probably not, 4 no.",
        "## Held-out log-loss (lower is better)", md([{k: round(v, 4) for k, v in rep["logloss"].items()}]),
        "## Reliability", md(rep["reliability"]),
        "## Agreement by question kind", by("kind"), "## Agreement by category", by("category"),
        "## Wikidata labels by source", md(src),
        f"## Theta coverage\n{theta.shape[0]} entities x {theta.shape[1]} questions; mean theta {theta.mean():.3f}.",
    ]) + "\n"


def load(corpus: Path) -> tuple[pl.DataFrame, pl.DataFrame, npt.NDArray[np.float64]]:
    """(entities, questions, theta as float64) for the engine; float64 so EIG mat-vecs don't upcast every turn."""
    ents = pl.read_parquet(corpus / "entities.parquet")
    return ents, pl.read_parquet(corpus / "questions.parquet"), schema.load_theta(corpus, ents).astype(np.float64)


def main() -> None:
    cfg, tmpl = config.load("model.yaml"), config.load("templates.yaml")
    corpus = config.ROOT / cfg["corpus_dir"]
    ents, qs, facts = (pl.read_parquet(corpus / f"{n}.parquet") for n in ("entities", "questions", "facts"))
    if (anc_path := corpus / "class_ancestors.parquet").exists():
        facts = closure.expand(facts, pl.read_parquet(anc_path))
    tc = cfg["theta"]
    llms = [schema.read_labels(corpus / f"labels_{p}.parquet", ents) for p in tc["sources"]]
    wd = wikidata_labels(ents, facts, qs, tmpl, tc.get("manual_wikidata"))
    c, rep = calibrate(wd, llms[0], tc["holdout_frac"], np.random.default_rng(cfg["seed"]), tc["raw_map"])
    rc: dict[str, Any] = tc.get("reliability") or {}
    ecfg = config.load("eval.yaml")
    rel = fit_reliability(ents, qs, corpus, tc["sources"], rc, ecfg) if rc.get("enabled") else None
    theta = assemble(ents, qs, wd, llms, tc["raw_map"], tc, rel)
    prov = {"config_hash": config.config_hash(cfg, tmpl, ecfg["seed"], ecfg["tune_frac"]), "git_sha": config.git_sha(),
            "entities_sha256": schema.corpus_sha(ents)}
    schema.write(wd, corpus / "labels_wikidata.parquet", schema.LABELS, **prov)
    schema.save_theta(corpus, theta, ents)
    np.save(corpus / "calibration_c.npy", c)
    out = config.ROOT / "reports/calibration.md"
    srcs = ", ".join(d["source"][0] for d in llms)
    out.write_text(report(rep, wd, theta, qs, ents, {**prov, "llm": srcs, "corpus": cfg["corpus_dir"]}))
    print(f"theta {theta.shape} sources=[{srcs}] -> {corpus / 'theta.npy'}; {rep['logloss']}")


if __name__ == "__main__":
    main()
