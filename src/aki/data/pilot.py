"""Pilot corpus build (planning/01 §8): `make pilot` -> entities/facts/questions, ~100 entities x ~60 questions.

Labels resolve via wbsearchentities; the first candidate passing the category check wins. Every choice is
written to <interim_dir>/resolution.csv for review; pin bad picks with {label, qid} in configs/pilot.yaml.
"""

import csv
import json
from typing import Any

import polars as pl

from aki import config
from aki.data import closure, schema, templates
from aki.data import facts as facts_mod
from aki.data.wikidata import Wikidata, WikidataConfig, qid
from aki.model.prior import log_prior

HUMAN, DISAMBIG, CATEGORY_PAGE, TAXON = "Q5", "Q4167410", "Q4167836", "Q16521"
EDITOR_NOTE = r"\s*(?:\([^()]*\bQ\d+\b[^()]*\)|,[^,]*\bQ\d+\b.*$)"  # "fruit, use Q13189 for the species"
MINOR_BIRTH_YEAR = 2008  # 01 §2: exclude people born after this


def accepts(category: str, classes: set[str], has_coord: bool, is_class: bool) -> bool:
    """Things must be classes or taxa: rejects same-named songs, companies, surnames and constellations."""
    if classes & {DISAMBIG, CATEGORY_PAGE}:
        return False
    match category:
        case "person":
            return HUMAN in classes
        case "place":
            return has_coord and HUMAN not in classes
        case "thing":
            return not has_coord and HUMAN not in classes and (is_class or TAXON in classes)
        case _:
            raise ValueError(category)


def enwiki(wd: Wikidata, names: list[str]) -> dict[str, list[str]]:
    """name -> item of the English Wikipedia article titled like it ('cat' -> Cat -> Q146), which beats search
    ranking for common nouns; redirects are not sitelinks, so those fall back to search."""
    titles = {n[:1].upper() + n[1:]: n for n in names}
    lits = [json.dumps(t) + "@en" for t in sorted(titles)]
    rows = [r for i in range(0, len(lits), 200) for r in wd.sparql(f"""SELECT ?item ?t WHERE {{
        VALUES ?t {{ {" ".join(lits[i : i + 200])} }}
        ?a schema:about ?item; schema:isPartOf <https://en.wikipedia.org/>; schema:name ?t }}""")]
    return {titles[r["t"]]: [qid(r["item"])] for r in rows}


def resolve(wd: Wikidata, cfg: dict[str, Any], strict: bool = True) -> list[dict[str, Any]]:
    """Search label -> QID per category. strict: raise on any miss/duplicate; else drop and report them."""
    wanted: list[tuple[str, dict[str, str]]] = [(cat, e if isinstance(e, dict) else {"label": e})
                                                for cat, es in cfg["entities"].items() for e in es]
    to_search = [e["label"] for _, e in wanted if "qid" not in e]
    hits = dict(zip(to_search, wd.search_many(to_search, cfg["search_candidates"]), strict=True))
    wiki = enwiki(wd, to_search)
    cands = {e["label"]: [e["qid"]] if "qid" in e else [*wiki.get(e["label"], []), *(h["id"] for h in hits[e["label"]])]
             for _, e in wanted}
    rows = wd.sparql_batched(lambda v: f"""SELECT ?item ?cls ?coord ?sup WHERE {{ VALUES ?item {{ {v} }}
        OPTIONAL {{ ?item wdt:P31 ?cls }} OPTIONAL {{ ?item wdt:P625 ?coord }} OPTIONAL {{ ?item wdt:P279 ?sup }} }}""",
        sorted({q for qs in cands.values() for q in qs}))
    classes: dict[str, set[str]] = {}
    coords: set[str] = set()
    subclasses: set[str] = set()
    for r in rows:
        classes.setdefault(qid(r["item"]), set()).update([qid(r["cls"])] if "cls" in r else [])
        coords.update([qid(r["item"])] if "coord" in r else [])
        subclasses.update([qid(r["item"])] if "sup" in r else [])
    out: list[dict[str, Any]] = []
    missing: list[str] = []
    for cat, e in wanted:
        pick = next(((i, q) for i, q in enumerate(cands[e["label"]])
                     if accepts(cat, classes.get(q, set()), q in coords, q in subclasses)), None)
        if pick is None and "qid" in e:  # a reviewed pin is never dropped quietly
            raise ValueError(f"pinned {cat}:{e['label']} = {e['qid']} fails the {cat} check (class/taxon, coords)")
        if pick is None:
            missing.append(f"{cat}:{e['label']}")
        else:
            out.append({"category": cat, "search_label": e["label"], "qid": pick[1], "candidate_rank": pick[0],
                        "pinned": "qid" in e})
    dups = sorted({q for q in (r["qid"] for r in out) if sum(o["qid"] == q for o in out) > 1})
    if strict and missing:
        raise ValueError(f"no candidate passed the category check, pin a qid in configs/pilot.yaml: {missing}")
    if strict and dups:
        raise ValueError(f"labels resolved to the same QID: {dups}")
    if missing or dups:
        print(f"dropped {len(missing)} unresolved {missing}; duplicate QIDs kept once: {dups}")
    seen: set[str] = set()
    return [r for r in out if not (r["qid"] in seen or seen.add(r["qid"]))]


def labels(wd: Wikidata, qids: list[str]) -> pl.DataFrame:
    # Wikidata moved many language-invariant names (people) from "en" to "mul", so fall back to it.
    rows = wd.sparql_batched(lambda v: f"""SELECT ?item ?label ?desc ?sitelinks WHERE {{ VALUES ?item {{ {v} }}
        OPTIONAL {{ ?item wikibase:sitelinks ?sitelinks }}
        OPTIONAL {{ ?item rdfs:label ?en FILTER(LANG(?en) = "en") }}
        OPTIONAL {{ ?item rdfs:label ?mul FILTER(LANG(?mul) = "mul") }} BIND(COALESCE(?en, ?mul) AS ?label)
        OPTIONAL {{ ?item schema:description ?desc FILTER(LANG(?desc) = "en") }} }}""", qids)
    df = pl.DataFrame([{"qid": qid(r["item"]), "label": r.get("label"), "description": r.get("desc") or "",
                        "sitelinks": int(r.get("sitelinks", 0))} for r in rows]).unique("qid", keep="first")
    return df.with_columns(pl.col("description").str.replace_all(EDITOR_NOTE, ""))  # a QID there is an editor note


def _md(df: pl.DataFrame) -> str:
    return "\n".join(["| " + " | ".join(df.columns) + " |", "|" + "---|" * df.width]
                     + ["| " + " | ".join(map(str, r)) + " |" for r in df.iter_rows()])


def data_card(ents: pl.DataFrame, facts: pl.DataFrame, qs: pl.DataFrame, provenance: dict[str, str],
              title: str = "Pilot data card", cmd: str = "make pilot") -> str:
    cov = (facts.join(ents.select("entity_id", "category"), on="entity_id")
           .group_by("category", "pid").agg(pl.col("entity_id").n_unique().alias("n"))
           .join(ents.group_by("category").len(), on="category")
           .with_columns((pl.col("n") / pl.col("len")).round(2).alias("coverage")).sort("category", "pid"))
    return "\n\n".join([
        f"# {title}", f"Generated by `{cmd}`. Do not edit by hand.",
        "\n".join(f"- **{k}**: `{v}`" for k, v in provenance.items()),
        "## Entities per category", _md(ents.group_by("category").len().sort("category")),
        "## Questions per source / template",
        _md(qs.group_by("source", "template_id").len().sort("source", "template_id")),
        "## Property coverage (fraction of category with >= 1 value)",
        _md(cov.select("category", "pid", "n", "coverage")),
        "## Lowest-sitelink entities (recognizability spot-check)",
        _md(ents.sort("sitelinks").head(10).select("category", "label", "sitelinks")),
    ]) + "\n"


def build(wd: Wikidata, picked: list[dict[str, Any]], cfg: dict[str, Any], wcfg: dict[str, Any],
          tmpl: list[dict[str, Any]], manual_qs: list[dict[str, Any]], prov: dict[str, str],
          title: str = "Pilot data card", cmd: str = "make pilot") -> None:
    """picked rows (category, search_label, qid, candidate_rank, pinned) -> entities/facts/questions + data card.
    With cfg['closure'], P31/P106 values gain P279 ancestors (01 §5) for classes and template support."""
    out, interim = config.ROOT / cfg["out_dir"], config.ROOT / cfg["interim_dir"]
    interim.mkdir(parents=True, exist_ok=True)
    meta = labels(wd, [r["qid"] for r in picked])
    ents = (pl.DataFrame(picked).join(meta, on="qid", how="left", maintain_order="left")
            .with_row_index("entity_id").with_columns(pl.when(pl.col("category") == "thing").then("search_label")
                                                      .otherwise(pl.col("label").fill_null(pl.col("search_label"))).alias("label")))
    review = ents.select("category", "search_label", "qid", "label", "description", "candidate_rank", "pinned",
                         "sitelinks")
    with (interim / "resolution.csv").open("w", newline="") as fh:
        csv.writer(fh).writerows([review.columns, *review.iter_rows()])

    qid_to_id = dict(zip(ents["qid"], ents["entity_id"], strict=True))
    facts = facts_mod.extract(wd, qid_to_id, wcfg["properties"])
    births = facts.filter(pl.col("pid") == "P569", pl.col("value_num") >= MINOR_BIRTH_YEAR + 1)
    if births.height:
        minors = ents.filter(pl.col("entity_id").is_in(births["entity_id"].implode()))["label"].to_list()
        raise ValueError(f"minors in entity list (planning/01 §2): {minors}")

    closed = facts
    if cl := cfg.get("closure"):
        cls = facts.filter(pl.col("pid").is_in(["P31", "P106"]))
        anc = closure.prune(closure.ancestors(wd, cls["value_qid"].unique().sort().to_list(), cl["depth"]), cls, ents,
                            cl["max_frac"], cl["max_fanout"], cl["min_direct"])
        schema.write(anc, out / "class_ancestors.parquet", schema.ANCESTORS, **prov)
        closed = closure.expand(facts, anc)
    classes = closed.filter(pl.col("pid") == "P31").group_by("entity_id").agg(pl.col("value_qid").alias("classes"))
    ents = ents.join(classes, on="entity_id", how="left", maintain_order="left").with_columns(
        pl.col("classes").fill_null([]), pl.lit(None, pl.Int64).alias("pageviews_365d"),
        pl.Series("log_prior", log_prior(ents["sitelinks"].to_numpy(), **cfg["prior"])))

    cat_values = closed.filter(pl.col("value_qid").is_not_null())["value_qid"].unique().sort().to_list()
    vlab = {r["qid"]: r["label"] for r in labels(wd, cat_values).iter_rows(named=True) if r["label"]}
    qs = templates.stamp(templates.build(tmpl, ents, closed, vlab, cfg.get("selection_overrides", {}))
                         + templates.manual(manual_qs))

    schema.write(ents, out / "entities.parquet", schema.ENTITIES, **prov)
    schema.write(facts, out / "facts.parquet", schema.FACTS, **prov)
    schema.write(qs, out / "questions.parquet", schema.QUESTIONS, **prov)
    report = config.ROOT / cfg["report"]
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(data_card(ents, facts, qs, prov, title, cmd))
    print(f"{cmd}: {ents.height} entities, {facts.height} facts, {qs.height} questions -> {out}")
    print(qs.group_by("source").len().sort("source"))


def main() -> None:
    cfg, wcfg = config.load("pilot.yaml"), config.load("wikidata.yaml")
    tmpl, manual_qs = config.load("templates.yaml"), config.load("manual_questions.yaml")
    templates.check_sensitive(tmpl, wcfg["sensitive"])
    wd = Wikidata(WikidataConfig.from_dict(wcfg, config.ROOT))
    prov = {"config_hash": config.config_hash(cfg, wcfg, tmpl, manual_qs), "git_sha": config.git_sha()}
    build(wd, resolve(wd, cfg), cfg, wcfg, tmpl, manual_qs, prov)


if __name__ == "__main__":
    main()
