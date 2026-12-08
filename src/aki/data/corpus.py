# AI was used to assist with code generation in this package.
"""Full corpus build: `make corpus`. People and places come from ranked QLever scans,
things from searching the concept list; everything downstream is shared with the pilot (pilot.build)."""

from typing import Any

import polars as pl

from aki import config
from aki.data import pilot, templates
from aki.data.wikidata import Wikidata, WikidataConfig, qid, values

type Row = dict[str, Any]


def people(wd: Wikidata, cfg: Row) -> list[str]:
    """Top people by sitelinks with each occupation bucket capped at max_bucket_frac; minors excluded."""
    roots = {r: b for b, rs in cfg["buckets"].items() for r in rs}
    rows = wd.sparql(f"""SELECT ?item ?s ?root WHERE {{
        ?item wdt:P31 wd:Q5; wikibase:sitelinks ?s. FILTER(?s >= {cfg["min_sitelinks"]})
        FILTER NOT EXISTS {{ ?item wdt:P569 ?b FILTER(YEAR(?b) > {pilot.MINOR_BIRTH_YEAR}) }}
        OPTIONAL {{ VALUES ?root {{ {values(roots)} }} ?item wdt:P106/wdt:P279* ?root }} }}""")
    order = list(cfg["buckets"])
    best: dict[str, tuple[int, int]] = {}  # qid -> (sitelinks, bucket rank)
    for r in rows:
        rank = order.index(roots[qid(r["root"])]) if "root" in r else len(order)
        q, s = qid(r["item"]), int(r["s"])
        best[q] = (s, min(rank, best.get(q, (s, len(order)))[1]))
    cap, counts, out = int(cfg["max_bucket_frac"] * cfg["n"]), [0] * (len(order) + 1), list[str]()
    for q, (_, b) in sorted(best.items(), key=lambda kv: (-kv[1][0], kv[0])):
        if counts[b] < cap and len(out) < cfg["n"]:
            counts[b] += 1
            out.append(q)
    print("people per bucket:", dict(zip([*order, "other"], counts, strict=True)))
    return out


def places(wd: Wikidata, cfg: Row) -> list[str]:
    sov, city, lm = cfg["sovereign"], cfg["cities"], cfg["landmarks"]
    queries = [
        (f"?item wdt:P31 wd:{sov['class']}; wikibase:sitelinks ?s.", sov["n"]),
        (f"""?item wdt:P31/wdt:P279* wd:{city['class']}; wikibase:sitelinks ?s; wdt:P1082 ?pop.
             FILTER(?pop >= {city['min_population']} || ?s >= {city['min_sitelinks']})""", city["n"]),
        (f"""VALUES ?cls {{ {values(lm['classes'])} }} ?item wdt:P31 ?cls; wikibase:sitelinks ?s; wdt:P625 ?c.
             FILTER(?s >= {lm['min_sitelinks']})""", lm["n"]),
    ]
    out: list[str] = []
    for body, n in queries:
        rows = wd.sparql(f"SELECT DISTINCT ?item ?s WHERE {{ {body} FILTER NOT EXISTS {{ ?item wdt:P31 wd:Q5 }} }}")
        rows.sort(key=lambda r: (-int(r["s"]), r["item"]))
        ranked = [q for q in dict.fromkeys(qid(r["item"]) for r in rows) if q not in out]
        out += ranked[:n]
    return out


def picked(category: str, qids: list[str]) -> list[Row]:
    return [{"category": category, "search_label": q, "qid": q, "candidate_rank": 0, "pinned": False} for q in qids]


def main() -> None:
    cfg, wcfg = config.load("corpus.yaml"), config.load("wikidata.yaml")
    tmpl, manual_qs = config.load("templates.yaml"), config.load("manual_questions.yaml")
    templates.check_sensitive(tmpl, wcfg["sensitive"])
    wd = Wikidata(WikidataConfig.from_dict(wcfg, config.ROOT))
    scan = Wikidata(WikidataConfig.from_dict({**wcfg, "endpoint": "qlever"}, config.ROOT))
    ppl, plc = people(scan, cfg["people"]), places(scan, cfg["places"])
    plc = [q for q in plc if q not in set(ppl)]
    things = pilot.resolve(wd, {**cfg, "entities": {"thing": cfg["things"]}}, strict=False)
    things = [t for t in things if t["qid"] not in set(ppl) | set(plc)]
    prov = {"config_hash": config.config_hash(cfg, wcfg, tmpl, manual_qs), "git_sha": config.git_sha()}
    pilot.build(wd, picked("person", ppl) + picked("place", plc) + things, cfg, wcfg, tmpl, manual_qs, prov,
                "Corpus data card", "make corpus")
    print(pl.read_parquet(config.ROOT / cfg["out_dir"] / "entities.parquet").group_by("category").len())


if __name__ == "__main__":
    main()
