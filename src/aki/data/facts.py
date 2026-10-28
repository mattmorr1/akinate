"""Fact extraction (D-04, planning/01 §4.1-4.2) into the long `facts` table.

Reads full statements (not truthy wdt:) so rank and time precision are available, then keeps best rank per
(entity, pid): preferred if any exist, else normal. That reproduces truthy semantics with ranks recorded.
"""

import calendar
from collections.abc import Callable
from datetime import date

import polars as pl

from aki.data.schema import FACTS
from aki.data.wikidata import ENTITY, Row, Wikidata, qid

RANK = {"http://wikiba.se/ontology#PreferredRank": "preferred", "http://wikiba.se/ontology#NormalRank": "normal"}
UNITLESS = ENTITY + "Q199"

_STMT = """SELECT ?item ?prop ?rank {sel} WHERE {{
  VALUES ?item {{ {items} }} VALUES ?prop {{ {props} }}
  ?prop wikibase:claim ?p; wikibase:{stmt} ?ps{extra_bind}.
  ?item ?p ?st. ?st wikibase:rank ?rank; ?ps ?v.
  FILTER(?rank != wikibase:DeprecatedRank) {body}
}}"""
QUERIES = {
    "item": dict(sel="?v", stmt="statementProperty", extra_bind="", body=f'FILTER(STRSTARTS(STR(?v), "{ENTITY}Q"))'),
    "quantity": dict(sel="?raw ?unit ?norm", stmt="statementValue",
                     extra_bind="; wikibase:statementValueNormalized ?psn",
                     body="?v wikibase:quantityAmount ?raw; wikibase:quantityUnit ?unit. "
                          "OPTIONAL { ?st ?psn [ wikibase:quantityAmount ?norm ] }"),
    "time": dict(sel="?t ?prec", stmt="statementValue", extra_bind="",
                 body="?v wikibase:timeValue ?t; wikibase:timePrecision ?prec."),
    "coord": dict(sel="?lat ?lon", stmt="statementValue", extra_bind="",
                  body="?v wikibase:geoLatitude ?lat; wikibase:geoLongitude ?lon."),
}


def frac_year(ts: str, precision: int) -> float:
    """xsd:dateTime -> fractional year. Astronomical numbering (0 = 1 BCE); day/month dropped at precision <= 9."""
    neg = ts.startswith("-")
    y, m, d = (int(x) for x in ts.lstrip("+-").split("T")[0].split("-"))
    year = -y if neg else y
    if precision <= 9 or m == 0 or year < 1:
        return float(year)
    doy = date(year, m, max(d, 1)).timetuple().tm_yday
    return year + (doy - 1) / (366 if calendar.isleap(year) else 365)


def parse_row(kind: str, r: Row) -> list[tuple[str, str | None, float | None]]:
    pid = qid(r["prop"])
    match kind:
        case "item":
            return [(pid, qid(r["v"]), None)]
        case "quantity":
            # Normalized SI amount when the unit converts; raw only if unitless. Else drop rather than mix units.
            num = r.get("norm") or (r["raw"] if r["unit"] == UNITLESS else None)
            return [] if num is None else [(pid, None, float(num))]
        case "time":
            return [(pid, None, frac_year(r["t"], int(r["prec"])))]
        case "coord":
            return [(f"{pid}_lat", None, float(r["lat"])), (f"{pid}_lon", None, float(r["lon"]))]
        case _:
            raise ValueError(kind)


def query(kind: str, pids: list[str]) -> Callable[[str], str]:
    return lambda items: _STMT.format(items=items, props=" ".join(f"wd:{p}" for p in pids), **QUERIES[kind])


def extract(wd: Wikidata, qid_to_id: dict[str, int], properties: dict[str, list[str]]) -> pl.DataFrame:
    rows = [(qid_to_id[qid(r["item"])], pid, vq, vn, RANK[r["rank"]])
            for kind, pids in properties.items() for r in wd.sparql_batched(query(kind, pids), list(qid_to_id))
            for pid, vq, vn in parse_row(kind, r)]
    df = pl.DataFrame(rows, schema=FACTS, orient="row")
    best = (pl.col("rank") == "preferred") | ~(pl.col("rank") == "preferred").any().over("entity_id", "pid")
    return df.filter(best).unique(maintain_order=True).sort("entity_id", "pid")
