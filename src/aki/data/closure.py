# AI was used to assist with code generation in this package.
"""Class hierarchy closure: P279 ancestors up to depth 3, pruned of near-universal classes."""

import polars as pl

from aki.data.wikidata import Wikidata, qid


def ancestors(wd: Wikidata, classes: list[str], depth: int = 3) -> pl.DataFrame:
    """(qid, ancestor_qid, depth) via breadth-first P279 expansion; one batched query per level."""
    rows: list[tuple[str, str, int]] = []
    frontier = {c: {c} for c in classes}  # current node -> originating classes
    for d in range(1, depth + 1):
        sup = wd.sparql_batched(lambda v: f"SELECT ?c ?s WHERE {{ VALUES ?c {{ {v} }} ?c wdt:P279 ?s }}",
                                sorted(frontier))
        nxt: dict[str, set[str]] = {}
        for r in sup:
            for origin in frontier[qid(r["c"])]:
                rows.append((origin, qid(r["s"]), d))
                nxt.setdefault(qid(r["s"]), set()).add(origin)
        frontier = nxt
    return (pl.DataFrame(rows, schema=["qid", "ancestor_qid", "depth"], orient="row")
            .group_by("qid", "ancestor_qid").agg(pl.col("depth").min()).sort("qid", "depth", "ancestor_qid"))


def prune(anc: pl.DataFrame, facts: pl.DataFrame, ents: pl.DataFrame, max_frac: float, max_fanout: int,
          min_direct: int) -> pl.DataFrame:
    """Keep ancestors held directly by >= min_direct entities (drops ontology nodes like 'agent-driven role'), minus
    those covering > max_frac of a category (e.g. 'person'); keep the max_fanout nearest per class."""
    direct = facts.group_by("value_qid").agg(n=pl.col("entity_id").n_unique()).filter(pl.col("n") >= min_direct)
    anc = anc.filter(pl.col("ancestor_qid").is_in(direct["value_qid"].implode()))
    cover = (expand(facts, anc).join(ents.select("entity_id", "category"), on="entity_id")
             .group_by("category", "value_qid").agg(pl.col("entity_id").n_unique().alias("n"))
             .join(ents.group_by("category").len(), on="category")
             .filter(pl.col("n") > max_frac * pl.col("len"))["value_qid"].unique().implode())
    return (anc.filter(~pl.col("ancestor_qid").is_in(cover)).sort("qid", "depth", "ancestor_qid")
            .group_by("qid", maintain_order=True).head(max_fanout))


def expand(facts: pl.DataFrame, anc: pl.DataFrame, pids: tuple[str, ...] = ("P31", "P106")) -> pl.DataFrame:
    """Class facts plus one row per ancestor of each value, so a 'singer' also matches 'musician'."""
    items = facts.filter(pl.col("pid").is_in(pids), pl.col("value_qid").is_not_null())
    up = items.join(anc.select("qid", "ancestor_qid"), left_on="value_qid", right_on="qid").with_columns(
        pl.col("ancestor_qid").alias("value_qid")).select(facts.columns)
    return pl.concat([facts, up]).unique(["entity_id", "pid", "value_qid", "value_num"], maintain_order=True)
