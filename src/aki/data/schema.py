"""Parquet contracts (planning/00 §5). Changing one means updating that table and bumping SCHEMA_VERSION."""

from pathlib import Path

import numpy as np
import numpy.typing as npt
import polars as pl
import pyarrow.parquet as pq

SCHEMA_VERSION = "2"

ENTITIES = pl.Schema({
    "entity_id": pl.Int32, "qid": pl.String, "label": pl.String, "description": pl.String,
    "category": pl.String, "classes": pl.List(pl.String), "sitelinks": pl.Int32,
    "pageviews_365d": pl.Int64, "log_prior": pl.Float64,
})
# P625 is split into P625_lat / P625_lon rows so value_num stays scalar.
FACTS = pl.Schema({"entity_id": pl.Int32, "pid": pl.String, "value_qid": pl.String, "value_num": pl.Float64,
                   "rank": pl.String})
QUESTIONS = pl.Schema({
    "question_id": pl.Int32, "question_key": pl.String, "text": pl.String, "kind": pl.String,
    "template_id": pl.String, "pid": pl.String, "value_qid": pl.String, "threshold": pl.Float64,
    "applies_to": pl.List(pl.String), "source": pl.String, "created_at": pl.Datetime("us", "UTC"),
})
# One file per source (labels_wikidata, labels_llm, labels_llm_b); answer is a code in A (planning/00 §2).
LABELS = pl.Schema({"entity_id": pl.Int32, "question_key": pl.String, "source": pl.String, "answer": pl.Int8})
ANCESTORS = pl.Schema({"qid": pl.String, "ancestor_qid": pl.String, "depth": pl.Int32})
CATEGORIES = ("person", "place", "thing")


def category_codes(ents: pl.DataFrame) -> npt.NDArray[np.int64]:
    """Index into CATEGORIES per entity row (engine.observe_category)."""
    return ents["category"].replace_strict({c: i for i, c in enumerate(CATEGORIES)}).to_numpy().astype(np.int64)


def conform(df: pl.DataFrame, schema: pl.Schema) -> pl.DataFrame:
    """Select and strictly cast to the contract; raises on missing columns or lossy casts."""
    if missing := set(schema) - set(df.columns):
        raise ValueError(f"missing columns {sorted(missing)}")
    return df.select(pl.col(c).cast(t, strict=True) for c, t in schema.items())


def write(df: pl.DataFrame, path: Path, schema: pl.Schema, **meta: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    table = conform(df, schema).to_arrow()
    pq.write_table(table.replace_schema_metadata({"schema_version": SCHEMA_VERSION, **meta}), path)
