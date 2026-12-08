# AI was used to assist with code generation in this package.
"""Adjudicated labels: a blind judge's CSV (qid, question_key, answer) -> labels_<profile>.parquet, which theta
reads as one more Dawid-Skene annotator. Keyed by QID so a rebuild cannot reattach a cell to another entity."""

import hashlib

import polars as pl

from aki import config
from aki.data import schema
from aki.model.theta import applicable


def load(df: pl.DataFrame, ents: pl.DataFrame, qs: pl.DataFrame, source: str) -> pl.DataFrame:
    """Validated LABELS frame. Unknown entities or questions, codes outside 0..4, duplicate cells and cells whose
    question does not apply to the entity's category all raise rather than being dropped."""
    if (bad := df.filter(~pl.col("qid").is_in(ents["qid"].to_list())
                         | ~pl.col("question_key").is_in(qs["question_key"].to_list()))).height:
        raise ValueError(f"{bad.height} rows name unknown entities or questions, e.g. {bad.head(3).rows()}")
    df = df.join(ents.select("qid", pl.col("entity_id").cast(pl.Int32)), on="qid", how="left").select(
        "entity_id", "question_key", pl.col("answer").cast(pl.Int8))
    if (bad := df.filter(~pl.col("answer").is_between(0, 4))).height:
        raise ValueError(f"{bad.height} answer codes outside 0..4, e.g. {bad.head(3).rows()}")
    if (dup := int(df.select("entity_id", "question_key").is_duplicated().sum())):
        raise ValueError(f"{dup} duplicate (entity_id, question_key) rows")
    row = {e: i for i, e in enumerate(ents["entity_id"].to_list())}
    col = {k: j for j, k in enumerate(qs["question_key"].to_list())}
    app = applicable(ents, qs)
    if n := sum(not app[row[e], col[k]] for e, k in df.select("entity_id", "question_key").iter_rows()):
        raise ValueError(f"{n} cells label a question that does not apply to the entity's category")
    return df.with_columns(pl.lit(source).alias("source")).sort("entity_id", "question_key")


def main() -> None:
    cfg, mcfg = config.load("labeling.yaml")["adjudicate"], config.load("model.yaml")
    corpus, src = config.ROOT / mcfg["corpus_dir"], config.ROOT / cfg["input"]
    ents, qs = pl.read_parquet(corpus / "entities.parquet"), pl.read_parquet(corpus / "questions.parquet")
    df = load(pl.read_csv(src), ents, qs, cfg["source"])
    out = corpus / f"labels_{cfg['profile']}.parquet"
    schema.write(df, out, schema.LABELS, config_hash=config.config_hash(cfg), git_sha=config.git_sha(),
                 entities_sha256=schema.corpus_sha(ents),
                 input_sha256=hashlib.sha256(src.read_bytes()).hexdigest())
    print(f"{df.height} cells, {df['question_key'].n_unique()} questions, source={cfg['source']} -> {out}")


if __name__ == "__main__":
    main()
