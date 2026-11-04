"""theta.rule: manual questions go to the raw map under non-pooled rules; per_kind fits c per kind; same split."""

import numpy as np
import polars as pl

from aki.model.theta import assemble, calibrate

RAW = [0.95, 0.75, 0.5, 0.25, 0.05]
QS = pl.DataFrame({"question_id": [0, 1, 2], "question_key": ["cat", "num", "man"], "source": [
    "wikidata_template", "wikidata_template", "manual"], "kind": ["categorical", "numeric", "boolean"],
    "applies_to": [["person"]] * 3})


def frames() -> tuple[pl.DataFrame, pl.DataFrame]:
    """LLM always says yes; Wikidata agrees on 'cat' 90% of the time and on 'num' only 10%."""
    rng = np.random.default_rng(0)
    n = 400
    z = np.concatenate([rng.random(n) < 0.9, rng.random(n) < 0.1])
    keys = ["cat"] * n + ["num"] * n
    wd = pl.DataFrame({"entity_id": list(range(n)) * 2, "question_key": keys,
                       "answer": np.where(z, 0, 4).astype(np.int8)})
    llm = pl.DataFrame({"entity_id": list(range(n)) * 3, "question_key": keys + ["man"] * n,
                        "answer": np.zeros(3 * n, np.int8)})
    return wd, llm


def test_rules() -> None:
    wd, llm = frames()
    c = {r: calibrate(wd, llm, QS, 0.3, np.random.default_rng(1), RAW, r)[0]
         for r in ("pooled", "per_source", "per_kind", "raw")}
    assert np.allclose(c["pooled"][0], c["pooled"][2]) and np.allclose(c["pooled"][0], c["per_source"][0])
    assert np.allclose(c["per_source"][2], RAW) and np.allclose(c["per_kind"][2], RAW)
    assert c["per_kind"][0, 0] > 0.8 > 0.5 > 0.2 > c["per_kind"][1, 0]  # kinds no longer blur together
    assert np.allclose(c["raw"], RAW)  # every question, template or manual


def test_assemble_accepts_per_question_c() -> None:
    wd, llm = frames()
    ents = pl.DataFrame({"entity_id": range(400), "category": ["person"] * 400})
    cfg = {"unlabeled": 0.5, "na": 0.05, "wd_yes": 0.97, "wd_no": 0.03}
    c = np.array([[0.1] * 5, [0.2] * 5, [0.3] * 5])
    theta = assemble(ents, QS, wd.filter(pl.lit(False)).with_columns(source=pl.lit("wikidata")), llm, c, cfg)
    assert np.allclose(theta[0], [0.1, 0.2, 0.3])
    assert np.allclose(assemble(ents, QS, wd.filter(pl.lit(False)).with_columns(source=pl.lit("wikidata")), llm,
                                RAW, cfg)[0], 0.95)
