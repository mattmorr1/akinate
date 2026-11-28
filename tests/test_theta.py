"""Theta assembly: raw map averaged over label sources, Wikidata overrides; the pooled c is a report only."""

import numpy as np
import polars as pl

from aki.model.theta import assemble, calibrate, reliability, wikidata_labels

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


def test_calibrate_fits_one_pooled_c() -> None:
    wd, llm = frames()
    c, rep = calibrate(wd, llm, 0.3, np.random.default_rng(1), RAW)
    assert c.shape == (5,) and 0.4 < c[0] < 0.6 and np.isclose(c[4], 0.5)  # yes is right half the time; no unseen
    assert rep["n_overlap"] == 800 and rep["logloss"]["calibrated"] < rep["logloss"]["raw_map"]


def test_assemble_averages_sources_and_wikidata_wins() -> None:
    wd, llm = frames()
    ents = pl.DataFrame({"entity_id": range(400), "category": ["person"] * 400})
    cfg = {"unlabeled": 0.5, "na": 0.05, "wd_yes": 0.97, "wd_no": 0.03}
    none = wd.filter(pl.lit(False)).with_columns(source=pl.lit("wikidata"))
    assert np.allclose(assemble(ents, QS, none, [llm], RAW, cfg), 0.95)
    b = llm.filter(pl.col("question_key") != "man").with_columns(answer=pl.lit(4, pl.Int8))  # second labeler: no
    assert np.allclose(assemble(ents, QS, none, [llm, b], RAW, cfg)[0], [0.5, 0.5, 0.95])  # disagreement -> 0.5
    hard = wd.filter(pl.col("question_key") == "cat").with_columns(source=pl.lit("wikidata"))
    assert np.allclose(np.unique(assemble(ents, QS, hard, [llm, b], RAW, cfg)[:, 0]), [0.03, 0.97])


def test_reliability_flags_the_noisy_question() -> None:
    """Three sources agree on question 0; source 0 is a coin flip on question 1 and theta should stop trusting it."""
    rng = np.random.default_rng(0)
    z = rng.random((600, 2)) < 0.4
    a0 = np.repeat(np.where(z, 0, 4)[..., None], 3, -1).astype(np.int8)
    flip = rng.random((600, 3)) < np.array([0.05, 0.05, 0.05])
    A = np.where(flip[:, None, :], 4 - a0, a0).astype(np.int8)
    A[:, 1, 0] = np.where(rng.random(600) < 0.5, 0, 4)
    p, sens, spec = reliability(A, 50, 5.0, [0.5, 0.99])
    assert np.allclose(p, 0.4, atol=0.06) and (sens[0] > 0.9).all() and (spec[0] > 0.9).all()
    assert sens[1, 0] + spec[1, 0] < 1.15 and sens[1, 1] > 0.9  # the coin-flip source is near 0.5 + 0.5
    ents = pl.DataFrame({"entity_id": range(2), "category": ["person"] * 2})
    qs = QS.head(2)
    llm = pl.DataFrame({"entity_id": [0, 0], "question_key": ["cat", "num"], "answer": np.array([0, 0], np.int8)})
    none = pl.DataFrame(schema={"entity_id": pl.Int32, "question_key": pl.String, "source": pl.String,
                                "answer": pl.Int8})
    cfg = {"unlabeled": 0.5, "na": 0.05, "wd_yes": 0.97, "wd_no": 0.03}
    th = assemble(ents, qs, none, [llm], RAW, cfg, (p, sens[:, :1], spec[:, :1]))
    assert th[0, 0] > 0.85 and abs(th[0, 1] - 0.4) < 0.15 and np.allclose(th[1], 0.5)  # yes from a coin flip ~ prior


def test_absent_means_no_only_for_flagged_templates() -> None:
    ents = pl.DataFrame({"entity_id": [0], "category": ["place"]})
    qs = pl.DataFrame({"question_key": ["cont|Q46", "mem|Q1065"], "template_id": ["cont", "mem"],
                       "kind": ["categorical"] * 2, "pid": ["P30", "P463"], "value_qid": ["Q46", "Q1065"],
                       "threshold": [None, None], "applies_to": [["place"]] * 2})
    facts = pl.DataFrame({"entity_id": [0, 0], "pid": ["P30", "P463"], "value_qid": ["Q15", "Q7184"],
                          "value_num": [None, None]}, schema_overrides={"value_num": pl.Float64})
    wd = wikidata_labels(ents, facts, qs, [{"id": "cont", "absent_means_no": True}, {"id": "mem"}])
    assert dict(zip(wd["question_key"], wd["source"], strict=True)) == {"cont|Q46": "wikidata",
                                                                       "mem|Q1065": "wikidata_absent"}
    assert (wd["answer"] == 4).all()


def test_overlapping_value_leaves_cell_unknown() -> None:
    """Americas on P30: no "no" for South or North America, still "no" for Europe; a direct hit stays yes (Russia)."""
    ents = pl.DataFrame({"entity_id": [0, 1], "category": ["place"] * 2})
    qs = pl.DataFrame({"question_key": ["sa", "na", "eu", "as"], "template_id": ["cont"] * 4,
                       "kind": ["categorical"] * 4, "pid": ["P30"] * 4, "value_qid": ["Q18", "Q49", "Q46", "Q48"],
                       "threshold": [None] * 4,
                       "applies_to": [["place"]] * 4})
    facts = pl.DataFrame({"entity_id": [0, 1, 1], "pid": ["P30"] * 3, "value_qid": ["Q828", "Q5401", "Q46"],
                          "value_num": [None] * 3}, schema_overrides={"value_num": pl.Float64})
    tm = [{"id": "cont", "pid": "P30", "absent_means_no": True,
           "overlaps": {"Q828": ["Q49", "Q18"], "Q5401": ["Q46", "Q48"]}}]
    wd = wikidata_labels(ents, facts, qs, tm)
    assert {(e, k): a for e, k, a in wd.select("entity_id", "question_key", "answer").iter_rows()} == {
        (0, "eu"): 4, (0, "as"): 4, (1, "eu"): 0, (1, "sa"): 4, (1, "na"): 4}


def test_manual_wikidata_emits_positive_only_thing_labels() -> None:
    ents = pl.DataFrame({"entity_id": [0, 1, 2], "category": ["thing", "thing", "person"]})
    qs = pl.DataFrame({"question_key": ["manual:is_fruit"], "template_id": ["manual_feature"], "kind": ["boolean"],
                       "pid": [None], "value_qid": [None], "threshold": [None], "applies_to": [["thing"]]},
                      schema_overrides={"pid": pl.String, "value_qid": pl.String, "threshold": pl.Float64})
    facts = pl.DataFrame({"entity_id": [0, 1, 2], "pid": ["P279", "P279", "P279"],
                          "value_qid": ["Q3314483", "Q11004", "Q3314483"], "value_num": [None, None, None]},
                         schema_overrides={"value_num": pl.Float64})
    wd = wikidata_labels(ents, facts, qs, [], {"manual:is_fruit": {"pids": ["P279"], "qids": ["Q3314483"]}})
    assert wd.to_dicts() == [{"entity_id": 0, "question_key": "manual:is_fruit", "source": "wikidata", "answer": 0}]
