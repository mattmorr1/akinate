"""Adjudicated labels: valid rows get the judge's source; bad keys, codes, duplicates, inapplicable cells raise."""

import polars as pl
import pytest

from aki.labeling.adjudicate import load

ENTS = pl.DataFrame({"entity_id": pl.Series([0, 1], dtype=pl.Int32), "qid": ["Q10", "Q11"],
                     "category": ["person", "thing"]})
QS = pl.DataFrame({"question_key": ["p", "t"], "applies_to": [["person"], ["thing"]]})


def frame(rows: list[tuple[int, str, int]]) -> pl.DataFrame:
    return pl.DataFrame([(f"Q{10 + e}", k, a) for e, k, a in rows], schema=["qid", "question_key", "answer"],
                        orient="row")


def test_valid_rows_get_source() -> None:
    df = load(frame([(1, "t", 4), (0, "p", 0)]), ENTS, QS, "judge:x")
    assert df.rows() == [(0, "p", 0, "judge:x"), (1, "t", 4, "judge:x")]


@pytest.mark.parametrize("rows", [[(2, "p", 0)], [(0, "zz", 0)], [(0, "p", 5)], [(0, "p", 0), (0, "p", 4)],
                                  [(0, "t", 0)]])
def test_bad_rows_raise(rows: list[tuple[int, str, int]]) -> None:
    with pytest.raises(ValueError):
        load(frame(rows), ENTS, QS, "judge:x")
