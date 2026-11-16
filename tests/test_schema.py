"""Label and theta artifacts are bound to the ordered QID list: reorders and replaced entities are refused."""

from pathlib import Path

import numpy as np
import polars as pl
import pytest

from aki.data import schema

ENTS = pl.DataFrame({"qid": ["Q1", "Q2"]})
LAB = pl.DataFrame({"entity_id": [0], "question_key": ["k"], "source": ["s"], "answer": [0]})


@pytest.mark.parametrize("later", [["Q1", "Q2"], ["Q2", "Q1"], ["Q1", "Q3"]])
def test_labels_bound_to_qid_order(tmp_path: Path, later: list[str]) -> None:
    schema.write(LAB, p := tmp_path / "labels_x.parquet", schema.LABELS, entities_sha256=schema.corpus_sha(ENTS))
    if later == ENTS["qid"].to_list():
        assert schema.read_labels(p, pl.DataFrame({"qid": later})).height == 1
    else:
        with pytest.raises(ValueError, match="another entity list"):
            schema.read_labels(p, pl.DataFrame({"qid": later}))


def test_unstamped_labels_and_theta_refused(tmp_path: Path) -> None:
    schema.write(LAB, p := tmp_path / "labels_x.parquet", schema.LABELS)
    with pytest.raises(ValueError, match="missing"):
        schema.read_labels(p, ENTS)
    np.save(tmp_path / "theta.npy", np.zeros((2, 1), np.float32))
    with pytest.raises(ValueError, match="missing"):
        schema.load_theta(tmp_path, ENTS)
    schema.save_theta(tmp_path, np.ones((2, 1), np.float32), ENTS)
    assert schema.load_theta(tmp_path, ENTS).sum() == 2
