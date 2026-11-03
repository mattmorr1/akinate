import polars as pl
import pytest

from aki.data import templates as t


def test_articles() -> None:
    assert [t.article(w) for w in ("actor", "writer")] == ["an", "a"]
    assert [t.definite(w) for w in ("United Kingdom", "France")] == ["the ", ""]


@pytest.mark.parametrize(
    ("x", "how", "rounded", "label"),
    [
        (1947.3, "year", 1950.0, "1950"),
        (1234.0, "year", 1200.0, "1200"),
        (-99.0, "year", -100.0, "101 BC"),
        (1.3e7, "count", 1e7, "10 million"),
        (3.6e6, "count", 5e6, "5 million"),
        (240_000.0, "count", 200_000.0, "200,000"),
    ],
)
def test_threshold_rounding(x: float, how: str, rounded: float, label: str) -> None:
    assert t.round_threshold(x, how) == rounded
    assert t.threshold_label(rounded, how) == label


def test_sensitive_rejected() -> None:
    with pytest.raises(ValueError, match="sensitive"):
        t.check_sensitive([{"id": "religion", "pid": "P140"}], ["P140"])


def test_categorical_support_filter() -> None:
    ents = pl.DataFrame({"entity_id": range(4), "category": ["person"] * 4})
    facts = pl.DataFrame(
        {
            "entity_id": [0, 1, 2, 3, 0],
            "pid": ["P106"] * 5,
            "value_qid": ["Qa", "Qa", "Qb", "Qb", "Qc"],
            "value_num": [None] * 5,
        }
    )
    tmpl = [
        {
            "id": "occ",
            "pid": "P106",
            "kind": "categorical",
            "applies_to": ["person"],
            "text": "{a} {value_label}?",
            "value_selection": {"min_support": 2, "max_support_frac": 0.5, "max_values": 5},
        }
    ]
    qs = t.build(tmpl, ents, facts, {"Qa": "actor", "Qb": "writer"}, {})
    assert [q["text"] for q in qs] == ["an actor?", "a writer?"]  # Qc below min_support


def test_stamp_rejects_duplicates() -> None:
    row = t.manual([{"slug": "x", "group": "g", "applies_to": ["thing"], "text": "Is it?"}])[0]
    with pytest.raises(ValueError, match="duplicate"):
        t.stamp([row, {**row, "question_key": "manual:y"}])


def test_decimal_threshold() -> None:
    assert t.round_threshold(1.8263, "decimal") == 1.85 and t.threshold_label(1.85, "decimal") == "1.85"
