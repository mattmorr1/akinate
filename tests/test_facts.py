import polars as pl
import pytest

from aki.data import facts
from aki.data.facts import UNITLESS, frac_year

P = "http://www.wikidata.org/entity/"


@pytest.mark.parametrize(
    ("ts", "prec", "want"),
    [
        ("1879-03-14T00:00:00Z", 11, 1879 + 72 / 365),
        ("1879-03-14T00:00:00Z", 9, 1879.0),
        ("-0099-07-12T00:00:00Z", 11, -99.0),  # Julius Caesar, 100 BCE in astronomical numbering
        ("1500-00-00T00:00:00Z", 7, 1500.0),
        ("2000-12-31T00:00:00Z", 11, 2000 + 365 / 366),
    ],
)
def test_frac_year(ts: str, prec: int, want: float) -> None:
    assert frac_year(ts, prec) == pytest.approx(want)


def test_quantity_units() -> None:
    row = {"prop": P + "P2048", "raw": "180", "unit": P + "Q174728"}  # centimetre
    assert facts.parse_row("quantity", {**row, "norm": "1.8"}) == [("P2048", None, 1.8)]
    assert facts.parse_row("quantity", row) == [], "unconvertible unit must be dropped, not stored raw"
    assert facts.parse_row("quantity", {**row, "unit": UNITLESS}) == [("P2048", None, 180.0)]


def test_best_rank_keeps_preferred_else_normal() -> None:
    df = pl.DataFrame(
        {"entity_id": [0, 0, 1, 1], "pid": ["P27"] * 4, "rank": ["preferred", "normal", "normal", "normal"]}
    )
    best = (pl.col("rank") == "preferred") | ~(pl.col("rank") == "preferred").any().over("entity_id", "pid")
    assert df.filter(best)["rank"].to_list() == ["preferred", "normal", "normal"]
