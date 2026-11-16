"""Corpus build: Wikidata editor notes ("use Q500 for the species") are stripped from descriptions."""

import polars as pl

from aki.data.pilot import EDITOR_NOTE


def test_editor_notes_stripped() -> None:
    d = pl.Series(["fruit (for Citrus limon use Q500)", "fruit, use Q13189 for the species",
                   "culinary ingredient (for the species use Q23400)", "city in Peru, capital of X",
                   "singer (born 1990)"])
    assert d.str.replace_all(EDITOR_NOTE, "").to_list() == ["fruit", "fruit", "culinary ingredient",
                                                             "city in Peru, capital of X", "singer (born 1990)"]
