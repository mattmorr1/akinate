import json
import math
from typing import Any

from aki.report import rows_json


def test_rows_json_round_trips_one_line_per_row() -> None:
    d: dict[str, Any] = {"provenance": {"git_sha": "abc"}, "test": [{"a": 1, "b": math.nan}, {"a": 2, "b": 0.5}],
         "scaling": [], "ids": ["Q1", "Q2"]}
    s = rows_json(d)
    back = json.loads(s)
    assert list(back) == list(d) and back["test"][1] == d["test"][1] and back["ids"] == d["ids"]
    assert math.isnan(back["test"][0]["b"])
    assert s.count("\n") == 1 + len(d) + 2 + len(d["test"])
