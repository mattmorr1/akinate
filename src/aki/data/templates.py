# AI was used to assist with code generation in this package.
"""Template engine: facts + templates.yaml -> question rows. Thresholds are rounded to
human-friendly values before anything else uses them, so question text and labeling logic agree."""

import math
from datetime import UTC, datetime
from typing import Any

import polars as pl

type Q = dict[str, Any]

SCALES = ((1e9, "billion"), (1e6, "million"))
THE = ("United ", "Republic ", "Kingdom ", "Netherlands", "Philippines", "Czech Republic", "Democratic ", "People's ")


def article(word: str) -> str:
    # ponytail: first-letter vowel rule plus 'yoo'-sound prefixes; still misses "an hour".
    return "an" if word[:1].lower() in "aeiou" and not word.lower().startswith(("uni", "eu", "use", "one")) else "a"


def definite(name: str) -> str:
    """'the ' for country names that take it in English ('the United Kingdom'); else ''."""
    return "the " if name.startswith(THE) else ""


def round_threshold(x: float, how: str) -> float:
    """year: nearest 10 (nearest 100 before 1500). decimal: nearest 0.05. count: nearest 1-2-5 step."""
    if how == "decimal":
        return round(round(x / 0.05) * 0.05, 2)
    if how == "year":
        step = 10 if x >= 1500 else 100
        return float(round(x / step) * step)
    mag = 10 ** math.floor(math.log10(x))
    return float(min((1, 2, 5, 10), key=lambda s: abs(x - s * mag)) * mag)


def threshold_label(x: float, how: str) -> str:
    if how == "decimal":
        return f"{x:g}"
    if how == "year":
        return f"{int(x)}" if x >= 1 else f"{1 - int(x)} BC"
    return next((f"{x / div:g} {word}" for div, word in SCALES if x >= div), f"{int(x):,}")


def check_sensitive(templates: list[Q], sensitive: list[str]) -> None:
    if bad := [t["id"] for t in templates if t.get("pid") in sensitive]:
        raise ValueError(f"templates use sensitive properties: {bad}")


def _q(t: Q, text: str, value_qid: str | None = None, threshold: float | None = None) -> Q:
    key = "|".join([t["id"], t.get("pid") or "", value_qid or "", "" if threshold is None else f"{threshold:g}"])
    return {"question_key": key, "text": text, "kind": t["kind"], "template_id": t["id"], "pid": t.get("pid"),
            "value_qid": value_qid, "threshold": threshold, "applies_to": t["applies_to"],
            "source": "wikidata_template"}


def build(templates: list[Q], entities: pl.DataFrame, facts: pl.DataFrame, value_labels: dict[str, str],
          overrides: dict[str, Q]) -> list[Q]:
    out: list[Q] = []
    for t in templates:
        ids = entities.filter(pl.col("category").is_in(t["applies_to"]))["entity_id"]
        f = facts.filter(pl.col("pid") == t["pid"], pl.col("entity_id").is_in(ids.implode()))
        match t["kind"]:
            case "categorical":
                sel = {**t["value_selection"], **overrides.get(t["id"], {})}
                support = (f.group_by("value_qid").agg(pl.col("entity_id").n_unique().alias("n"))
                           .filter(pl.col("n") >= sel["min_support"],
                                   pl.col("n") <= sel["max_support_frac"] * len(ids))
                           .sort(["n", "value_qid"], descending=[True, False]).head(sel["max_values"]))
                for v in support["value_qid"]:
                    if (lab := value_labels.get(v)) is None:
                        raise KeyError(f"{t['id']}: no English label for {v}")
                    out.append(_q(t, t["text"].format(a=article(lab), the=definite(lab), value_label=lab), value_qid=v))
            case "numeric":
                th = {**t["thresholds"], **overrides.get(t["id"], {})}
                vals = f.group_by("entity_id").agg(pl.col("value_num").median())["value_num"]
                if th["transform"] == "log10":
                    vals = vals.filter(vals > 0).log10()
                qs: list[float | None] = [vals.quantile(i / th["quantiles"]) for i in range(1, th["quantiles"])]
                raw = [10**q if th["transform"] == "log10" else q for q in qs if q is not None]
                scale = t.get("label_scale", 1)
                out += [_q(t, t["text"].format(threshold_label=threshold_label(x * scale, th["round"])), threshold=x)
                        for x in sorted({round_threshold(r, th["round"]) for r in raw})]
            case "boolean":
                out.append(_q(t, t["text"]))
            case k:
                raise ValueError(f"{t['id']}: unknown kind {k}")
    seen: set[str] = set()  # a closed class can restate a derived boolean ('a capital city'); first one wins
    return [q for q in out if not (q["text"] in seen or seen.add(q["text"]))]


def manual(rows: list[Q]) -> list[Q]:
    return [{"question_key": f"manual:{r['slug']}", "text": r["text"], "kind": "boolean", "template_id": r["group"],
             "pid": None, "value_qid": None, "threshold": None, "applies_to": r["applies_to"], "source": "manual"}
            for r in rows]


def stamp(rows: list[Q], now: datetime | None = None) -> pl.DataFrame:
    """Assign dense question_id in input order; reject duplicate keys or texts."""
    df = pl.DataFrame(rows, infer_schema_length=None).with_row_index("question_id").with_columns(
        pl.lit(now or datetime.now(UTC)).alias("created_at"))
    for col in ("question_key", "text"):
        if (dup := df.filter(pl.col(col).is_duplicated())).height:
            raise ValueError(f"duplicate {col}: {dup[col].unique().to_list()}")
    return df
