# AI was used to assist with code generation in this package.
"""Article text per entity for the player sim: QID -> enwiki title -> plain-text extract.
Responses cache under the player cache_dir, so player evals rebuild offline; `make articles` warms it."""

from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

import numpy as np
import polars as pl

from aki import config
from aki.data.wikidata import API, Wikidata, WikidataConfig

WIKI = "https://en.wikipedia.org/w/api.php"


def titles(wd: Wikidata, qids: Sequence[str]) -> dict[str, str]:
    """enwiki title per QID that has one; sorted chunks keep cache keys order-stable."""
    qs = sorted(qids)
    chunks = ["|".join(qs[i : i + 50]) for i in range(0, len(qs), 50)]  # wbgetentities caps ids at 50

    def run(ids: str) -> dict[str, dict[str, dict[str, dict[str, str]]]]:
        return wd.get(API, {"action": "wbgetentities", "ids": ids, "props": "sitelinks", "sitefilter": "enwiki",
                            "format": "json"})["entities"]
    with ThreadPoolExecutor(wd.cfg.max_workers) as ex:
        return {q: e["sitelinks"]["enwiki"]["title"] for es in ex.map(run, chunks) for q, e in es.items()
                if "enwiki" in e.get("sitelinks", {})}


def extract(wd: Wikidata, title: str) -> str:
    r = wd.get(WIKI, {"action": "query", "prop": "extracts", "explaintext": "1", "redirects": "1", "titles": title,
                      "format": "json", "formatversion": "2"})
    return str(r["query"]["pages"][0].get("extract", ""))


def articles(wd: Wikidata, qids: Sequence[str], fallback: Sequence[str] = ()) -> dict[str, str]:
    """Full plain text per QID. A QID without an enwiki sitelink reads the article titled like its fallback name
    (a fruit item's text lives on the species: lemon -> "Lemon"); still missing QIDs are absent."""
    t = titles(wd, qids)
    t |= {q: f[:1].upper() + f[1:] for q, f in zip(qids, fallback, strict=False) if q not in t}
    with ThreadPoolExecutor(wd.cfg.max_workers) as ex:
        return dict(zip(t, ex.map(extract, [wd] * len(t), t.values()), strict=True))


def client() -> Wikidata:
    wcfg, pcfg = config.load("wikidata.yaml"), config.load("eval.yaml")["player"]
    return Wikidata(replace(WikidataConfig.from_dict(wcfg, config.ROOT), cache_dir=config.ROOT / pcfg["cache_dir"]))


def main() -> None:
    ents = pl.read_parquet(config.ROOT / config.load("model.yaml")["corpus_dir"] / "entities.parquet")
    arts = articles(client(), ents["qid"].to_list(), ents["label"].to_list())
    budget = config.load("eval.yaml")["player"]["article_chars"]
    n = np.array([len(arts.get(q, "")) for q in ents["qid"]])
    print(f"articles: {(n > 0).sum()}/{len(n)}; median {int(np.median(n[n > 0]))} chars; over budget {budget}: "
          f"{(n > budget).mean():.0%}")
    for c in ents["category"].unique(maintain_order=True):
        m = (ents["category"] == c).to_numpy()
        print(f"  {c:7} n={m.sum():4} missing={(n[m] == 0).sum():3} "
              f"under 2k chars={((n[m] > 0) & (n[m] < 2000)).sum():3} median={int(np.median(n[m]))}")


if __name__ == "__main__":
    main()
