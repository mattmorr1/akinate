# AI was used to assist with code generation in this package.
"""Wikidata client: SPARQL and wbsearchentities behind a disk cache whose keys are
whitespace-normalized and endpoint-free, so reformatting a query or switching to QLever reuses the response."""

import json
from collections.abc import Callable, Iterable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

from aki.net import disk_cache, request_json

ENDPOINTS = {
    "wdqs": "https://query.wikidata.org/sparql",
    "qlever": "https://qlever.dev/api/wikidata",
}
API = "https://www.wikidata.org/w/api.php"
# WDQS predefines these; QLever does not, so every query carries them.
PREFIXES = """PREFIX wd: <http://www.wikidata.org/entity/>
PREFIX wdt: <http://www.wikidata.org/prop/direct/>
PREFIX wikibase: <http://wikiba.se/ontology#>
PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>
PREFIX schema: <http://schema.org/>
"""
ENTITY = "http://www.wikidata.org/entity/"

type Row = dict[str, str]


@dataclass(frozen=True, slots=True)
class WikidataConfig:
    user_agent: str
    cache_dir: Path
    endpoint: str = "wdqs"
    max_workers: int = 4
    max_retries: int = 6
    timeout_s: float = 65.0
    max_wait_s: float = 60.0
    batch_size: int = 200

    @classmethod
    def from_dict(cls, d: dict[str, Any], root: Path) -> "WikidataConfig":
        keys = {"user_agent", "endpoint", "max_workers", "max_retries", "timeout_s", "max_wait_s", "batch_size"}
        return cls(cache_dir=root / d["cache_dir"], **{k: d[k] for k in keys if k in d})


def qid(iri: str) -> str:
    return iri.removeprefix(ENTITY)


def values(qids: Iterable[str]) -> str:
    return " ".join(f"wd:{q}" for q in qids)


class Wikidata:
    def __init__(self, cfg: WikidataConfig, client: httpx.Client | None = None) -> None:
        self.cfg = cfg
        cfg.cache_dir.mkdir(parents=True, exist_ok=True)
        self._http = client or httpx.Client(headers={"User-Agent": cfg.user_agent}, timeout=cfg.timeout_s,
                                            limits=httpx.Limits(max_connections=cfg.max_workers))

    def _cached(self, key: str, fetch: Callable[[], Any]) -> Any:
        return disk_cache(self.cfg.cache_dir, key, fetch)

    def _request(self, method: str, url: str, **kw: Any) -> Any:
        return request_json(self._http, method, url, self.cfg.max_retries, self.cfg.max_wait_s, **kw)

    def sparql(self, query: str) -> list[Row]:
        """Run a SELECT query; returns bindings flattened to {var: lexical value}."""
        query = PREFIXES + query
        fetch = lambda: self._request("POST", ENDPOINTS[self.cfg.endpoint], data={"query": query},  # noqa: E731
                                      headers={"Accept": "application/sparql-results+json"})
        raw = self._cached(" ".join(query.split()), fetch)
        return [{k: v["value"] for k, v in b.items()} for b in raw["results"]["bindings"]]

    def sparql_batched(self, template: Callable[[str], str], qids: Sequence[str]) -> list[Row]:
        """template(values_clause) -> query; one query per batch_size QIDs, max_workers in flight."""
        def run(chunk: Sequence[str]) -> list[Row]:
            return self.sparql(template(values(chunk)))

        chunks = [qids[i : i + self.cfg.batch_size] for i in range(0, len(qids), self.cfg.batch_size)]
        with ThreadPoolExecutor(self.cfg.max_workers) as ex:
            return [r for rows in ex.map(run, chunks) for r in rows]

    def get(self, url: str, params: dict[str, str]) -> Any:
        """Cached GET on a MediaWiki API (Wikidata, Wikipedia); same retries and error checks as sparql."""
        return self._cached(f"get:{url}:" + json.dumps(params, sort_keys=True),
                            lambda: self._request("GET", url, params=params))

    def search_entities(self, label: str, limit: int = 7) -> list[dict[str, Any]]:
        params = {"action": "wbsearchentities", "search": label, "language": "en", "uselang": "en",
                  "type": "item", "limit": str(limit), "format": "json"}
        return self._cached("search:" + json.dumps(params, sort_keys=True),
                            lambda: self._request("GET", API, params=params))["search"]

    def search_many(self, labels: Sequence[str], limit: int = 7) -> list[list[dict[str, Any]]]:
        def run(label: str) -> list[dict[str, Any]]:
            return self.search_entities(label, limit)

        with ThreadPoolExecutor(self.cfg.max_workers) as ex:
            return list(ex.map(run, labels))
