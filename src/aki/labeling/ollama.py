"""Ollama chat client (planning/02 §1): JSON-schema-constrained answers, disk-cached per (model digest, prompt)."""

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

from aki.data.wikidata import RETRY_STATUS, backoff_s, disk_cache

ANSWERS = ("yes", "probably", "unknown", "probably_not", "no")  # index = answer code in A


@dataclass(frozen=True, slots=True)
class OllamaConfig:
    host: str
    model: str
    cache_dir: Path
    options: dict[str, Any]
    timeout_s: float = 300.0
    max_retries: int = 4


def schema(keys: list[str]) -> dict[str, Any]:
    props = {k: {"type": "string", "enum": list(ANSWERS)} for k in keys}
    answers = {"type": "object", "properties": props, "required": keys}
    return {"type": "object", "properties": {"answers": answers}, "required": ["answers"]}


def parse(content: str, keys: list[str]) -> dict[str, int]:
    """Valid answers for the requested keys only; malformed JSON, unknown keys and bad values are dropped."""
    try:
        got = json.loads(content).get("answers", {})
    except (json.JSONDecodeError, AttributeError):
        return {}
    return {k: ANSWERS.index(got[k]) for k in keys if isinstance(got, dict) and got.get(k) in ANSWERS}


class Ollama:
    def __init__(self, cfg: OllamaConfig, client: httpx.Client | None = None) -> None:
        self.cfg = cfg
        cfg.cache_dir.mkdir(parents=True, exist_ok=True)
        self._http = client or httpx.Client(base_url=cfg.host, timeout=cfg.timeout_s)
        tags = self._post_retry("GET", "/api/tags")["models"]
        if (m := next((t for t in tags if t["name"] == cfg.model), None)) is None:
            raise ValueError(f"{cfg.model} not on {cfg.host}; have {[t['name'] for t in tags]}")
        self.digest: str = m["digest"]

    def _post_retry(self, method: str, url: str, **kw: Any) -> Any:
        for attempt in range(self.cfg.max_retries + 1):
            resp: httpx.Response | None = None
            try:
                resp = self._http.request(method, url, **kw)
                if resp.status_code not in RETRY_STATUS or attempt == self.cfg.max_retries:
                    return resp.raise_for_status().json()
            except httpx.TransportError:
                if attempt == self.cfg.max_retries:
                    raise
            time.sleep(backoff_s(resp, attempt))
        raise AssertionError("unreachable")

    def chat(self, system: str, user: str, keys: list[str], fmt: dict[str, Any] | None = None) -> str:
        """Raw JSON content of the reply; cached so a rerun makes zero LLM calls. fmt overrides the answer schema."""
        body = {"model": self.cfg.model, "stream": False, "think": False, "options": self.cfg.options,
                "format": fmt or schema(keys), "messages": [{"role": "system", "content": system},
                                                            {"role": "user", "content": user}]}
        key = json.dumps([self.digest, self.cfg.options, system, user, keys, *([fmt] if fmt else [])])
        fetch = lambda: self._post_retry("POST", "/api/chat", json=body)["message"]["content"]  # noqa: E731
        return disk_cache(self.cfg.cache_dir, key, fetch)

    def answer(self, system: str, user: str, keys: list[str]) -> dict[str, int]:
        return parse(self.chat(system, user, keys), keys)
