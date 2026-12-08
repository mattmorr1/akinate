# AI was used to assist with code generation in this package.
"""Ollama chat client: JSON-schema-constrained answers, disk-cached per (model digest, prompt)."""

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

from aki import config
from aki.net import disk_cache, request_json

ANSWERS = ("yes", "probably", "unknown", "probably_not", "no")  # index = answer code in A


@dataclass(frozen=True, slots=True)
class OllamaConfig:
    host: str
    model: str
    cache_dir: Path
    options: dict[str, Any]
    timeout_s: float = 300.0
    max_retries: int = 4

    @classmethod
    def from_cfg(cls, lab: dict[str, Any], model: str, **over: Any) -> "OllamaConfig":
        """labeling.yaml connection settings for `model`; `over` replaces fields whole (merge options before)."""
        kw: dict[str, Any] = {"host": os.environ.get("AKI_OLLAMA_HOST", lab["host"]), "model": model,
                              "cache_dir": config.ROOT / lab["cache_dir"], "options": lab["options"],
                              "timeout_s": lab["timeout_s"], **over}
        return cls(**kw)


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
        tags = request_json(self._http, "GET", "/api/tags", cfg.max_retries)["models"]
        if (m := next((t for t in tags if t["name"] == cfg.model), None)) is None:
            raise ValueError(f"{cfg.model} not on {cfg.host}; have {[t['name'] for t in tags]}")
        self.digest: str = m["digest"]

    def chat(self, system: str, user: str, keys: list[str], fmt: dict[str, Any] | None = None) -> str:
        """Raw JSON content of the reply; cached so a rerun makes zero LLM calls. fmt overrides the answer schema."""
        body = {"model": self.cfg.model, "stream": False, "think": False, "options": self.cfg.options,
                "format": fmt or schema(keys), "messages": [{"role": "system", "content": system},
                                                            {"role": "user", "content": user}]}
        key = json.dumps([self.digest, self.cfg.options, system, user, keys, *([fmt] if fmt else [])])
        return disk_cache(self.cfg.cache_dir, key, lambda: request_json(
            self._http, "POST", "/api/chat", self.cfg.max_retries, json=body)["message"]["content"])

    def answer(self, system: str, user: str, keys: list[str]) -> dict[str, int]:
        return parse(self.chat(system, user, keys), keys)
