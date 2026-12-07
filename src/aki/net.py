"""HTTP shared by the Wikidata and Ollama clients: sha256-keyed JSON disk cache and jittered retries."""

import hashlib
import json
import random
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, cast

import httpx

RETRY_STATUS = frozenset({429, 500, 502, 503, 504})


def disk_cache(cache_dir: Path, key: str, fetch: Callable[[], Any]) -> Any:
    """JSON file at cache_dir/sha256(key).json; fetch() runs only on a miss and failures never cache."""
    path = cache_dir / f"{hashlib.sha256(key.encode()).hexdigest()}.json"
    if path.exists():
        return json.loads(path.read_text())
    data = fetch()
    tmp = path.with_suffix(f".{threading.get_ident()}.tmp")  # per-thread: concurrent identical keys can't clash
    tmp.write_text(json.dumps(data))
    tmp.replace(path)
    return data


def backoff_s(resp: httpx.Response | None, attempt: int, cap: float = 60.0) -> float:
    """Honor a numeric Retry-After up to cap; otherwise full-jitter exponential backoff bounded by cap."""
    ra = resp.headers.get("Retry-After", "") if resp is not None else ""
    return min(float(ra), cap) if ra.isdigit() else random.uniform(0, min(cap, 2.0**attempt))


def request_json(http: httpx.Client, method: str, url: str, retries: int, max_wait_s: float = 60.0, **kw: Any) -> Any:
    """Decoded JSON body. Retries transport errors, 429/5xx and MediaWiki's HTTP-200 {"error": ...} replies; other
    4xx raise at once."""
    for attempt in range(retries + 1):
        last, resp = attempt == retries, None
        try:
            resp = http.request(method, url, **kw)
            if resp.status_code not in RETRY_STATUS or last:
                data: Any = resp.raise_for_status().json()
                err = cast("dict[str, Any]", data).get("error") if isinstance(data, dict) else None
                if err is None:
                    return cast(Any, data)
                if last:
                    raise RuntimeError(f"{url} error: {err}")
        except httpx.TransportError:
            if last:
                raise
        time.sleep(backoff_s(resp, attempt, max_wait_s))
    raise AssertionError("unreachable")
