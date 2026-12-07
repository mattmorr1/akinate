"""Wikidata client: cached reruns make zero network calls; retry honors Retry-After; failures never cache."""

from collections.abc import Callable
from pathlib import Path

import httpx
import pytest

from aki import net
from aki.data.wikidata import Wikidata, WikidataConfig

RESP = {"results": {"bindings": [{"item": {"type": "uri", "value": "http://www.wikidata.org/entity/Q42"}}]}}
Q = "SELECT ?item {}"


def client(handler: Callable[[httpx.Request], httpx.Response]) -> httpx.Client:
    return httpx.Client(transport=httpx.MockTransport(handler))


def test_cached_rerun_makes_no_network_calls(tmp_path: Path) -> None:
    cfg = WikidataConfig(user_agent="test", cache_dir=tmp_path)
    calls: list[httpx.Request] = []

    def online(r: httpx.Request) -> httpx.Response:
        calls.append(r)
        return httpx.Response(200, json=RESP)

    def offline(_: httpx.Request) -> httpx.Response:
        raise AssertionError("network call on cached query")

    first = Wikidata(cfg, client(online)).sparql(Q)
    assert first == [{"item": "http://www.wikidata.org/entity/Q42"}]
    assert Wikidata(cfg, client(offline)).sparql(Q) == first and len(calls) == 1


def test_retry_after_then_success(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    slept: list[float] = []
    monkeypatch.setattr(net.time, "sleep", slept.append)
    replies = iter([httpx.Response(429, headers={"Retry-After": "3"}), httpx.Response(503),
                    httpx.Response(200, json=RESP)])
    wd = Wikidata(WikidataConfig(user_agent="t", cache_dir=tmp_path), client(lambda _: next(replies)))
    assert len(wd.sparql(Q)) == 1
    assert slept[0] == 3.0 and 0 <= slept[1] <= 2.0


def test_retry_after_is_capped(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    slept: list[float] = []
    monkeypatch.setattr(net.time, "sleep", slept.append)
    replies = iter([httpx.Response(429, headers={"Retry-After": "86400"}), httpx.Response(200, json=RESP)])
    wd = Wikidata(WikidataConfig(user_agent="t", cache_dir=tmp_path, max_wait_s=5.0), client(lambda _: next(replies)))
    assert len(wd.sparql(Q)) == 1 and slept == [5.0]


def test_gives_up_after_max_retries(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def no_sleep(_: float) -> None:
        return None

    monkeypatch.setattr(net.time, "sleep", no_sleep)
    cfg = WikidataConfig(user_agent="t", cache_dir=tmp_path, max_retries=2)
    wd = Wikidata(cfg, client(lambda _: httpx.Response(500)))
    with pytest.raises(httpx.HTTPStatusError):
        wd.sparql(Q)
    assert not list(tmp_path.glob("*.json")), "failed responses must not be cached"


def test_cache_key_ignores_whitespace(tmp_path: Path) -> None:
    cfg = WikidataConfig(user_agent="t", cache_dir=tmp_path)
    Wikidata(cfg, client(lambda _: httpx.Response(200, json=RESP))).sparql("SELECT ?item\n   {}")

    def offline(_: httpx.Request) -> httpx.Response:
        raise AssertionError("whitespace change caused a cache miss")

    assert Wikidata(cfg, client(offline)).sparql(Q)


def test_api_error_body_is_retried_not_cached(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(net.time, "sleep", lambda _s: None)  # pyright: ignore[reportUnknownLambdaType, reportUnknownArgumentType]
    busy = {"error": {"code": "cirrussearch-too-busy-error"}}
    replies = iter([httpx.Response(200, json=busy), httpx.Response(200, json={"search": [{"id": "Q1"}]})])
    wd = Wikidata(WikidataConfig(user_agent="test", cache_dir=tmp_path), client(lambda _: next(replies)))
    assert wd.search_entities("x") == [{"id": "Q1"}]
    always = Wikidata(WikidataConfig(user_agent="t", cache_dir=tmp_path / "b", max_retries=1),
                      client(lambda _: httpx.Response(200, json=busy)))
    with pytest.raises(RuntimeError):
        always.search_entities("y")
    assert not list((tmp_path / "b").glob("*.json"))
