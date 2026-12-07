"""Server: strict replay, guess/reject flow, idempotent finish, forgery rejected. Synthetic bundle, no corpus."""

import json
import uuid
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
from fastapi.testclient import TestClient

from aki.app.bundle import write
from aki.app.server import Bundle, Throttle, create_app, local_sink
from aki.model import engine as en


def client(tmp: Path, cap: int = 5, burst: int = 1000, deal: tuple[int, float] | None = None) -> TestClient:
    rng = np.random.default_rng(0)
    n, m = 8, 6
    ents = pl.DataFrame({"qid": [f"Q{k}" for k in range(n)], "label": [f"e{k}" for k in range(n)],
                         "description": ["d"] * n, "category": ["person", "place", "thing", "person"] * 2,
                         "sitelinks": [100 * (k + 1) for k in range(n)]})
    qs = pl.DataFrame({"question_key": [f"k{j}" for j in range(m)], "text": [f"q{j}?" for j in range(m)],
                       "applies_to": [["person"]] * 4 + [["thing"]] * 2})
    cfg = en.EngineConfig(tau_guess=0.99, t_max=3, max_guesses=2, extend=1)
    write(tmp / "b", ents, qs, rng.uniform(0.05, 0.95, (n, m)), np.full(n, -np.log(n)), {
        "version": "t1", "config_hash": "h", "engine": asdict(cfg), "deal_pool": ["Q1", "Q3", "Q5", "Q6"],
        "C": en.emission([[0.03, 0.04, 0.08, 0.15, 0.70], [0.70, 0.15, 0.08, 0.04, 0.03]], 1e-3).tolist()})
    return TestClient(create_app(Bundle.load(tmp / "b"), "test", *local_sink(tmp / "games", cap), Throttle(60, burst),
                                 deal))


def test_game_to_loss_logs_once_and_rejects_forgery(tmp_path: Path) -> None:
    c: Any = client(tmp_path)  # starlette's TestClient is untyped under pyright --strict
    assert c.post("/api/step", json={"events": []}).json()["kind"] == "c"
    events: list[dict[str, int | str]] = [{"kind": "c", "i": 0}]
    while (s := c.post("/api/step", json={"events": events}).json())["kind"] != "over":
        assert s["kind"] != "g" or str(s["qid"]).startswith("Q")  # card mode disables "yes" on a non-card guess
        events.append({"kind": "q", "i": s["i"], "a": 4} if s["kind"] == "q" else {"kind": "g", "i": s["i"]})
    assert sum(e["kind"] == "g" for e in events) == 2 and s["guesses_left"] == 0
    assert c.post("/api/finish", json={"game_id": str(uuid.uuid4()), "events": events, "won": True}).status_code == 422
    body = {"game_id": str(gid := uuid.uuid4()), "events": events, "won": False, "target_qid": "Q3"}
    assert c.post("/api/finish", json=body).json() == {"ok": True, "logged": True}
    assert c.post("/api/finish", json=body).json() == {"ok": True, "logged": True}
    doc = json.loads((tmp_path / "games" / f"{gid}.json").read_text())
    assert doc["target_qid"] == "Q3" and doc["model_version"] == "t1" and doc["events"][:2] == [
        {"c": "person"}, {"q": f"k{events[1]['i']}", "a": 4}]
    forged = [events[0], {"kind": "q", "i": (int(events[1]["i"]) + 1) % 6, "a": 0}]
    assert c.post("/api/step", json={"events": forged}).status_code == 422
    assert c.post("/api/step", json={"events": events[1:]}).status_code == 422  # category turn is mandatory
    assert c.post("/api/step", json={"events": [{"kind": "c", "i": 3}]}).status_code == 422
    assert c.post("/api/finish", json={**body, "target_qid": "Q99"}).status_code == 422


def test_card_mode_deals_held_out_and_checks_target(tmp_path: Path) -> None:
    c: Any = client(tmp_path, deal=(3, 0.7))
    gid = str(uuid.uuid4())
    d = c.get("/api/deal", params={"game_id": gid}).json()
    cards = [x["qid"] for x in d["cards"]]
    assert len(set(cards)) == 3 and set(cards) <= {"Q1", "Q3", "Q5", "Q6"}
    events = lost_game(c)
    body = {"game_id": gid, "events": events, "won": False, "mode": "card", "dealt": cards, "deal_token": d["token"],
            "redeals": 2}
    assert c.post("/api/finish", json={**body, "target_qid": "Q0"}).status_code == 422  # not a dealt card
    assert c.post("/api/finish", json={**body, "target_qid": cards[0], "dealt": [*cards[1:], "Q0"]}).status_code == 422
    assert c.post("/api/finish", json={**body, "target_qid": cards[0]}).json()["logged"]
    doc = json.loads((tmp_path / "games" / f"{gid}.json").read_text())
    assert doc["mode"] == "card" and doc["dealt"] == cards and doc["redeals"] == 2 and doc["target_qid"] == cards[0]
    assert client(tmp_path / "x").get("/api/deal", params={"game_id": gid}).status_code == 404


def test_free_mode_logs_unlisted_name(tmp_path: Path) -> None:
    c: Any = client(tmp_path)
    body = {"game_id": str(gid := uuid.uuid4()), "events": lost_game(c), "won": False, "target_name": " Ada Lovelace "}
    assert c.post("/api/finish", json=body).json()["logged"]
    doc = json.loads((tmp_path / "games" / f"{gid}.json").read_text())
    assert doc["target_name"] == "Ada Lovelace" and doc["target_qid"] is None and doc["mode"] == "free"


def test_static_page_served(tmp_path: Path) -> None:
    c: Any = client(tmp_path)
    r = c.get("/")
    assert r.status_code == 200 and "akinate" in r.text


def lost_game(c: Any) -> list[dict[str, int | str]]:
    events: list[dict[str, int | str]] = [{"kind": "c", "i": 0}]
    while (s := c.post("/api/step", json={"events": events}).json())["kind"] != "over":
        events.append({"kind": "q", "i": s["i"], "a": 4} if s["kind"] == "q" else {"kind": "g", "i": s["i"]})
    return events


def test_daily_cap_is_per_ip_and_rightmost_forwarded_for_wins(tmp_path: Path) -> None:
    c: Any = client(tmp_path, cap=2)
    ev = lost_game(c)

    def fin(xff: str) -> bool:
        body = {"game_id": str(uuid.uuid4()), "events": ev, "won": False}
        return c.post("/api/finish", json=body, headers={"x-forwarded-for": xff}).json()["logged"]
    assert [fin(f"{k}.0.0.1, 9.9.9.9") for k in range(3)] == [True, True, False]  # spoofed prefix ignored
    assert fin("8.8.8.8") and len(list((tmp_path / "games").iterdir())) == 3


def test_throttle_429s_past_burst(tmp_path: Path) -> None:
    c: Any = client(tmp_path, burst=3)
    codes = [c.get("/api/meta").status_code for _ in range(4)]
    assert codes == [200, 200, 200, 429]
    assert int(c.get("/api/meta").headers["retry-after"]) >= 1


def test_bundle_version_mismatch_and_target_name_resolution(tmp_path: Path) -> None:
    c: Any = client(tmp_path)
    assert c.post("/api/step", json={"events": [], "bundle_version": "old"}).status_code == 409
    assert c.post("/api/step", json={"events": [], "bundle_version": "t1"}).json()["version"] == "t1"
    ev = lost_game(c)
    assert c.post("/api/finish", json={"game_id": str(uuid.uuid4()), "events": ev, "won": False,
                                       "bundle_version": "old"}).status_code == 409
    gid1, gid2 = str(uuid.uuid4()), str(uuid.uuid4())
    r1 = c.post("/api/finish", json={"game_id": gid1, "events": ev, "won": False, "target_name": " e3 ",
                                     "bundle_version": "t1"})
    assert r1.json() == {"ok": True, "logged": True}
    d1 = json.loads((tmp_path / "games" / f"{gid1}.json").read_text())
    assert d1["target_qid"] == "Q3" and d1["target_name"] == "e3"
    assert c.post("/api/finish", json={"game_id": gid2, "events": ev, "won": False,
                                       "target_name": "Unlisted Thing", "bundle_version": "t1"}).json()["logged"]
    d2 = json.loads((tmp_path / "games" / f"{gid2}.json").read_text())
    assert d2["target_qid"] is None and d2["target_name"] == "Unlisted Thing"
