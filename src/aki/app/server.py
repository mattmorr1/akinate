"""Stateless game API (A-02): the client holds the transcript and every request replays it under the engine.

Replay is strict: each event must be exactly what the engine would have asked or guessed under this bundle, so a
logged game is one the model really played. Per-IP limits come from configs/serving.yaml. Env: AKI_BUNDLE (dir),
AKI_COHORT, AKI_FIRESTORE (collection; unset = local JSON under AKI_GAMES_DIR). Run: `make serve` or `make deploy`.
"""

import hashlib
import hmac
import json
import math
import os
import secrets
import threading
import time
from collections.abc import Callable
from contextlib import suppress
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Any, Literal
from uuid import UUID

import numpy as np
import numpy.typing as npt
import polars as pl
from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from aki import config
from aki.data.schema import CATEGORIES, category_codes
from aki.model import engine as en

type Put = Callable[[str, dict[str, Any], str], bool]  # (game_id, doc, quota key) -> logged
STATIC = Path(__file__).parent / "static"


@dataclass(frozen=True, slots=True)
class Bundle:
    manifest: dict[str, Any]
    ents: pl.DataFrame
    qs: pl.DataFrame
    theta: en.F64
    h: en.F64
    C: en.F64
    lp: en.F64
    cfg: en.EngineConfig
    cat: npt.NDArray[np.int64]
    masks: en.Masks  # None for bundles built before masks (v1)

    @classmethod
    def load(cls, d: Path) -> "Bundle":
        man = json.loads((d / "manifest.json").read_text())
        theta, C = np.load(d / "theta.npy").astype(np.float64), np.asarray(man["C"], np.float64)
        ents, qs = pl.read_parquet(d / "entities.parquet"), pl.read_parquet(d / "questions.parquet")
        cat = category_codes(ents)
        mk = (en.masks(qs["applies_to"].to_list(), CATEGORIES, theta, cat, man["masks"]) if man.get("masks")
              else None)  # v1 bundles have no masks and no applies_to
        return cls(man, ents, qs, theta, en.h_theta(theta, C), C, np.load(d / "log_prior.npy"),
                   en.EngineConfig.from_dict(man["engine"]), cat, mk)


class Ev(BaseModel):
    kind: Literal["c", "q", "g"]  # c = category i (first event); q = question i answered a; g = guess i rejected
    i: int = Field(ge=0)
    a: int = Field(0, ge=0, le=4)


class Step(BaseModel):
    events: list[Ev] = Field(max_length=256)


class Finish(Step):
    game_id: UUID
    won: bool
    target_qid: str | None = None


type Kind = Literal["c", "q", "g", "over"]


def action(b: Bundle, g: en.Game) -> tuple[Kind, int]:
    """Next engine move; for "c" the index is the player's to choose, so it is -1 here."""
    if g.category < 0:
        return "c", -1
    if g.guesses_left == 0:
        return "over", -1
    e = en.eig(g, b.theta, b.h, b.C)
    return ("g", i) if (i := en.maybe_guess(g, float(e.max()), b.cfg)) is not None else ("q", int(e.argmax()))


def replay(b: Bundle, events: list[Ev]) -> tuple[en.Game, tuple[Kind, int]]:
    g = en.new_game(b.lp, b.theta.shape[1], b.cfg)
    for k, ev in enumerate(events):
        nxt = action(b, g)
        if nxt[0] == "c" == ev.kind and ev.i < len(CATEGORIES):
            en.observe_category(g, b.cat, ev.i, len(CATEGORIES), b.cfg.p_cat)
            if b.masks:
                en.block(g, ~b.masks[0][ev.i])
            continue
        if nxt != (ev.kind, ev.i):
            raise HTTPException(422, f"event {k} is {(ev.kind, ev.i)}, engine expected {nxt}")
        en.observe(g, b.theta, b.C, ev.i, ev.a) if ev.kind == "q" else en.reject(g, ev.i, b.cfg)
        if b.masks and ev.kind == "q":
            en.block(g, b.masks[1][ev.i])
    return g, action(b, g)


class Throttle:
    """Token bucket per key: `per_min` sustained, `burst` peak. Returns 0 if allowed, else seconds until a token."""

    def __init__(self, per_min: float, burst: int) -> None:
        self.rate, self.burst, self.lock = per_min / 60, burst, threading.Lock()
        self.b: dict[str, tuple[float, float]] = {}

    def __call__(self, key: str) -> float:
        now = time.monotonic()
        with self.lock:
            tok, t = self.b.get(key, (float(self.burst), now))
            tok = min(self.burst, tok + (now - t) * self.rate)
            if len(self.b) > 50_000:  # ponytail: crude bound vs IP-rotating bots (resets everyone); LRU if it matters
                self.b.clear()
            self.b[key] = (tok - 1, now) if tok >= 1 else (tok, now)
            return 0.0 if tok >= 1 else (1 - tok) / self.rate


def client_ip(r: Request) -> str:
    """Google's front end appends the real client to X-Forwarded-For; earlier entries are client-supplied."""
    xff = r.headers.get("x-forwarded-for", "")
    return xff.rsplit(",", 1)[-1].strip() or (r.client.host if r.client else "unknown")


def local_sink(d: Path, cap: int) -> tuple[str, Put]:
    d.mkdir(parents=True, exist_ok=True)
    counts, lock = dict[str, int](), threading.Lock()

    def put(gid: str, doc: dict[str, Any], key: str) -> bool:
        with lock:
            if (p := d / f"{gid}.json").exists():  # game_id = idempotency key: a retried finish is a no-op
                return True
            if counts.get(key, 0) >= cap:
                return False
            counts[key] = counts.get(key, 0) + 1
            p.write_text(json.dumps(doc))
            return True
    return "local", put


def firestore_sink(collection: str, cap: int) -> tuple[str, Put]:
    """Game doc and per-IP-day counter commit in one transaction; the salt lives in Firestore, never in the repo."""
    from google.api_core.exceptions import AlreadyExists
    from google.cloud import firestore

    db = firestore.Client()
    games, quota, salt_ref = db.collection(collection), db.collection(f"{collection}_quota"), db.document("config/salt")
    with suppress(AlreadyExists):  # first instance ever creates it; every later one reads the same salt
        salt_ref.create({"salt": secrets.token_hex(32)})
    salt: str = salt_ref.get().get("salt")

    @firestore.transactional
    def txn(t: Any, gid: str, doc: dict[str, Any], key: str) -> bool:
        g, q = games.document(gid), quota.document(key)
        if g.get(transaction=t).exists:
            return True
        n = int((s.to_dict() or {}).get("n", 0)) if (s := q.get(transaction=t)).exists else 0
        if n >= cap:
            return False
        t.set(q, {"n": n + 1})
        t.create(g, doc)
        return True
    return salt, lambda gid, doc, key: bool(txn(db.transaction(), gid, doc, key))


def create_app(b: Bundle, cohort: str, salt: str, put: Put, throttle: Throttle) -> FastAPI:
    app = FastAPI(title="akinate", docs_url=None, redoc_url=None)
    app.add_middleware(GZipMiddleware)
    qid, label = b.ents["qid"].to_list(), b.ents["label"].to_list()
    qkey, qtext, desc = b.qs["question_key"].to_list(), b.qs["text"].to_list(), b.ents["description"].to_list()
    known = set(qid)

    def limit(request: Request) -> str:
        if (wait := throttle(ip := client_ip(request))) > 0:
            raise HTTPException(429, "too many requests", headers={"Retry-After": str(math.ceil(wait))})
        return ip

    @app.get("/api/meta", dependencies=[Depends(limit)])
    def meta() -> dict[str, Any]:
        ents = sorted(zip(label, desc, qid, strict=True))
        return {"version": b.manifest["version"], "cohort": cohort, "entities": ents}

    @app.post("/api/step", dependencies=[Depends(limit)])
    def step(req: Step) -> dict[str, Any]:
        g, (kind, i) = replay(b, req.events)
        out: dict[str, Any] = {"kind": kind, "i": i, "turn": g.turn, "t_max": g.t_max,
                               "guesses_left": g.guesses_left}
        if kind == "c":
            out["options"] = CATEGORIES
        elif kind == "q":
            out["text"] = qtext[i]
        elif kind == "g":
            out |= {"label": label[i], "description": desc[i]}
        return out

    @app.post("/api/finish")
    def finish(req: Finish, ip: Annotated[str, Depends(limit)]) -> dict[str, bool]:
        g, (kind, i) = replay(b, req.events)
        if kind != ("g" if req.won else "over"):
            raise HTTPException(422, f"won={req.won} but the engine is at {kind}")
        if not req.won and req.target_qid is not None and req.target_qid not in known:
            raise HTTPException(422, f"unknown target_qid {req.target_qid}")
        h = hmac.new(salt.encode(), ip.encode(), hashlib.sha256).hexdigest()[:32]
        day = datetime.now(UTC).date().isoformat()
        logged = put(str(req.game_id), {
            "game_id": str(req.game_id), "ip_hash": h, "model_version": b.manifest["version"],
            "config_hash": b.manifest["config_hash"], "cohort": cohort, "won": req.won,
            "target_qid": qid[i] if req.won else req.target_qid, "n_questions": g.turn,
            "events": [{"c": CATEGORIES[e.i]} if e.kind == "c" else {"q": qkey[e.i], "a": e.a} if e.kind == "q"
                       else {"g": qid[e.i]} for e in req.events],
            "created_at": datetime.now(UTC).isoformat()}, f"{h}_{day}")
        return {"ok": True, "logged": logged}

    app.mount("/", StaticFiles(directory=STATIC, html=True), name="static")
    return app


def from_env() -> FastAPI:
    s = config.load("serving.yaml")
    salt, put = firestore_sink(c, s["games_per_day"]) if (c := os.environ.get("AKI_FIRESTORE")) else local_sink(
        Path(os.environ.get("AKI_GAMES_DIR", config.ROOT / "data/games")), s["games_per_day"])
    return create_app(Bundle.load(Path(os.environ["AKI_BUNDLE"])), os.environ.get("AKI_COHORT", "dev"), salt, put,
                      Throttle(s["rate"]["per_min"], s["rate"]["burst"]))
