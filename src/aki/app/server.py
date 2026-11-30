"""Stateless game API (A-02): every request replays the client-held transcript and must match the engine move for move,
so a logged game is one the model really played. Env: AKI_BUNDLE, AKI_COHORT, AKI_FIRESTORE (unset = local JSON)."""

import hashlib
import hmac
import json
import math
import os
import secrets
import threading
import time
from collections import Counter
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
from aki.model.prior import log_prior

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

    @classmethod
    def load(cls, d: Path) -> "Bundle":
        man = json.loads((d / "manifest.json").read_text())
        theta, C = np.load(d / "theta.npy").astype(np.float64), np.asarray(man["C"], np.float64)
        ents, qs = pl.read_parquet(d / "entities.parquet"), pl.read_parquet(d / "questions.parquet")
        return cls(man, ents, qs, theta, en.h_theta(theta, C), C, np.load(d / "log_prior.npy"),
                   en.EngineConfig.from_dict(man["engine"]), category_codes(ents))


class Ev(BaseModel):
    kind: Literal["c", "q", "g"]  # c = category i (first event); q = question i answered a; g = guess i rejected
    i: int = Field(ge=0)
    a: int = Field(0, ge=0, le=4)


class Step(BaseModel):
    events: list[Ev] = Field(max_length=256)
    bundle_version: str | None = None


class Finish(Step):
    game_id: UUID
    won: bool
    target_qid: str | None = None
    target_name: str | None = Field(None, max_length=120)  # free mode: what the player meant when it is not listed
    mode: Literal["free", "card"] = "free"
    dealt: list[str] = Field([], max_length=8)  # card mode: the cards shown, signed by /api/deal
    deal_token: str | None = Field(None, max_length=64)
    redeals: int = Field(0, ge=0, le=1000)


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
            continue
        if nxt != (ev.kind, ev.i):
            raise HTTPException(422, f"event {k} is {(ev.kind, ev.i)}, engine expected {nxt}")
        en.observe(g, b.theta, b.C, ev.i, ev.a) if ev.kind == "q" else en.reject(g, ev.i, b.cfg)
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


def create_app(b: Bundle, cohort: str, salt: str, put: Put, throttle: Throttle,
               deal: tuple[int, float] | None = None) -> FastAPI:
    """deal = (cards, gamma): card mode draws from manifest deal_pool with the eval's popularity weighting."""
    app = FastAPI(title="akinate", docs_url=None, redoc_url=None)
    app.add_middleware(GZipMiddleware)
    qid, label = b.ents["qid"].to_list(), b.ents["label"].to_list()
    qkey, qtext, desc = b.qs["question_key"].to_list(), b.qs["text"].to_list(), b.ents["description"].to_list()
    known, listing = set(qid), sorted(zip(label, desc, qid, strict=True))
    pool = np.flatnonzero(np.isin(qid, b.manifest.get("deal_pool") or qid))
    w = np.exp(log_prior(b.ents["sitelinks"].to_numpy()[pool].astype(np.float64), deal[1], 0.0)) \
        if deal and "sitelinks" in b.ents.columns else None

    def sign(gid: UUID, cards: list[str]) -> str:
        return hmac.new(salt.encode(), f"{gid}|{','.join(cards)}".encode(), hashlib.sha256).hexdigest()[:64]

    counts = Counter(x.strip().casefold() for x in label)
    by_label_ci = {k: q for x, q in zip(label, qid, strict=True) if counts[k := x.strip().casefold()] == 1}
    ver = str(b.manifest["version"])

    def check_ver(got: str | None) -> None:
        if got is not None and got != ver:
            raise HTTPException(409, f"bundle version mismatch: client has {got}, server has {ver}")

    def limit(request: Request) -> str:
        if (wait := throttle(ip := client_ip(request))) > 0:
            raise HTTPException(429, "too many requests", headers={"Retry-After": str(math.ceil(wait))})
        return ip

    @app.get("/api/meta", dependencies=[Depends(limit)])
    def meta() -> dict[str, Any]:
        return {"version": ver, "cohort": cohort, "entities": listing}

    @app.get("/api/deal", dependencies=[Depends(limit)])
    def deal_cards(game_id: UUID) -> dict[str, Any]:
        if deal is None or w is None:
            raise HTTPException(404, "card mode is off (serving.yaml card) or the bundle has no sitelinks")
        idx = np.random.default_rng().choice(pool, deal[0], replace=False, p=w)
        cards = [qid[k] for k in idx]
        return {"cards": [{"qid": qid[k], "label": label[k], "description": desc[k]} for k in idx],
                "token": sign(game_id, cards)}

    @app.post("/api/step", dependencies=[Depends(limit)])
    def step(req: Step) -> dict[str, Any]:
        check_ver(req.bundle_version)
        g, (kind, i) = replay(b, req.events)
        out: dict[str, Any] = {"kind": kind, "i": i, "turn": g.turn, "t_max": g.t_max,
                               "guesses_left": g.guesses_left, "version": ver}
        if kind == "c":
            out["options"] = CATEGORIES
        elif kind == "q":
            out["text"] = qtext[i]
        elif kind == "g":
            out |= {"qid": qid[i], "label": label[i], "description": desc[i]}
        return out

    @app.post("/api/finish")
    def finish(req: Finish, ip: Annotated[str, Depends(limit)]) -> dict[str, bool]:
        check_ver(req.bundle_version)
        g, (kind, i) = replay(b, req.events)
        if kind != ("g" if req.won else "over"):
            raise HTTPException(422, f"won={req.won} but the engine is at {kind}")
        if not req.won and req.target_qid is not None and req.target_qid not in known:
            raise HTTPException(422, f"unknown target_qid {req.target_qid}")
        if req.mode == "card":
            if not req.deal_token or not hmac.compare_digest(req.deal_token, sign(req.game_id, req.dealt)):
                raise HTTPException(422, "card mode needs the deal token /api/deal issued for this game")
            if req.target_qid not in req.dealt or (req.won and qid[i] != req.target_qid):
                raise HTTPException(422, f"target {req.target_qid} is not the dealt card the game ended on")
        free_miss = req.mode == "free" and not req.won and req.target_qid is None
        name = (req.target_name or "").strip() or None if free_miss else None
        resolved = qid[i] if req.won else req.target_qid or (by_label_ci.get(name.casefold()) if name else None)
        h = hmac.new(salt.encode(), ip.encode(), hashlib.sha256).hexdigest()[:32]
        day = datetime.now(UTC).date().isoformat()
        logged = put(str(req.game_id), {
            "game_id": str(req.game_id), "ip_hash": h, "model_version": ver,
            "config_hash": b.manifest["config_hash"], "cohort": cohort, "won": req.won,
            "target_qid": resolved, "n_questions": g.turn, "mode": req.mode,
            "dealt": req.dealt, "redeals": req.redeals, "target_name": name,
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
                      Throttle(s["rate"]["per_min"], s["rate"]["burst"]),
                      (int(cd["cards"]), float(cd["gamma"])) if (cd := s.get("card")) else None)
