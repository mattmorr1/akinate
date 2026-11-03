"""Stateless game API (A-02): the client holds the transcript and every request replays it under the engine.

Replay is strict: each event must be exactly what the engine would have asked or guessed under this bundle, so a
logged game is one the model really played. Env: AKI_BUNDLE (dir), AKI_COHORT, AKI_FIRESTORE (collection; unset =
local JSON under AKI_GAMES_DIR). Run with `uvicorn --factory aki.app.server:from_env`.
"""

import json
import os
from collections.abc import Callable
from contextlib import suppress
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal
from uuid import UUID

import numpy as np
import numpy.typing as npt
import polars as pl
from fastapi import FastAPI, HTTPException
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from aki import config
from aki.data.schema import CATEGORIES, category_codes
from aki.model import engine as en

type Put = Callable[[str, dict[str, Any]], None]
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
        ents = pl.read_parquet(d / "entities.parquet")
        return cls(man, ents, pl.read_parquet(d / "questions.parquet"), theta, en.h_theta(theta, C), C,
                   np.load(d / "log_prior.npy"), en.EngineConfig.from_dict(man["engine"]), category_codes(ents))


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
            continue
        if nxt != (ev.kind, ev.i):
            raise HTTPException(422, f"event {k} is {(ev.kind, ev.i)}, engine expected {nxt}")
        en.observe(g, b.theta, b.C, ev.i, ev.a) if ev.kind == "q" else en.reject(g, ev.i, b.cfg)
    return g, action(b, g)


def local_sink(d: Path) -> Put:
    d.mkdir(parents=True, exist_ok=True)

    def put(gid: str, doc: dict[str, Any]) -> None:
        with suppress(FileExistsError), (d / f"{gid}.json").open("x") as fh:  # game_id = idempotency key
            json.dump(doc, fh)
    return put


def firestore_sink(collection: str) -> Put:
    from google.api_core.exceptions import AlreadyExists
    from google.cloud import firestore

    coll = firestore.Client().collection(collection)

    def put(gid: str, doc: dict[str, Any]) -> None:
        with suppress(AlreadyExists):  # same idempotency contract as local_sink
            coll.document(gid).create(doc)
    return put


def create_app(b: Bundle, cohort: str, put: Put) -> FastAPI:
    app = FastAPI(title="akinate", docs_url=None, redoc_url=None)
    app.add_middleware(GZipMiddleware)
    qid, label = b.ents["qid"].to_list(), b.ents["label"].to_list()
    qkey, qtext, desc = b.qs["question_key"].to_list(), b.qs["text"].to_list(), b.ents["description"].to_list()
    known = set(qid)

    @app.get("/api/meta")
    def meta() -> dict[str, Any]:
        ents = sorted(zip(label, desc, qid, strict=True))
        return {"version": b.manifest["version"], "cohort": cohort, "entities": ents}

    @app.post("/api/step")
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
    def finish(req: Finish) -> dict[str, bool]:
        g, (kind, i) = replay(b, req.events)
        if kind != ("g" if req.won else "over"):
            raise HTTPException(422, f"won={req.won} but the engine is at {kind}")
        if not req.won and req.target_qid is not None and req.target_qid not in known:
            raise HTTPException(422, f"unknown target_qid {req.target_qid}")
        put(str(req.game_id), {
            "game_id": str(req.game_id), "model_version": b.manifest["version"],
            "config_hash": b.manifest["config_hash"], "cohort": cohort, "won": req.won,
            "target_qid": qid[i] if req.won else req.target_qid, "n_questions": g.turn,
            "events": [{"c": CATEGORIES[e.i]} if e.kind == "c" else {"q": qkey[e.i], "a": e.a} if e.kind == "q"
                       else {"g": qid[e.i]} for e in req.events],
            "created_at": datetime.now(UTC).isoformat()})
        return {"ok": True}

    app.mount("/", StaticFiles(directory=STATIC, html=True), name="static")
    return app


def from_env() -> FastAPI:
    put = firestore_sink(c) if (c := os.environ.get("AKI_FIRESTORE")) else local_sink(
        Path(os.environ.get("AKI_GAMES_DIR", config.ROOT / "data/games")))
    return create_app(Bundle.load(Path(os.environ["AKI_BUNDLE"])), os.environ.get("AKI_COHORT", "dev"), put)
