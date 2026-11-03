"""Streamlit game (A-01, planning/02 §6): `make app`. No LLM calls; theta and C are read-only.

Each game appends JSON lines to <corpus>/games/<uuid>.jsonl: one per turn, then one final line with the target.
"""

import json
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import streamlit as st

from aki import config
from aki.model import engine as en
from aki.model.prior import log_prior
from aki.model.theta import load

ANSWERS = ("Yes", "Probably", "Don't know", "Probably not", "No")


@dataclass(frozen=True, slots=True)
class Model:
    ents: pl.DataFrame
    qs: pl.DataFrame
    theta: en.F64
    h: en.F64
    C: en.F64
    lp: en.F64
    cfg: en.EngineConfig
    games_dir: Path


@st.cache_resource
def model() -> Model:
    m = config.load("model.yaml")
    corpus = config.ROOT / m["corpus_dir"]
    ents, qs, theta = load(corpus)
    C = en.emission(m["emission"]["C"], m["emission"]["floor"])
    lp = log_prior(ents["sitelinks"].to_numpy().astype(np.float64), **m["prior"])
    return Model(ents, qs, theta, en.h_theta(theta, C), C, lp, en.EngineConfig.from_dict(m["engine"]), corpus / "games")


@dataclass(slots=True)
class Session:
    game: en.Game
    turns: list[tuple[int, int]] = field(default_factory=list[tuple[int, int]])
    entropy: list[float] = field(default_factory=list[float])
    rejected: list[int] = field(default_factory=list[int])
    game_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    done: bool | None = None  # None while playing, then success


def log(m: Model, s: Session, rec: dict[str, Any]) -> None:
    m.games_dir.mkdir(parents=True, exist_ok=True)
    with (m.games_dir / f"{s.game_id}.jsonl").open("a") as fh:
        fh.write(json.dumps(rec) + "\n")


def top(m: Model, g: en.Game, k: int) -> list[tuple[str, float]]:
    idx = np.argsort(g.log_pi)[::-1][:k]
    return [(str(m.ents["qid"][int(i)]), float(np.exp(g.log_pi[i]))) for i in idx]


def replay(m: Model, s: Session) -> None:
    """Undo = rebuild from the transcript; the update commutes, so this is exact."""
    s.game = en.new_game(m.lp, m.theta.shape[1], m.cfg)
    for i in s.rejected:
        en.reject(s.game, i, m.cfg)
    for j, a in s.turns:
        en.observe(s.game, m.theta, m.C, j, a)
    s.entropy = s.entropy[: len(s.turns)]


def entropy(g: en.Game) -> float:
    p = np.exp(g.log_pi[np.isfinite(g.log_pi)])
    return float(-(p * np.log(p)).sum())


def main() -> None:
    st.set_page_config(page_title="akinate", layout="centered")
    m = model()
    if "s" not in st.session_state or st.sidebar.button("New game"):
        st.session_state.s = Session(en.new_game(m.lp, m.theta.shape[1], m.cfg))
    s: Session = st.session_state.s
    g, debug = s.game, st.sidebar.toggle("Debug panel", value=True)
    st.title("Think of a famous person, place or thing")

    if s.done is not None:
        st.subheader("I got it!" if s.done else "You win. Who were you thinking of?")
        if not s.done:
            labels = ["(not in the list)", *sorted(m.ents["label"].to_list())]
            pick = st.selectbox("Search", labels)
            if st.button("Submit"):
                row = m.ents.filter(pl.col("label") == pick)
                log(m, s, {"target_qid": row["qid"][0] if row.height else None, "player_type": "human",
                           "success": False})
                st.success("Logged, thanks. Start a new game from the sidebar.")
        return

    e = en.eig(g, m.theta, m.h, m.C)
    if (i := en.maybe_guess(g, float(e.max()), m.cfg)) is not None:
        st.subheader(f"Is it **{m.ents['label'][i]}**?")
        st.caption(m.ents["description"][i])
        yes, no = st.columns(2)
        if yes.button("Yes", use_container_width=True):
            log(m, s, {"target_qid": m.ents["qid"][i], "player_type": "human", "success": True})
            s.done = True
            st.rerun()
        if no.button("No", use_container_width=True):
            en.reject(g, i, m.cfg)
            s.rejected.append(i)
            if g.guesses_left == 0:
                s.done = False
            st.rerun()
    else:
        j = int(e.argmax())
        st.subheader(f"Q{g.turn + 1}. {m.qs['text'][j]}")
        for a, (col, lab) in enumerate(zip(st.columns(5), ANSWERS, strict=True)):
            if col.button(lab, use_container_width=True):
                en.observe(g, m.theta, m.C, j, a)
                s.turns.append((j, a))
                s.entropy.append(entropy(g))
                log(m, s, {"question_key": m.qs["question_key"][j], "answer": a, "top5": top(m, g, 5)})
                st.rerun()
        if s.turns and st.button("Undo last answer"):
            s.turns.pop()
            replay(m, s)
            st.rerun()

    if debug:
        idx = np.argsort(g.log_pi)[::-1][:10]
        st.sidebar.subheader("Top 10 belief")
        st.sidebar.bar_chart(pl.DataFrame({"entity": m.ents["label"].to_numpy()[idx], "p": np.exp(g.log_pi[idx])}),
                             x="entity", y="p", horizontal=True, sort="-p")
        best = np.sort(e[np.isfinite(e)])[::-1][:2]
        st.sidebar.caption(f"EIG chosen {best[0]:.3f} nats, runner-up {best[-1]:.3f}" if len(best)
                           else "No questions left")
        if s.entropy:
            st.sidebar.subheader("Posterior entropy per turn")
            st.sidebar.line_chart(s.entropy)


main()
