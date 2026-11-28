"""Question mining: clusters are a seed plus its nearest theta rows; scoring rewards splitting a cluster."""

import json
from pathlib import Path

import httpx
import numpy as np

from aki.labeling.mine import clusters, propose, score
from aki.labeling.ollama import Ollama, OllamaConfig
from aki.model import engine as en

C = en.emission([[0.03, 0.04, 0.08, 0.15, 0.70], [0.70, 0.15, 0.08, 0.04, 0.03]], 1e-3)


def test_clusters_are_nearest_rows() -> None:
    T = np.array([[0.95, 0.95], [0.95, 0.95], [0.05, 0.05], [0.05, 0.25], [0.5, 0.5]])
    cl = clusters(T, 5, 2, np.random.default_rng(0))
    assert frozenset(cl[0].tolist()) == frozenset({0, 1})  # exact collision ranked first
    assert {frozenset(g.tolist()) for g in cl} >= {frozenset({0, 1}), frozenset({2, 3})}
    assert all(len(g) == 2 for g in cl)


def test_score_prefers_in_cluster_splits_and_flags_duplicates() -> None:
    T = np.array([[0.95], [0.95], [0.05], [0.05]])  # the bank already splits {0,1} from {2,3}
    Tc = np.array([[0.95, 0.95, 0.5], [0.05, 0.95, 0.5], [0.95, 0.05, 0.5], [0.05, 0.05, 0.5]])
    within, broad, R = score(Tc, T, [np.array([0, 1]), np.array([2, 3])], C)
    assert within[0] > 0.3 > 0.01 > within[1] and within[2] < 1e-9  # col 0 splits both clusters, col 1 neither
    assert broad[0] > 0.3 and broad[1] > 0.3 and np.isclose(R[1, 0], 1) and R[0, 0] < 1e-9 and R[2, 0] == 0


def test_propose_keeps_questions_and_survives_garbage(tmp_path: Path) -> None:
    def h(r: httpx.Request) -> httpx.Response:
        if r.url.path == "/api/tags":
            return httpx.Response(200, json={"models": [{"name": "m", "digest": "d"}]})
        system, user = (str(m["content"]) for m in json.loads(r.content)["messages"])
        assert "cannot tell them apart" in system and "Ada (a)" in user
        ok = "Zed" not in user
        return httpx.Response(200, json={"message": {"content": json.dumps(
            {"questions": ["Is your person a poet?", "not a question", 3, " Did your person fly? "]}) if ok else "x"}})
    llm = Ollama(OllamaConfig("http://x", "m", tmp_path, {}), httpx.Client(base_url="http://x",
                                                                          transport=httpx.MockTransport(h)))
    assert propose(llm, "person", ["Ada (a)", "Bob (b)"], "narrow", 8) == ["Is your person a poet?",
                                                                           "Did your person fly?"]
    assert propose(llm, "person", ["Ada (a)", "Zed (z)"], "narrow", 8) == []
