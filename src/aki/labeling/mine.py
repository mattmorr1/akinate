# AI was used to assist with code generation in this package.
"""Question mining (`make mine`): an LLM proposes questions for look-alike clusters, ranked by in-cluster EIG. Output
is for human review only; nothing enters the bank until pasted into configs/manual_questions.yaml."""

import json
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import yaml

from aki import config
from aki.data.schema import CATEGORIES, category_codes, split
from aki.labeling import runner
from aki.labeling.ollama import Ollama, OllamaConfig
from aki.model import engine as en
from aki.model import theta as th

type F64 = npt.NDArray[np.float64]
type I64 = npt.NDArray[np.int64]
PROPOSE = (Path(__file__).parent / "mine_prompt.txt").read_text()
GOALS = {"narrow": "The host has narrowed the answer down to the candidates below and cannot tell them apart. Each "
                   "question must be true for some of them and false for the others.",
         "broad": "The candidates below are a random sample of possible answers. Each question should be true for "
                  "roughly half of them."}
FMT = {"type": "object", "properties": {"questions": {"type": "array", "items": {"type": "string"}}},
       "required": ["questions"]}


def clusters(T: F64, n: int, size: int, rng: np.random.Generator) -> list[I64]:
    """Up to n tightest collision clusters (smallest L1 distance to size-1 nearest rows), deduplicated by membership."""
    k = min(size, len(T))
    D = np.abs(T[:, None, :] - T[None, :, :]).sum(axis=2)
    nbrs = np.argsort(D, axis=1, kind="stable")[:, :k]
    radii = D[np.arange(len(T)), nbrs[:, -1]]
    order = np.lexsort((rng.random(len(T)), radii))
    seen: set[frozenset[int]] = set()
    out: list[I64] = []
    for s in order:
        g = nbrs[s]
        if (key := frozenset(g.tolist())) not in seen:
            seen.add(key)
            out.append(g)
            if len(out) >= n:
                break
    return out


def propose(llm: Ollama, category: str, names: list[str], goal: str, n: int) -> list[str]:
    """Up to n question texts; a malformed reply yields none and shows up as a short proposal count in main."""
    example = '"Is your person ...?"' if category == "person" else '"Is it ...?" or "Does it ...?"'
    raw = llm.chat(PROPOSE.format(category=category, goal=GOALS[goal], n=n, example=example), "\n".join(names), [], FMT)
    try:
        got = json.loads(raw).get("questions", [])
    except (json.JSONDecodeError, AttributeError):
        return []
    return [q.strip() for q in got if isinstance(q, str) and q.strip().endswith("?")][:n]


def score(Tc: F64, T: F64, cl: list[I64], C: F64) -> tuple[F64, F64, F64]:
    """Per candidate column of Tc: mean EIG inside each cluster and EIG over the whole sample (bits, uniform belief),
    plus |corr| against every bank column of T [n_cand, M]. Rows of Tc and T are the same sampled entities."""
    h, bits = en.h_theta(Tc, C), np.log(2)
    within = np.mean([en.info(np.full(len(g), 1 / len(g)), Tc[g], h[g], C) for g in cl], axis=0) / bits
    broad = en.info(np.full(len(Tc), 1 / len(Tc)), Tc, h, C) / bits
    with np.errstate(invalid="ignore", divide="ignore"):
        R = np.nan_to_num(np.corrcoef(Tc.T, T.T)[: Tc.shape[1], Tc.shape[1]:])
    return within, broad, np.abs(R)


def main() -> None:
    mcfg, ecfg, lcfg = config.load("model.yaml"), config.load("eval.yaml"), config.load("labeling.yaml")
    mc, corpus, b = lcfg["mine"], config.ROOT / mcfg["corpus_dir"], int(lcfg["batch"])
    ents, qs, theta = th.load(corpus)
    llm = Ollama(OllamaConfig.from_cfg(lcfg, lcfg["profiles"]["llm"]["model"], options=lcfg["options"] | mc["options"]))
    tune, _ = split(ents, ecfg["tune_frac"], np.random.default_rng(ecfg["seed"]))  # mining never sees test entities
    C, raw = en.emission(mcfg["emission"]["C"], mcfg["emission"]["floor"]), np.asarray(mcfg["theta"]["raw_map"])
    app, cat = en.applies(qs["applies_to"].to_list(), CATEGORIES), category_codes(ents)
    active = ~en.excluded(qs["question_key"].to_list(), mcfg.get("exclude_questions"))
    rows, text = ents.to_dicts(), qs["text"].to_list()
    have, blocked, rng = {t.casefold() for t in text}, re.compile("|".join(mc["blocked_terms"]), re.I), \
        np.random.default_rng(mc["seed"])
    out: list[dict[str, Any]] = []

    def name(i: int) -> str:
        return f"{rows[i]['label']} ({rows[i]['description']})"
    for k, c in enumerate(CATEGORIES):
        ids, J = tune[cat[tune] == k], np.flatnonzero(app[k] & active)
        T = theta[np.ix_(ids, J)]
        cl = clusters(T, mc["n_clusters"], mc["cluster_size"], rng)
        props = [propose(llm, c, [name(int(ids[i])) for i in g], "narrow", mc["per_cluster"]) for g in cl]
        wide = ids[rng.choice(len(ids), mc["broad_sample"], replace=False)]
        props.append(propose(llm, c, [name(int(i)) for i in wide], "broad", mc["broad"]))
        cands = sorted({q for ps in props for q in ps if q.casefold() not in have and not blocked.search(q)})
        S = np.unique(np.concatenate(cl))
        qrows = [{"question_id": i, "question_key": str(i), "text": t} for i, t in enumerate(cands)]
        work = [(rows[int(ids[s])], qrows[i : i + b]) for s in S for i in range(0, len(qrows), b)]
        with ThreadPoolExecutor(lcfg["workers"]) as ex:
            got = [r for rs in ex.map(runner.label, [llm] * len(work), *zip(*work, strict=True)) for r in rs]
        Tc, pos = np.full((len(S), len(cands)), 0.5), {int(ids[s]): n for n, s in enumerate(S)}
        for e, key, a in got:
            Tc[pos[e], int(key)] = raw[a]
        within, broad, R = score(Tc, T[S], [np.searchsorted(S, g) for g in cl], C)
        keep = np.flatnonzero(R.max(axis=1) <= mc["max_corr"])
        out += [{"text": cands[i], "applies_to": [c], "within_bits": round(float(within[i]), 3),
                 "broad_bits": round(float(broad[i]), 3), "max_corr": round(float(R[i].max()), 2),
                 "nearest": text[J[int(R[i].argmax())]]} for i in keep]
        print(f"{c}: {sum(map(len, props))} proposals from {len(props)} calls ({sum(not p for p in props)} empty), "
              f"{len(cands)} new, {len(got)}/{len(S) * len(cands)} cells, {len(keep)} kept", flush=True)
    out.sort(key=lambda r: -max(r["within_bits"], r["broad_bits"]))
    path = config.ROOT / mc["out"]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(out, sort_keys=False, allow_unicode=True, width=120))
    print(f"{len(out)} candidates -> {path}")


if __name__ == "__main__":
    main()
