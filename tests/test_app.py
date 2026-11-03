"""A-01 smoke test: a full game through the Streamlit script, headless. Needs a built corpus + theta.npy."""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from aki import config

APP = str(Path(config.ROOT / "src/aki/app/streamlit_app.py"))
THETA = config.ROOT / config.load("model.yaml")["corpus_dir"] / "theta.npy"


@pytest.mark.skipif(not THETA.exists(), reason="run make theta first")
def test_game_reaches_a_guess_and_logs() -> None:
    at = AppTest.from_file(APP, default_timeout=30).run()
    for _ in range(40):
        labels = [b.label for b in at.button]
        if "No" in labels:  # answer 'No' to questions and guesses alike
            at.button[labels.index("No")].click().run()
        if at.session_state.s.done is not None:
            break
    s = at.session_state.s
    assert s.done is False and s.game.guesses_left == 0 and len(s.turns) > 0
    log = config.ROOT / config.load("model.yaml")["corpus_dir"] / "games" / f"{s.game_id}.jsonl"
    assert log.exists() and len(log.read_text().splitlines()) == len(s.turns)
    log.unlink()
