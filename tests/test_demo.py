"""The online page: no GPU, no torch; it replays recorded answers at the benchmark's speeds and says so."""
import importlib.util
import json
import textwrap

import pytest

from src.tinyserve.make_results import ROOT

PAGE = ROOT / "demo" / "streamlit_app.py"


@pytest.fixture(scope="module")
def demo():
    pytest.importorskip("streamlit")
    spec = importlib.util.spec_from_file_location("online_page", PAGE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_every_question_and_setting_shows_the_whole_recorded_answer(demo):
    from streamlit.testing.v1 import AppTest
    recorded = {q["prompt"]: q["answers"] for q in json.loads((PAGE.parent / "recordings.json").read_text(encoding="utf-8"))["prompts"]}
    page = AppTest.from_file(str(PAGE), default_timeout=60).run()
    assert "recorded, not made live" in page.info[0].value
    for prompt, answers in recorded.items():
        for ours, theirs in zip(demo.OURS, demo.THEIRS):
            page.selectbox[0].set_value(prompt)
            page.radio[0].set_value(ours)
            page.radio[1].set_value(theirs).run()
            assert not page.exception
            texts = [m.value for m in page.markdown]
            for name in (demo.OURS[ours], demo.THEIRS[theirs]):
                assert textwrap.dedent("".join(answers[name])).strip() in texts      # Streamlit tidies spaces like this


def test_play_ends_with_the_whole_answer(demo):
    from streamlit.testing.v1 import AppTest
    page = AppTest.from_file(str(PAGE), default_timeout=60).run()
    page.selectbox[0].set_value("The capital of France is").run()
    page.button[0].click().run()
    assert not page.exception and "The capital of France is Paris." in [m.value for m in page.markdown]


def test_speeds_are_the_reports_and_transformers_gets_its_best_run(demo):
    speed = demo.speeds()
    table = json.loads((ROOT / "reports" / "speed.json").read_text(encoding="utf-8"))["setups"]
    history = json.loads((ROOT / "reports" / "speed_history.json").read_text(encoding="utf-8"))
    for name in demo.OURS.values():
        assert speed[name][0] == table[name]["decode_tokens_per_s"]
    for name in demo.THEIRS.values():
        assert speed[name][0] == max(h["decode_tokens_per_s"][name] for h in history)


def test_tokens_appear_on_time(demo):
    speed = (100.0, 50.0)                                       # 100 tokens/s, first token after 50 ms
    assert [demo.shown(11, speed, t) for t in (0, 0.049, 0.051, 0.0701, 5)] == [0, 0, 1, 3, 11]
    assert demo.seconds(11, speed) == pytest.approx(0.15)


def test_pieces_join_to_the_text_even_when_a_letter_needs_two_tokens():
    pytest.importorskip("transformers")
    from src.tinyserve.record import pieces

    class Tok:
        def decode(self, ids, skip_special_tokens):
            return bytes(ids).decode("utf-8", errors="replace")
    ids = list("für 5 €!".encode())
    assert "".join(pieces(Tok(), ids)) == "für 5 €!" and len(pieces(Tok(), ids)) == len(ids)
