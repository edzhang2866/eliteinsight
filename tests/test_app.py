"""EliteInSight tests. Run from the repo root:

    pip install pytest
    python -m pytest

The Google Sheet and the AI service are replaced by fakes, so nothing real is
written or called.
"""

import json
import sys
import types
from pathlib import Path

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import llm_explain  # noqa: E402

BLOCK = ("- Season: 0.31 goals + 0.35 assists per game (0.66 points per game) over 26 games\n"
         "- Future NCAA Division I forwards typically posted about 0.80 points per game "
         "(0.33 goals, 0.45 assists) over roughly 40 games")


# ---------------------------------------------------------------------------
# Sign-up form
# ---------------------------------------------------------------------------

@pytest.fixture
def sheet(monkeypatch):
    """A fake Google Sheet. `sheet.rows` holds saved rows; set `sheet.fail`
    to make every write raise, like Google being down."""
    fake = types.SimpleNamespace(rows=[], fail=False)

    class Worksheet:
        def append_row(self, values):
            if fake.fail:
                raise RuntimeError("Google is down")
            fake.rows.append(values)

    class Book:
        def worksheet(self, tab):
            return Worksheet()

    class Client:
        def open_by_url(self, url):
            return Book()

    monkeypatch.setitem(sys.modules, "gspread", types.SimpleNamespace(
        service_account_from_dict=lambda info: Client(), WorksheetNotFound=LookupError))
    st.cache_resource.clear()  # drop a sheet connection cached by an earlier test
    return fake


def submit_signup(name):
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=120)
    at.secrets["gcp_service_account"] = {"type": "fake"}
    at.secrets["LOG_SHEET_URL"] = "fake"
    at.run()
    at.text_input[0].set_value(name)
    at.checkbox[0].check()
    next(b for b in at.button if b.label == "Submit").click()
    return at.run()


def test_signup_is_saved_and_thanked(sheet):
    at = submit_signup("Sam Test")
    assert len(sheet.rows) == 1 and "Sam Test" in sheet.rows[0]
    assert [s.value for s in at.success] == ["Thanks! We'll be in touch."]


def test_failed_signup_is_not_thanked(sheet):
    sheet.fail = True
    at = submit_signup("Sam Test")
    assert sheet.rows == []
    assert not at.success
    assert "couldn't save" in at.error[0].value


# ---------------------------------------------------------------------------
# AI output checks
# ---------------------------------------------------------------------------

def test_good_five_sentence_read_passes():
    text = ("Your 0.66 points per game is a real strength. That is 0.31 goals and 0.35 assists "
            "over 26 games. Future Division I forwards posted about 0.80 points, with 0.33 goals "
            "and 0.45 assists. Your profile leans toward Division III. The next step is raising "
            "your 0.66 toward 0.80.")
    assert llm_explain._acceptable(text, BLOCK)


def test_read_with_invented_number_fails():
    assert not llm_explain._acceptable(
        "Your 0.66 points per game is strong. Aim for 1.25 next season.", BLOCK)


class FakeAI:
    def __init__(self, reply):
        self.reply = reply

    def chat_completion(self, **kwargs):
        msg = types.SimpleNamespace(content=self.reply)
        return types.SimpleNamespace(choices=[types.SimpleNamespace(message=msg)])


def test_chat_rejects_invented_number():
    answer, err = llm_explain.answer_followup(
        FakeAI("Future Division I forwards score 1.50 points per game. Keep working."),
        BLOCK, "", [], "What do Division I players score?")
    assert answer is None and "number" in err


def test_chat_allows_numbers_from_facts_and_question():
    answer, err = llm_explain.answer_followup(
        FakeAI("They typically posted about 0.80 points per game. Your 1.2 goal is ambitious."),
        BLOCK, "", [], "Is 1.2 points per game a good goal?")
    assert err is None and answer


# ---------------------------------------------------------------------------
# Player-facing labels
# ---------------------------------------------------------------------------

def test_every_model_feature_has_a_label():
    import app  # runs the page once in bare mode; that's fine for reading constants
    art = json.loads((ROOT / "deploy_artifacts" / "artifacts.json").read_text())
    assert set(art["feature_cols"]) <= set(app.FEATURE_LABEL)
    for col in ("ForwardPos", "Shoots", "Nation", "Birth_Country"):
        for code in art["categorical_options"][col]:
            assert app._shown(code) not in ("C", "F", "W", "L", "R", "CAN", "RUS", "NAN")
