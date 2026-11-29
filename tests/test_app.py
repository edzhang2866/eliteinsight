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
    """A fake Google Sheet with one tab per name. `sheet.tabs[name]` is a list
    of rows, header first; set `sheet.fail` to make every write raise, like
    Google being down."""
    fake = types.SimpleNamespace(tabs={}, fail=False)

    class Worksheet:
        def __init__(self, tab):
            self.grid = fake.tabs.setdefault(tab, [])
            self.col_count = 5

        def row_values(self, row):
            return list(self.grid[row - 1]) if len(self.grid) >= row else []

        def add_cols(self, n):
            self.col_count += n

        def update(self, values, range_name):
            assert range_name == "A1" and len(values[0]) <= self.col_count
            self.grid[:1] = [list(values[0])]

        def append_row(self, values):
            if fake.fail:
                raise RuntimeError("Google is down")
            self.grid.append(values)

    class Book:
        def worksheet(self, tab):
            return Worksheet(tab)

    class Client:
        http_client = types.SimpleNamespace(set_timeout=lambda seconds: None)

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
    header, row = sheet.tabs["contacts"]
    assert row[header.index("name")] == "Sam Test"
    assert [s.value for s in at.success] == ["Thanks! We'll be in touch."]


def test_failed_signup_is_not_thanked(sheet):
    sheet.fail = True
    at = submit_signup("Sam Test")
    assert len(sheet.tabs["contacts"]) <= 1  # at most the header row
    assert not at.success
    assert "couldn't save" in at.error[0].value


def test_rows_line_up_with_headers_when_fields_change(sheet):
    sheet.tabs["season_log"] = [["b", "a"], [2, 1]]   # an older layout
    at = AppTest.from_string(
        "import app\n"
        "app.log_row('season_log', {'a': 10, 'b': 20, 'c': 30, 'd': 40, 'e': 50, 'f': 60})",
        default_timeout=120)
    at.secrets["gcp_service_account"] = {"type": "fake"}
    at.secrets["LOG_SHEET_URL"] = "fake"
    at.run()
    assert sheet.tabs["season_log"] == [["b", "a", "c", "d", "e", "f"], [2, 1],
                                        [20, 10, 30, 40, 50, 60]]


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


def test_normal_hockey_advice_is_not_banned():
    ok = "Keep playing with confidence. Find a role model on your team and learn from them."
    assert llm_explain._acceptable(ok, BLOCK)
    for bad in ("The model says you are close. Keep working.",
                "We are fairly confident you fit here. Keep working."):
        assert not llm_explain._acceptable(bad, BLOCK)


def test_cut_off_answers_are_rejected():
    assert not llm_explain._acceptable(
        "Your 0.66 points per game is strong. The next step is raising your", BLOCK)
    answer, err = llm_explain.answer_followup(
        FakeAI("Keep building your season. The best next step is"), BLOCK, "", [], "What next?")
    assert answer is None and "cut off" in err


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


# ---------------------------------------------------------------------------
# Chat follow-up suggestions and the developer view
# ---------------------------------------------------------------------------

def _chat(*questions):
    out = []
    for q in questions:
        out += [{"role": "user", "content": q}, {"role": "assistant", "content": "ok."}]
    return out


def test_two_follow_ups_one_on_topic_one_new_and_never_repeated():
    import app
    picks = app.follow_up_suggestions(_chat("How can I improve my chances?"))
    assert picks == ["What should I work on first?", "What does this pathway mean?"]
    picks = app.follow_up_suggestions(_chat("Can I play in college?"))       # typed question
    assert len(picks) == 2 and picks[0] in app.GENERAL_FOLLOW_UPS
    every = [q for qs in app.FOLLOW_UPS.values() for q in qs] + app.SUGGESTED_QUESTIONS
    asked = _chat(*every)
    assert all(q not in every for q in app.follow_up_suggestions(asked))     # nothing repeats


def dev_check(**secrets):
    at = AppTest.from_string("import streamlit as st\nimport app\nst.write(f'DEV={app._is_dev()}')",
                             default_timeout=120)
    for k, v in secrets.items():
        at.secrets[k] = v
    return at


def test_dev_mode_secret_does_not_show_developer_detail_on_the_public_app():
    at = dev_check(DEV_MODE=True).run()           # AppTest is not opened on localhost
    assert any(m.value == "DEV=False" for m in at.markdown)


def test_dev_key_link_still_works_for_the_developer():
    at = dev_check(DEV_KEY="s3cret")
    at.query_params["dev"] = "s3cret"
    at = at.run()
    assert any(m.value == "DEV=True" for m in at.markdown)
