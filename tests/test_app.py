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
# Accounts: sign-up, seasons, games, reads, privacy between accounts
# ---------------------------------------------------------------------------

import accounts  # noqa: E402
import sqlalchemy as sa  # noqa: E402


@pytest.fixture
def db(tmp_path, monkeypatch):
    """A throwaway SQLite database standing in for Neon."""
    eng = sa.create_engine(f"sqlite:///{tmp_path / 'test.db'}")
    sa.event.listen(eng, "connect", lambda c, _: c.execute("PRAGMA foreign_keys=ON"))
    accounts.meta.create_all(eng)
    monkeypatch.setattr(accounts, "engine", lambda: eng)
    return eng


def _player(uid, **kw):
    return accounts.save_player(uid, dict(dict(
        display_name="Sam", position="C", shoots="L", birth_year=2008, birth_month=5,
        nation="USA", birth_country="USA"), **kw))


def _season(uid, pid, **kw):
    return accounts.save_season(uid, pid, dict(dict(
        start_year=2025, team="Team A", league="League A", level="US Prep", team_score=80.0,
        height_cm=180, status="in_progress", gp=0, g=0, a=0, pim=0), **kw))


def test_accounts_cannot_see_or_change_each_others_data(db):
    a = accounts.create_user("auth0|a", None, "player", 2008, 5, False)["id"]
    b = accounts.create_user("auth0|b", None, "player", 2008, 5, False)["id"]
    pa = _player(a)
    sa_ = _season(a, pa)
    assert accounts.players(b) == []
    assert accounts.seasons(b, pa) == []
    assert accounts.save_season(b, pa, {"start_year": 2024}) is None     # can't add to A's player
    assert accounts.post_game(b, sa_, dict(game_date=__import__("datetime").date(2026, 1, 1),
                                           game_type="regular", g=3, a=0, pim=0)) is False
    accounts.delete_season(b, sa_)                                       # silently does nothing
    assert len(accounts.seasons(a, pa)) == 1
    assert '"Sam"' not in accounts.export_user(b)


def test_posting_and_deleting_games_keeps_season_totals_right(db):
    from datetime import date as d
    uid = accounts.create_user("auth0|a", None, "player", 2008, 5, False)["id"]
    pid = _player(uid)
    sid = _season(uid, pid, gp=10, g=4, a=6, pim=8)                     # games before logging
    accounts.post_game(uid, sid, dict(game_date=d(2026, 1, 3), game_type="regular",
                                      g=2, a=1, pim=2, plus_minus=1))
    accounts.post_game(uid, sid, dict(game_date=d(2026, 1, 4), game_type="regular",
                                      g=0, a=1, pim=0))
    s = accounts.seasons(uid, pid)[0]
    assert (s["gp"], s["g"], s["a"], s["pim"], s["plus_minus"]) == (12, 6, 8, 10, 1)
    accounts.delete_game(uid, accounts.games(uid, pid)[-1]["id"])        # the first game
    s = accounts.seasons(uid, pid)[0]
    assert (s["gp"], s["g"], s["a"], s["pim"], s["plus_minus"]) == (11, 4, 7, 8, 0)


def test_deleting_an_account_deletes_everything_under_it(db):
    uid = accounts.create_user("auth0|a", None, "parent", 1980, 1, False)["id"]
    pid = _player(uid)
    _season(uid, pid)
    accounts.delete_user(uid)
    with db.connect() as c:
        for t in (accounts.app_user, accounts.player, accounts.season):
            assert c.execute(sa.select(sa.func.count()).select_from(t)).scalar() == 0


def test_age_math():
    from datetime import date as d
    assert accounts.age_on(2013, 6, d(2026, 5, 31)) == 12
    assert accounts.age_on(2013, 6, d(2026, 6, 1)) == 13
    assert accounts.season_age(2008, 2025) == 17
    assert accounts.season_label(2025) == "2025-26" and accounts.season_label(2099) == "2099-00"


def signed_in_app(tmp_path, monkeypatch, sub="auth0|test", **state):
    """The app as a signed-in user. AppTest can't click again after a run that
    called st.rerun(), so each step starts a fresh session, with `state`
    (e.g. page="seasons") preset the way the previous step left it."""
    monkeypatch.setattr(accounts, "signed_in_sub", lambda: sub)
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=120)
    at.secrets["auth"] = {"redirect_uri": "http://localhost:8501/oauth2callback",
                          "cookie_secret": "test"}
    at.secrets["connections"] = {"db": {"url": f"sqlite:///{tmp_path / 'app.db'}"}}
    for k, v in state.items():
        at.session_state[k] = v
    return at.run()


def pick(at, label):
    return next(s for s in at.selectbox if s.label == label)


def number(at, label):
    return next(n for n in at.number_input if n.label.startswith(label))


def click(at, text):
    next(b for b in at.button if b.label == text).click()
    return at.run()


def onboard(at, birth_year):
    at.radio[0].set_value("I'm the player")
    at.number_input[0].set_value(birth_year)
    at.selectbox[0].set_value(5)
    at.checkbox[0].check()
    return click(at, "Continue")


@pytest.fixture
def app_db(tmp_path):
    st.cache_resource.clear()  # drop an engine cached for another test's database
    yield tmp_path
    st.cache_resource.clear()


def test_under_13_player_is_not_saved(app_db, monkeypatch):
    at = onboard(signed_in_app(app_db, monkeypatch), 2015)
    assert "need a parent or guardian" in at.info[0].value
    assert accounts.get_user("auth0|test") is None


def test_signed_in_player_adds_season_posts_game_and_gets_a_read(app_db, monkeypatch):
    run = lambda **state: signed_in_app(app_db, monkeypatch, **state)  # noqa: E731
    at = onboard(run(), 2008)
    assert not at.exception
    uid = accounts.get_user("auth0|test")["id"]

    at = run()                                          # no player yet -> profile form
    at.text_input[0].set_value("Sam")
    pick(at, "Position").set_value("C")
    pick(at, "Shoots").select_index(0)
    at = click(at, "Save player")
    assert not at.exception
    pid = accounts.players(uid)[0]["id"]

    at = run(page="seasons")                            # first season form shows by itself
    pick(at, "Team").select_index(0)
    at.run()
    number(at, "Team Score").set_value(85.0)
    number(at, "Games played").set_value(30)
    number(at, "Goals").set_value(15)
    number(at, "Assists").set_value(20)
    at = click(at, "Save season")
    assert not at.exception
    s = accounts.seasons(uid, pid)[0]
    assert (s["gp"], s["g"], s["a"]) == (30, 15, 20)

    at = run(page="post_game")
    number(at, "Goals").set_value(2)
    at = click(at, "Post Game")
    assert not at.exception
    assert accounts.seasons(uid, pid)[0]["gp"] == 31

    at = run(page="seasons")
    next(t for t in at.toggle if t.label == "AI-written explanation").set_value(False)
    at = click(at, "Get pathway read")
    assert not at.exception
    assert len(accounts.reads(uid, pid)) == 1

    at = run()                                          # dashboard hero shows the read
    assert not at.exception
    assert any("CURRENT PATHWAY READ" in c.value for c in at.caption)
    assert any(b.label == "➕ Post Game" for b in at.button)

    at = click(at, "Open full read")                    # reopen the saved read
    assert not at.exception
    assert "Preview: this is your age-18 season" in at.warning[0].value  # outside age 17


def test_another_account_sees_an_empty_dashboard(app_db, monkeypatch):
    test_signed_in_player_adds_season_posts_game_and_gets_a_read(app_db, monkeypatch)
    at = onboard(signed_in_app(app_db, monkeypatch, sub="auth0|someone-else"), 2008)
    at = signed_in_app(app_db, monkeypatch, sub="auth0|someone-else")
    assert not at.exception
    assert any(b.label == "Save player" for b in at.button)  # their own, empty profile form
    assert "Sam" not in str([t.value for t in at.text_input])


# ---------------------------------------------------------------------------
# Reviews
# ---------------------------------------------------------------------------

def test_reviews_wait_for_approval_and_low_ratings_cannot_be_removed_for_being_low(db):
    uid = accounts.create_user("auth0|a", None, "player", 2008, 5, False)["id"]
    accounts.save_review(uid, 1, "Not for me", "Confusing results.", "Sam", "v")
    assert accounts.published_reviews() == []                       # held for a check
    rv = accounts.my_review(uid)
    with pytest.raises(ValueError):
        accounts.moderate_review(rv["id"], "removed")                 # needs a published reason
    accounts.moderate_review(rv["id"], "published")
    assert [r["stars"] for r in accounts.published_reviews()] == [1]
    assert "email" not in accounts.published_reviews()[0]           # never shown publicly
    accounts.save_review(uid, 2, "Edited", None, "Sam", "v")          # one per account; edit re-checks
    assert accounts.published_reviews() == [] and accounts.my_review(uid)["stars"] == 2


def test_review_filters_flag_personal_info_but_delete_nothing():
    assert {"email", "phone"} <= set(accounts.auto_flags("call me 555-123-4567 or sam@x.com").split(", "))
    assert accounts.auto_flags("Great app, helped me pick leagues for 2026-27.") == ""
    assert "social handle" in accounts.auto_flags("follow @sammy99")


def test_review_prompt_waits_two_weeks_and_stops_after_a_review(db):
    from datetime import timedelta
    user = accounts.create_user("auth0|a", None, "player", 2008, 5, False)
    assert accounts.should_ask_for_review(user)
    accounts.mark_review_asked(user["id"])
    assert not accounts.should_ask_for_review(accounts.get_user("auth0|a"))
    with db.begin() as c:
        c.execute(sa.update(accounts.app_user).values(
            review_asked_at=accounts._now() - timedelta(days=15)))
    assert accounts.should_ask_for_review(accounts.get_user("auth0|a"))
    accounts.mark_review_asked(user["id"])                          # 2nd ask this year
    with db.begin() as c:
        c.execute(sa.update(accounts.app_user).values(
            review_asked_at=accounts._now() - timedelta(days=15), review_asks=3))
    assert not accounts.should_ask_for_review(accounts.get_user("auth0|a"))  # 3 a year max
    with db.begin() as c:
        c.execute(sa.update(accounts.app_user).values(review_asks=1))
    accounts.save_review(user["id"], 5, None, None, "Sam", "v")
    assert not accounts.should_ask_for_review(accounts.get_user("auth0|a"))


def test_reviews_page_hides_the_average_until_five_reviews(app_db, monkeypatch):
    at = signed_in_app(app_db, monkeypatch, sub=None, page="reviews")  # signed out
    assert not at.exception
    assert any("0 reviews so far" in m.value for m in at.markdown)
    for i in range(5):
        uid = accounts.create_user(f"auth0|{i}", None, "player", 2008, 5, False)["id"]
        accounts.save_review(uid, 4 + i % 2, None, "Helpful.", f"P{i}", "v")
        accounts.moderate_review(accounts.my_review(uid)["id"], "published")
    at = signed_in_app(app_db, monkeypatch, sub=None, page="reviews")
    assert not at.exception
    assert any("4.4" in m.value for m in at.markdown)
    assert any("5 reviews" in c.value for c in at.caption)


def test_admin_page_is_only_for_the_verified_owner(app_db, monkeypatch):
    at = onboard(signed_in_app(app_db, monkeypatch), 2008)
    at = signed_in_app(app_db, monkeypatch, page="admin")          # not the owner
    assert not any(m.value == "## Admin" for m in at.markdown)
    monkeypatch.setattr(accounts, "is_owner", lambda: True)
    at = signed_in_app(app_db, monkeypatch, page="admin")
    assert not at.exception
    assert any(m.value == "## Admin" for m in at.markdown)


def test_review_text_shows_as_typed_not_as_formatting(app_db, monkeypatch):
    signed_in_app(app_db, monkeypatch, sub=None, page="reviews")  # opens this test's database
    uid = accounts.create_user("auth0|r", None, "player", 2008, 5, False)["id"]
    accounts.save_review(uid, 3, "**Bold** title", "![pic](http://x.example/a.png) <b>hi</b> it's ok",
                         "Sam", "v")
    accounts.moderate_review(accounts.my_review(uid)["id"], "published")
    at = signed_in_app(app_db, monkeypatch, sub=None, page="reviews")
    body = next(m.value for m in at.markdown if "pic" in m.value)
    assert body.startswith(r"\!\[pic\]") and "&lt;b&gt;" in body and "it's" in body
