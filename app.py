"""
EliteInSight — Streamlit prototype (v7).

v7: player accounts (accounts.py). Sign in with st.login (Auth0); a dashboard
    with the current pathway read, Post Game, Seasons (past and current), game
    log, read history, data download and account deletion. Accounts switch on
    only when [auth] and [connections.db] secrets exist; without them the app
    runs exactly as v6.

v6 changes:
  - Three pages driven by st.session_state["page"]: landing -> input -> results.
  - Landing page: logo (logo.png next to app.py if present), tagline,
    "Analyze My Season" button, three feature cards, disclaimer, contact link.
  - Input page: button renamed "Analyze My Season"; Team Score help has an
    active MyHockeyRankings link.
  - Results page: visual layout (primary pathway, profile card, strongest
    asset / key performance / next step cards, pathway comparison bars with no
    percentages, top contributing factors) with the written read in an
    expander. All card text is rule-computed via llm_explain.result_facts —
    the same verified facts that feed the LLM.
  - Ask EliteInSight: follow-up Q&A grounded in the same facts block
    (llm_explain.answer_followup), with suggested questions.

v5: EliteInSight branding, free-typed teams, totals input, cm/ft-in height,
    developer view gated by DEV_MODE / DEV_KEY / DEV_EMAIL secrets.
v4: LLM explanations via Hugging Face Inference API; absolute artifacts path.
v3: L-SCORE from the level chart; all chart levels selectable.
v2: full team list with cascading League/Level; no st.form.

Run:  streamlit run app.py
"""

import calendar
import json
import time
import uuid
from datetime import date, datetime, timezone
from pathlib import Path

import pandas as pd
import streamlit as st

import accounts
from explain import (build_feature_row, generate_player_report, load_artifacts,
                     predict_with_shap, PATHWAY, CLEAR_LEAN)
from llm_explain import (generate_llm_explanation, get_llm_client, MODEL_ID,
                         result_facts, answer_followup)

APP_NAME = "EliteInSight"
CONTACT_EMAIL = "eliteinsight@gmail.com"
LOGO = Path(__file__).parent / "logo.png"
N_PLAYERS = "3,812"

st.set_page_config(page_title=APP_NAME, page_icon="🏒", layout="centered")


@st.cache_resource(show_spinner="Loading model...")
def get_artifacts():
    return load_artifacts(Path(__file__).parent / "deploy_artifacts")


@st.cache_resource
def get_client():
    return get_llm_client()


def _is_dev():
    """Developer view: DEV_MODE secret (local PC), a DEV_KEY passed in the URL
    (?dev=...), or a logged-in viewer whose email matches DEV_EMAIL."""
    try:  # st.secrets raises when no secrets file exists at all (e.g. a fresh laptop)
        if st.secrets.get("DEV_MODE", False):
            return True
        dev_key = st.secrets.get("DEV_KEY", "")
        if dev_key and st.query_params.get("dev") == dev_key:
            return True
        dev_email = st.secrets.get("DEV_EMAIL", "")
        return bool(dev_email) and getattr(st.user, "email", None) == dev_email
    except Exception:
        return False


@st.cache_resource
def _log_book():
    import gspread
    gc = gspread.service_account_from_dict(dict(st.secrets["gcp_service_account"]))
    gc.http_client.set_timeout(10)  # seconds; a stalled Google call must not hang the page
    return gc.open_by_url(st.secrets["LOG_SHEET_URL"])


def log_row(tab, record):
    """Append one row to a tab of the logging Google Sheet. Values are matched to
    the tab's header row by name, and new fields get a new header column, so
    adding or reordering fields never shifts data under the wrong header.
    Returns True if the row was saved. Never raises, so a logging failure never
    crashes the page."""
    try:
        if "gcp_service_account" not in st.secrets:
            return False
        import gspread
        book = _log_book()
        try:
            ws = book.worksheet(tab)
        except gspread.WorksheetNotFound:
            ws = book.add_worksheet(tab, rows=1000, cols=len(record))
        header = ws.row_values(1)
        new = [k for k in record if k not in header]
        if new:
            header += new
            if len(header) > ws.col_count:
                ws.add_cols(len(header) - ws.col_count)
            ws.update([header], "A1")
        ws.append_row(["" if (v := record.get(h)) is None
                       else v if isinstance(v, (str, int, float)) else str(v)
                       for h in header])
        return True
    except Exception as e:
        print(f"log_row({tab}) failed: {e!r}")
        return False


def _now():
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


art = get_artifacts()

# Level -> L-SCORE mapping (from Level_and_Competitive_Score.xlsx, "Level Score"
# column; myhockeyrankings average column deliberately ignored).
LEVEL_SCORE = {
    "CA Jr MJ": 100, "US Jr1": 98, "CA JrA": 90, "US Jr2": 87,
    "US Prep": 80, "CA Prep": 78, "NE Prep": 76, "CA AAA": 70,
    "US AAA": 68, "CA JrB": 65, "USHS": 55, "US Jr3": 52,
    "US AA": 40, "US A": 32, "US B": 20, "CA AA": 18,
}
OTHER = "Other / not listed"

# Human-readable names for model features (results page only)
FEATURE_LABEL = {
    "Level": "Level of play", "League (17, per-game)": "League quality",
    "Team (17, per-game)": "Team", "Team Score": "Team strength",
    "Competition Score": "Competition strength", "L-SCORE": "League tier",
    "Prod_x_Comp": "Production vs. competition",
    "G/GP (17)": "Goals per game", "A/GP (17)": "Assists per game",
    "TP/GP (17)": "Points per game", "GP (17)": "Games played",
    "PIM/GP (17)": "Penalty minutes", "Height_cm": "Height",
    "Birth_Month": "Birth month", "ForwardPos": "Position", "Shoots": "Shoots",
    "Nation": "Nation", "Birth_Country": "Birth country",
    "G_to_A_ratio": "Goal and assist balance",
}
# Player-facing names for the short codes in the model's category values.
VALUE_LABEL = {
    "C": "Center", "W": "Wing", "F": "Forward", "L": "Left", "R": "Right",
    "CAN": "Canada", "RUS": "Russia", "RUSSIA": "Russia",
    "CANADA / USA": "Canada / USA", "USA / CANADA": "USA / Canada",
}
STRENGTH_TITLE = {
    "production": "Scoring Production", "durability": "Full Season Played",
    "discipline": "Discipline", "environment": "Elite Development Environment",
    "program": "Strong Program",
}
SUGGESTED_QUESTIONS = [
    "What does this pathway mean?",
    "How can I improve my chances?",
    "What leagues should I target next?",
    "What should I focus on over the next year?",
]
# Each chat question is a call to the AI service and uses your Hugging Face credit.
MAX_QUESTIONS = 20
MAX_QUESTION_CHARS = 500


def _norm(s):
    """Normalize level labels so 'US Jr1' matches 'US JR1' / 'us jr 1' etc."""
    return "".join(ch for ch in str(s).upper() if ch.isalnum())


LEVEL_SCORE_NORM = {_norm(k): v for k, v in LEVEL_SCORE.items()}


def _clean(v):
    return "MISSING" if (v is None or v == OTHER) else v


def lscore_for(league, level):
    """League tier score (L-SCORE) and where it came from."""
    if level is not None and _norm(level) in LEVEL_SCORE_NORM:
        return LEVEL_SCORE_NORM[_norm(level)], "level chart"
    if league in art["league_lscore"]:
        return art["league_lscore"][league], "league (dataset)"
    if level in art["level_lscore"]:
        return art["level_lscore"][level], "level (dataset)"
    return art["numeric_medians"]["L-SCORE"], "dataset average"


def _index(opts, v):
    return opts.index(v) if v in opts else None


def cat_options(col):
    opts = [o for o in art["categorical_options"][col] if o not in ("MISSING", "OTHER", "NAN")]
    return opts + [OTHER]


def label(v):
    return VALUE_LABEL.get(v, v)


def where_played(d=None, season_word="age-17 season"):
    """Team / League / Level / Team Score pickers. Team, league and level
    cascade: a known team narrows its league and level. `d` pre-fills them
    when editing a saved season. Returns team, league, level, team_score."""
    d = d or {}
    teams = list(art["team_info"].keys())
    if d.get("team") and d["team"] not in teams and d["team"] != OTHER:
        teams.append(d["team"])  # a team the player typed in earlier
    team = st.selectbox("Team", teams + [OTHER], index=_index(teams + [OTHER], d.get("team")),
                        placeholder="Start typing your team name...",
                        accept_new_options=True,
                        help="Not in the list? Just type your team's name. You'll then "
                             "fill in the league, level, and Team Score yourself.")
    ti = art["team_info"].get(team, {})
    known_leagues = ti.get("leagues", [])
    known_levels = ti.get("levels", [])

    if known_leagues:
        league_opts = known_leagues + [l for l in art["all_leagues"] if l not in known_leagues] + [OTHER]
    else:
        league_opts = art["all_leagues"] + [OTHER]
    li = _index(league_opts, d.get("league"))
    league = st.selectbox("League", league_opts,
                          index=li if li is not None else (0 if known_leagues else None),
                          placeholder="Select your league...",
                          help="Auto-narrowed to your team's league(s) when the team is recognized.")

    if known_levels:
        level_opts = known_levels + [l for l in art["all_levels"] if l not in known_levels]
    else:
        level_opts = list(art["all_levels"])
    covered = {_norm(l) for l in level_opts}
    level_opts += [l for l in LEVEL_SCORE if _norm(l) not in covered]
    level_opts += [OTHER]
    vi = _index(level_opts, d.get("level"))
    level = st.selectbox("Level", level_opts,
                         index=vi if vi is not None else (0 if known_levels else None),
                         placeholder="Select your level...",
                         help="Your league tier score (L-SCORE) is set automatically from this.")

    _ts = d.get("team_score") if d.get("team_score") is not None else ti.get("team_score")
    team_score = st.number_input(
        "Team Score (from MyHockeyRankings)", min_value=0.0, max_value=100.0,
        value=float(_ts) if _ts else None,
        step=1.0, placeholder="e.g. 85",
        help="Your team's rating on MyHockeyRankings for the team you played for "
             f"during your {season_word}. Most ratings fall between 60 and 100. "
             "Look up your team on [MyHockeyRankings.com](https://myhockeyrankings.com).")
    return team, league, level, team_score


def height_input(default_cm=None):
    default_cm = int(default_cm or art["numeric_medians"]["Height_cm"])
    unit = st.radio("Height units", ["cm", "ft / in"], horizontal=True)
    if unit == "cm":
        return st.number_input("Height (cm)", min_value=150, max_value=210, value=default_cm)
    _in = round(default_cm / 2.54)
    hc1, hc2 = st.columns(2)
    feet = hc1.number_input("Feet", min_value=4, max_value=7, value=_in // 12)
    inches = hc2.number_input("Inches", min_value=0, max_value=11, value=_in % 12)
    height = min(max(int(round((feet * 12 + inches) * 2.54)), 150), 210)
    st.caption(f"= {height} cm")
    return height


def model_inputs(team, league, level, team_score, l_score, gp, g_tot, a_tot, pim_tot,
                 pos, shoots, nation, birth_country, height, birth_month):
    """The exact dictionary the model reads (see explain.build_feature_row)."""
    return {
        "League (17, per-game)": _clean(league),
        "Level": _clean(level),
        "Team (17, per-game)": _clean(team),
        "ForwardPos": _clean(pos),
        "Shoots": _clean(shoots),
        "Nation": _clean(nation),
        "Birth_Country": _clean(birth_country),
        "Team Score": team_score,
        "L-SCORE": l_score,
        "Competition Score": None,  # derived: Team Score × L-SCORE
        "GP (17)": gp,
        "G/GP (17)": g_tot / gp,
        "A/GP (17)": a_tot / gp,
        "PIM/GP (17)": pim_tot / gp,
        "Height_cm": height,
        "Birth_Month": birth_month,
    }


def _shown(v):
    return "Not listed" if v in (None, OTHER, "MISSING", "NAN") else VALUE_LABEL.get(v, str(v))


def _ft_in(cm):
    total = round(cm / 2.54)
    return f"{total // 12}'{total % 12}\""


def go(page):
    st.session_state.page = page
    st.session_state.scroll_top = True


def _scroll_to_top():
    """Streamlit keeps the scroll position across page switches; reset it once."""
    if st.session_state.pop("scroll_top", False):
        st.html("<script>setTimeout(() => document.querySelector("
                "'[data-testid=\"stMain\"]')?.scrollTo(0, 0), 50)</script>",
                unsafe_allow_javascript=True)


st.session_state.setdefault("page", "landing")
st.session_state.setdefault("chat", [])
st.session_state.setdefault("pending_q", None)
st.session_state.setdefault("q_count", 0)  # chat questions this visit; not reset by New Analysis
st.session_state.setdefault("sid", uuid.uuid4().hex[:12])  # links season_log to contacts

# Accounts are on only when sign-in and the database are set up in secrets.
ACCOUNTS = accounts.enabled()
SUB = accounts.signed_in_sub() if ACCOUNTS else None   # who is signed in (Auth0 ID)
ME = accounts.get_user(SUB) if SUB else None           # their saved account, once created


def sign_in_button(text="Sign in / Create account", **kw):
    st.button(text, on_click=st.login, args=("auth0",), **kw)


# =============================================================================
# Landing page
# =============================================================================
def contact_form():
    """Optional sign-up, saved to the 'contacts' tab only with consent."""
    if st.session_state.get("contact_saved"):
        st.success("Thanks! We'll be in touch.")
        return
    with st.form("contact"):
        st.markdown("#### 📬 Stay in touch (optional)")
        st.caption("Want updates or to help with our research? Every field is optional, "
                   "and you can analyze your season without filling this in.")
        c1, c2 = st.columns(2)
        name = c1.text_input("Name")
        email = c2.text_input("Email")
        cur_team = c1.text_input("Current team")
        hometown = c2.text_input("Where you're from")
        consent = st.checkbox(
            f"I agree that {APP_NAME} may store this information, link it to the seasons "
            "I analyze, and contact me about the project. I am 18 or older, or I have a "
            "parent or guardian's permission.")
        if st.form_submit_button("Submit"):
            if not consent:
                st.warning("Please check the consent box to submit.")
            elif not (name or email or cur_team or hometown):
                st.warning("Fill in at least one field.")
            elif log_row("contacts", {
                    "timestamp": _now(), "session_id": st.session_state.sid,
                    "name": name.strip(), "email": email.strip(),
                    "current team": cur_team.strip(), "hometown": hometown.strip(),
                    "consent": True}):
                st.session_state.contact_saved = True
                st.rerun()
            else:
                st.error("Sorry, we couldn't save that right now. Please try again in a "
                         f"minute, or email us at {CONTACT_EMAIL}.")


def landing_page():
    _, mid, _ = st.columns([1, 2, 1])
    with mid:
        if LOGO.exists():
            st.image(str(LOGO), width="stretch")
        else:
            st.markdown(f"<h1 style='text-align:center;font-size:3.2rem;margin-bottom:0'>🏒 {APP_NAME}</h1>",
                        unsafe_allow_html=True)
    st.markdown("<h2 style='text-align:center;margin-top:0.5rem'>See where your season fits.</h2>",
                unsafe_allow_html=True)
    st.markdown("<p style='text-align:center;font-size:1.1rem'>Compare your age-17 season to players "
                "who reached college hockey.</p>", unsafe_allow_html=True)
    st.write("")
    s1, s2, s3 = st.columns(3)
    s1.metric("Historical players", N_PLAYERS)
    s2.metric("Explainable AI", "Transparent")
    s3.metric("Presented at", "MIT URTC 2026")

    st.write("")
    c1, c2, c3 = st.columns(3)
    with c1, st.container(border=True):
        st.markdown("#### 📊 Compare")
        st.write("Benchmark your season against thousands of players who later reached college hockey.")
    with c2, st.container(border=True):
        st.markdown("#### 🔍 Understand")
        st.write("See which performance and league factors most influence your comparison.")
    with c3, st.container(border=True):
        st.markdown("#### 📈 Improve")
        st.write("Get evidence-based guidance and a concrete next step for your development.")

    st.write("")
    if ACCOUNTS:
        _, b, _ = st.columns([1, 1.6, 1])
        with b:
            sign_in_button(type="primary", use_container_width=True)
            st.caption("Save your seasons, log games, and track your pathway over time.")
            st.button("Try a read without an account  →", use_container_width=True,
                      on_click=go, args=("input",))
            st.button("⭐ Read reviews", use_container_width=True, on_click=go, args=("reviews",))
        st.write("")
        contact_form()
    else:
        contact_form()
        _, b, _ = st.columns([1, 1.2, 1])
        b.button("Analyze My Season  →", type="primary", use_container_width=True,
                 on_click=go, args=("input",))

    st.info(f"{APP_NAME} is a research prototype based on historical player records. It does not "
            "predict individual outcomes, evaluate a player's ultimate potential, or guarantee a "
            "future collegiate level. Use results alongside coaching, scouting, academics, and "
            "personal development goals.")
    st.markdown(f"<p style='text-align:center'>Built on historical college hockey player data · "
                f"<a href='mailto:{CONTACT_EMAIL}'>Contact</a></p>", unsafe_allow_html=True)


# =============================================================================
# Input page
# =============================================================================
def input_page():
    st.button("← Home", on_click=go, args=("landing",))
    st.title(APP_NAME)
    st.caption("College hockey pathway estimate for youth forwards, based on your age-17 season. "
               "This is a research prototype — it reads patterns in historical data; it does not scout you.")

    # ---------------- Where you played (cascading) ----------------
    st.subheader("Where you played (age-17 season)")
    team, league, level, team_score = where_played()
    l_score, src = lscore_for(league, level)

    # ---------------- Season ----------------
    st.subheader("Your season")
    _med_gp = int(art["numeric_medians"]["GP (17)"])
    c1, c2, c3 = st.columns(3)
    with c1:
        gp = st.number_input("Games played", min_value=1, max_value=100, value=_med_gp)
        g_tot = st.number_input("Total goals", min_value=0, max_value=200,
                                value=int(round(art["numeric_medians"]["G/GP (17)"] * _med_gp)))
    with c2:
        a_tot = st.number_input("Total assists", min_value=0, max_value=200,
                                value=int(round(art["numeric_medians"]["A/GP (17)"] * _med_gp)))
        pim_tot = st.number_input("Total PIM", min_value=0, max_value=500,
                                  value=int(round(art["numeric_medians"]["PIM/GP (17)"] * _med_gp)))
    with c3:
        st.metric("Points per game", f"{(g_tot + a_tot) / gp:.2f}")

    # ---------------- About you ----------------
    st.subheader("About you")
    c4, c5, c6 = st.columns(3)
    with c4:
        pos = st.selectbox("Position", cat_options("ForwardPos"), format_func=label)
        shoots = st.selectbox("Shoots", cat_options("Shoots"), format_func=label)
    with c5:
        height = height_input()
        birth_month = st.selectbox("Birth month", list(range(1, 13)),
                                   index=int(art["numeric_medians"]["Birth_Month"]) - 1,
                                   format_func=lambda m: calendar.month_name[m])
    with c6:
        nation = st.selectbox("Nation", cat_options("Nation"), format_func=label)
        birth_country = st.selectbox("Birth country", cat_options("Birth_Country"),
                                     format_func=label)

    ready = (team is not None and league is not None and level is not None
             and team_score is not None)
    if not ready:
        st.info("Select your team, league, level, and Team Score to continue.")
    use_llm = st.toggle("AI-written explanation", value=True,
                        help="On = your season details (never your name) are sent to an "
                             "outside AI service to write your explanation. Off = rule-based "
                             "template. The template is also the automatic fallback if the "
                             "LLM is slow, unavailable, or misbehaves.")
    submitted = st.button("Analyze My Season", type="primary", use_container_width=True,
                          disabled=not ready)
    st.caption(f"{APP_NAME} saves the season details you enter to improve the tool. If you "
               "signed up on the home page, they are linked to your sign-up. With AI-written "
               "explanation on, your season details (never your name) are also sent to an "
               "outside AI service.")

    if submitted:
        inputs = model_inputs(team, league, level, team_score, l_score, gp, g_tot, a_tot,
                              pim_tot, pos, shoots, nation, birth_country, height, birth_month)
        st.session_state.back_to = "input"
        with st.spinner("Analyzing your season..."):
            r = st.session_state.result = run_analysis(inputs, use_llm, src)
            if not SUB:  # signed-in reads live in the database, not the Sheet
                log_row("season_log", {
                    "timestamp": _now(), "session_id": st.session_state.sid,
                    **inputs, "Total goals": g_tot, "Total assists": a_tot, "Total PIM": pim_tot,
                    "L-SCORE source": src, "AI explanation on": use_llm,
                    "top1": r["t1"], "top2": r["t2"], "tier": r["tier"], "gap": r["gap"],
                    **{f"sim_{c}": p for c, p in zip(art["classes"], r["proba"])},
                    "explanation source": r["source"],
                })
        st.session_state.chat = []
        st.session_state.pending_q = None
        go("results")
        st.rerun()


def run_analysis(inputs, use_llm, lscore_src):
    t0 = time.perf_counter()
    row_df = build_feature_row(inputs, art)
    proba, shap_row = predict_with_shap(row_df, art)
    fv = {f: row_df.iloc[0][f] for f in art["feature_cols"]}
    template_report, tier, t1, t2, gap = generate_player_report(shap_row, fv, proba, art)
    facts = result_facts(shap_row, proba, art, inputs)

    report, source, llm_err, llm_ms = template_report, "template", None, None
    if use_llm and tier != "guard":
        t_llm = time.perf_counter()
        llm_text, llm_src, llm_err = generate_llm_explanation(
            get_client(), shap_row, proba, art, player=inputs)
        llm_ms = (time.perf_counter() - t_llm) * 1000
        if llm_src == "llm":
            report, source = llm_text, "llm"

    top = sorted(
        ((art["feature_cols"][k], float(shap_row[art["class_index"][t1]][k]))
         for k in range(len(art["feature_cols"]))),
        key=lambda x: -abs(x[1]))
    return dict(inputs=inputs, row=row_df.iloc[0].to_dict(), proba=list(map(float, proba)),
                tier=tier, t1=t1, t2=t2, gap=gap, facts=facts, report=report,
                template=template_report, source=source, llm_err=llm_err, llm_ms=llm_ms,
                top=top, lscore_src=lscore_src, elapsed_ms=(time.perf_counter() - t0) * 1000)


# =============================================================================
# Results page
# =============================================================================
def _factor_line(feat, r):
    """Short, verifiable descriptor for a contributing factor."""
    inp = r["inputs"]
    if feat in ("G/GP (17)", "A/GP (17)", "PIM/GP (17)"):
        return f"{inp[feat]:.2f} per game"
    if feat == "TP/GP (17)":
        return f"{inp['G/GP (17)'] + inp['A/GP (17)']:.2f} points per game"
    if feat == "Prod_x_Comp":
        return (f"{inp['G/GP (17)'] + inp['A/GP (17)']:.2f} points per game "
                "against your level of competition")
    if feat == "G_to_A_ratio":
        return f"{inp['G/GP (17)']:.2f} goals and {inp['A/GP (17)']:.2f} assists per game"
    if feat == "GP (17)":
        return f"{inp['GP (17)']}-game season"
    if feat == "Height_cm":
        return f"{inp['Height_cm']} cm ({_ft_in(inp['Height_cm'])})"
    if feat == "Birth_Month":
        return calendar.month_name[inp["Birth_Month"]]
    if feat == "League (17, per-game)":
        return _shown(inp[feat])
    if feat == "Level":
        return _shown(inp["Level"])
    if feat == "Team (17, per-game)":
        return _shown(inp[feat])
    if feat in ("Team Score", "Competition Score", "L-SCORE"):
        return "based on your team and league"
    return _shown(inp.get(feat))


def ppg_vs_benchmark(tp, f):
    """(verdict, badge, division) for points per game against the typical
    future player at the target division, or None without a benchmark."""
    mark = (f["bench"] or {}).get("tppg")
    if mark is None:
        return None
    div = PATHWAY[f["target"]]
    if tp > mark + 0.05:
        return "above", "Above typical", div
    if tp < mark - 0.05:
        return "below", "Room to grow", div
    return "right at", "On pace", div


def results_page():
    r = st.session_state.get("result")
    if not r:
        go("input")
        st.rerun()
    inp, f = r["inputs"], r["facts"]
    guard = r["tier"] == "guard"
    clear_lean = r["gap"] >= CLEAR_LEAN

    back = st.session_state.get("back_to", "input")
    st.button("← Back" if back != "input" else "← Back to input", on_click=go, args=(back,))
    if r.get("note"):
        st.warning(r["note"])
    left, right = st.columns([1.15, 1])
    with left:
        st.markdown("## Your Hockey Pathway")
        if guard:
            st.markdown("### No confident call on this one")
            st.write("Your profile sits between pathways without a clear resemblance to any single one.")
        else:
            st.write("Your profile most closely resembles")
            st.markdown(f"<h1 style='margin:0;font-size:2.8rem'>{PATHWAY[r['t1']]}</h1>",
                        unsafe_allow_html=True)
            if not clear_lean:
                st.markdown(f"#### with {PATHWAY[r['t2']]} also a realistic pathway")
        st.info("This assessment is based on historical player patterns and is not a scouting "
                "evaluation. Coaches, development opportunities, academics, and personal choices "
                "all influence future outcomes.")
    with right, st.container(border=True):
        st.markdown("#### Your Profile")
        p1, p2 = st.columns(2)
        p1.markdown(f"**Position**  \n{_shown(inp['ForwardPos'])}")
        p2.markdown(f"**Shoots**  \n{_shown(inp['Shoots'])}")
        p1.markdown(f"**Height**  \n{inp['Height_cm']} cm ({_ft_in(inp['Height_cm'])})")
        p2.markdown(f"**Birth month**  \n{calendar.month_name[inp['Birth_Month']]}")
        p1.markdown(f"**Nation**  \n{_shown(inp['Nation'])}")
        p2.markdown(f"**Birth country**  \n{_shown(inp['Birth_Country'])}")
        st.markdown(f"**Team**  \n{_shown(inp['Team (17, per-game)'])}")
        st.markdown(f"**League**  \n{_shown(inp['League (17, per-game)'])} · {_shown(inp['Level'])}")
        st.markdown(f"**Season used**  \n{r.get('season_used', 'Age-17 season')}")

    # ---------------- Three cards ----------------
    if not guard and f["block"]:
        tp = inp["G/GP (17)"] + inp["A/GP (17)"]
        k1, k2, k3 = st.columns(3)
        with k1, st.container(border=True):
            st.markdown("#### ⭐ Strongest Asset")
            cat, _, detail = f["facts"][0].partition(":")
            st.markdown(f"**{STRENGTH_TITLE.get(cat.strip(), cat.strip().title())}**")
            st.write(detail.strip()[:1].upper() + detail.strip()[1:] + ".")
        with k2, st.container(border=True):
            st.markdown("#### 📈 Key Performance")
            st.markdown(f"**{tp:.2f} Points Per Game**")
            line = (f"{inp['G/GP (17)']:.2f} goals and {inp['A/GP (17)']:.2f} assists per game "
                    f"across {inp['GP (17)']} games")
            b = ppg_vs_benchmark(tp, f)
            if b:
                verdict, tag, div = b
                line += f" is {verdict} what future {div} forwards typically produced {f['scope']}."
                st.write(line)
                st.badge(tag)
            else:
                st.write(line + ".")
        with k3, st.container(border=True):
            st.markdown("#### 🎯 Next Step")
            hint = f["hint"] or "Keep building your all-around game season over season."
            st.write(hint[:1].upper() + hint[1:].rstrip(".") + ".")

    # ---------------- Comparison bars + factors ----------------
    b1, b2 = st.columns(2)
    with b1, st.container(border=True):
        st.markdown("#### How You Compare to Other Pathways")
        st.caption("Similarity to players who reached each level (longer bar = more similar).")
        order = [c for c in ("D1", "D3", "ACHA") if c in art["classes"]]
        order += [c for c in art["classes"] if c not in order]
        for c in order:
            st.progress(min(max(r["proba"][list(art["classes"]).index(c)], 0.0), 1.0),
                        text=PATHWAY.get(c, c))
        st.caption("These are similarity scores, not probabilities or predictions.")
    with b2, st.container(border=True):
        st.markdown("#### Why This Result?")
        st.caption("Top factors that influenced this comparison.")
        for i, (feat, s) in enumerate(r["top"][:5], 1):
            direction = "supports this comparison" if s > 0 else "pulls away from it"
            st.markdown(f"**{i}. {FEATURE_LABEL.get(feat, feat)}**  \n"
                        f"{_factor_line(feat, r)} — {direction}.")

    # ---------------- Written read ----------------
    with st.expander("Read the full write-up", expanded=guard):
        st.write(r["report"])
        st.caption(f"Estimates reflect historical patterns among ~{N_PLAYERS} forwards and are "
                   "not a scouting evaluation. Coaches who see you play are the best guide.")

    # ---------------- Ask EliteInSight ----------------
    st.divider()
    st.markdown(f"#### 💬 Ask {APP_NAME}")
    st.caption("Have questions about your results? Ask about your pathway, stats, or next steps. "
               "Answers draw on historical player patterns. Your questions and season details "
               "are sent to an outside AI service to write the answers.")
    out_of_questions = st.session_state.q_count >= MAX_QUESTIONS
    if not st.session_state.chat and not out_of_questions:
        qc = st.columns(2)
        for i, q in enumerate(SUGGESTED_QUESTIONS):
            if qc[i % 2].button(q, key=f"sq{i}", use_container_width=True):
                st.session_state.pending_q = q
    for m in st.session_state.chat:
        with st.chat_message(m["role"]):
            st.write(m["content"])
    # Inside a container the chat box renders inline. A top-level st.chat_input is
    # pinned to the bottom and makes Streamlit auto-scroll the page to the bottom.
    if out_of_questions:
        st.info(f"You've reached the limit of {MAX_QUESTIONS} questions for this visit. "
                f"For more help, email us at {CONTACT_EMAIL}.")
        question = None
    else:
        typed = st.container().chat_input(f"Ask {APP_NAME} a question...",
                                          max_chars=MAX_QUESTION_CHARS)
        question = typed or st.session_state.pending_q
    if question:
        st.session_state.pending_q = None
        st.session_state.q_count += 1
        with st.chat_message("user"):
            st.write(question)
        with st.chat_message("assistant"), st.spinner("Thinking..."):
            answer, err = answer_followup(get_client(), f["block"], r["report"],
                                          st.session_state.chat, question)
            if answer is None:
                answer = ("I can't give a good answer to that one right now. Try asking about "
                          "your next step, the leagues to target, or what your read means — "
                          "and your coaches are the best source for anything beyond your stats.")
            st.write(answer)
        st.session_state.chat += [{"role": "user", "content": question},
                                  {"role": "assistant", "content": answer}]
        st.session_state.last_chat_err = err
        st.rerun()

    st.write("")
    if ME and accounts.should_ask_for_review(ME):
        review_prompt()
    if ACCOUNTS and not SUB:
        with st.container(border=True):
            st.markdown("**Want to keep your reads and track your progress?**")
            st.caption("Create a free account to save your seasons, log games, and see how your "
                       "pathway read changes. Signing in starts a fresh page, so this read won't "
                       "carry over, but your next one will be saved.")
            sign_in_button()
    n1, n2 = st.columns(2)
    if back == "input":
        n1.button("🔄 New Analysis", type="primary", use_container_width=True,
                  on_click=lambda: (st.session_state.pop("result", None), go("input")))
    else:
        n1.button("🏠 Back to my dashboard", type="primary", use_container_width=True,
                  on_click=go, args=("home",))
    n2.markdown(f"<p style='text-align:center;padding-top:0.5rem'>"
                f"<a href='mailto:{CONTACT_EMAIL}'>Contact {APP_NAME}</a></p>",
                unsafe_allow_html=True)

    # ---------------- Developer detail ----------------
    if _is_dev():
        with st.expander("Developer detail (not player-facing)"):
            st.write({c: f"{p:.1%}" for c, p in zip(art["classes"], r["proba"])})
            st.write(f"Tier: {r['tier']} | top-1: {r['t1']} | top-2: {r['t2']} | gap: {r['gap']:.3f}")
            st.write(f"Derived L-SCORE: {inp['L-SCORE']} (source: {r['lscore_src']}) | "
                     f"Team Score: {inp['Team Score']}")
            st.write(f"Model-side team value: {r['row']['Team (17, per-game)']} | "
                     f"league value: {r['row']['League (17, per-game)']}")
            st.write(f"Explanation source: {r['source']} "
                     f"({MODEL_ID if r['source'] == 'llm' else 'rule-based'})"
                     + (f" | LLM call: {r['llm_ms']:.0f} ms" if r["llm_ms"] is not None else ""))
            if r["llm_err"]:
                st.write(f"LLM fallback reason: {r['llm_err']}")
            if r["source"] == "llm":
                st.write(f"Template (for comparison): {r['template']}")
            if st.session_state.get("last_chat_err"):
                st.write(f"Last chat fallback reason: {st.session_state.last_chat_err}")
            st.write(f"End-to-end latency: {r['elapsed_ms']:.0f} ms")
            st.write({f_: round(s, 3) for f_, s in r["top"][:8]})
            if f["block"]:
                st.code(f["block"])


# =============================================================================
# Accounts: onboarding, dashboard, seasons, games, profile
# (shown only when accounts are set up and someone is signed in)
# =============================================================================
MONTHS = list(range(1, 13))


def _month(m):
    return calendar.month_name[m]


def current_season_start(today=None):
    """Hockey seasons start in the fall: in March 2026 we're in 2025-26."""
    today = today or date.today()
    return today.year if today.month >= 8 else today.year - 1


def current_player(players):
    ids = [p["id"] for p in players]
    if st.session_state.get("player_id") not in ids:
        st.session_state.player_id = ids[0]
    return next(p for p in players if p["id"] == st.session_state.player_id)


def nav(players):
    tabs = [("home", "🏠 Home"), ("seasons", "📋 Seasons"), ("post_game", "➕ Post Game"),
            ("reviews", "⭐ Reviews"), ("profile", "👤 Profile")]
    if is_owner():
        tabs.append(("admin", "🛠 Admin"))
    for col, (pg, text) in zip(st.columns(len(tabs)), tabs):
        col.button(text, on_click=go, args=(pg,), use_container_width=True,
                   type="primary" if st.session_state.page == pg else "secondary")
    if len(players) > 1:
        names = {p["id"]: p["display_name"] for p in players}
        st.selectbox("Player", list(names), format_func=names.get, key="player_id")


def onboarding_page():
    st.title(f"Welcome to {APP_NAME}")
    if st.session_state.get("age_blocked"):
        st.info("Thanks for your interest! Players under 13 need a parent or guardian to create "
                "the account. Ask a parent to sign up and add you as a player.")
        st.button("Sign out", on_click=st.logout)
        return
    st.write("A few quick questions to set up your account.")
    role = st.radio("Who is creating this account?",
                    ["I'm the player", "I'm a parent or guardian"], index=None)
    c1, c2 = st.columns(2)
    by = c1.number_input("Your birth year", min_value=1920, max_value=date.today().year,
                         value=None, step=1, placeholder="Year")
    bm = c2.selectbox("Your birth month", MONTHS, index=None, format_func=_month,
                      placeholder="Month")
    consent = st.checkbox(
        f"I agree that {APP_NAME} may store the player details, seasons, and games I enter "
        "so I can track them. I can download or delete everything at any time from Profile.")
    stay = st.checkbox(f"{APP_NAME} may email me about updates and research (optional).")
    if st.button("Continue", type="primary"):
        if role is None or by is None or bm is None:
            st.warning("Please answer all three questions.")
        elif not consent:
            st.warning("Please check the box to agree, so we can save your information.")
        else:
            age = accounts.age_on(int(by), bm)
            if role == "I'm the player" and age < accounts.MIN_AGE:
                st.session_state.age_blocked = True  # don't let them just change the year
                st.rerun()
            elif role != "I'm the player" and age < accounts.ADULT_AGE:
                st.warning("Parent and guardian accounts are for adults 18 and older.")
            else:
                accounts.create_user(SUB, st.user.get("email"),
                                     "player" if role == "I'm the player" else "parent",
                                     int(by), bm, stay)
                st.rerun()


def player_form(p=None):
    """Create (p=None) or edit a player profile. Returns True when saved."""
    parent = ME["role"] == "parent"
    d = p or {}
    name = st.text_input("First name or nickname", value=d.get("display_name", ""),
                         max_chars=40, help="Only a first name or nickname. No last names needed.")
    c1, c2 = st.columns(2)
    pos_opts = accounts.POSITIONS
    pos = c1.selectbox("Position", pos_opts, index=_index(pos_opts, d.get("position")),
                       format_func=lambda v: {"D": "Defense", "G": "Goalie"}.get(v, label(v)),
                       placeholder="Select...",
                       help="Pathway reads currently cover forwards (Center, Wing, Forward). "
                            "Defense and goalies can still track seasons and games.")
    sh_opts = cat_options("Shoots")
    shoots = c2.selectbox("Shoots", sh_opts, index=_index(sh_opts, d.get("shoots")),
                          format_func=label, placeholder="Select...")
    if parent:
        by = c1.number_input("Player's birth year", min_value=1990, max_value=date.today().year,
                             value=d.get("birth_year"), step=1, placeholder="Year")
        bm = c2.selectbox("Player's birth month", MONTHS, index=_index(MONTHS, d.get("birth_month")),
                          format_func=_month, placeholder="Month")
    else:  # the account holder is the player
        by, bm = ME["birth_year"], ME["birth_month"]
    n_opts, b_opts = cat_options("Nation"), cat_options("Birth_Country")
    nation = c1.selectbox("Nation", n_opts, index=_index(n_opts, d.get("nation", OTHER)),
                          format_func=label)
    bc = c2.selectbox("Birth country", b_opts, index=_index(b_opts, d.get("birth_country", OTHER)),
                      format_func=label)
    if st.button("Save player", type="primary"):
        if not name.strip() or pos is None or shoots is None or by is None or bm is None:
            st.warning("Please fill in every field.")
            return False
        accounts.save_player(ME["id"], dict(display_name=name.strip(), position=pos, shoots=shoots,
                                            birth_year=int(by), birth_month=bm, nation=nation,
                                            birth_country=bc),
                             p["id"] if p else None)
        return True
    return False


def new_player_page():
    st.title("Set up your player profile" if ME["role"] == "player" else "Add your player")
    st.caption("Used for pathway reads. We never show it publicly.")
    if player_form():
        go("seasons")
        st.session_state.adding_season = True
        st.rerun()


def _ppg(s):
    return (s["g"] + s["a"]) / s["gp"] if s["gp"] else None


def read_blocker(p, s):
    """Why this season can't get a pathway read, or None if it can."""
    if p["position"] not in accounts.READ_POSITIONS:
        return "Pathway reads currently cover forwards only. You can still track every season and game."
    if s["gp"] < 1:
        return "Add at least one game to get a pathway read."
    if s["team_score"] is None:
        return "Add your Team Score to get a pathway read."
    return None


def read_note(p, start_year, status=None, gp=None):
    """Honest labels for reads outside what the model was built on."""
    notes = []
    age = accounts.season_age(p["birth_year"], start_year)
    if age != 17:
        notes.append(f"Preview: this is your age-{age} season, and {APP_NAME} was built on "
                     "age-17 seasons, so treat this as a direction, not a read.")
    if status == "in_progress":
        notes.append(f"This season is still in progress ({gp} games so far). Games played counts "
                     "in the read, so it will firm up as the season fills in.")
    return " ".join(notes) or None


def _show(r, p, start_year, note):
    r.update(note=note, season_used=f"{accounts.season_label(start_year)} season "
                                    f"(age {accounts.season_age(p['birth_year'], start_year)})")
    st.session_state.result = r
    st.session_state.back_to = "home"
    st.session_state.chat = []
    st.session_state.pending_q = None
    go("results")


def read_season(p, s, use_llm):
    l_score, src = lscore_for(s["league"], s["level"])
    inputs = model_inputs(s["team"], s["league"], s["level"], s["team_score"], l_score,
                          s["gp"], s["g"], s["a"], s["pim"], p["position"], p["shoots"],
                          p["nation"], p["birth_country"], s["height_cm"], p["birth_month"])
    with st.spinner("Analyzing your season..."):
        r = run_analysis(inputs, use_llm, src)
    accounts.save_read(ME["id"], p["id"], s["id"], r)
    _show(r, p, s["start_year"], read_note(p, s["start_year"], s["status"], s["gp"]))
    st.rerun()


@st.cache_data(max_entries=100, show_spinner=False)
def replay(inputs_json):
    """Re-run the model on saved inputs, without the AI write-up."""
    return run_analysis(json.loads(inputs_json), False, "saved read")


def open_read(p, rd):
    r = dict(replay(json.dumps(rd["inputs"], sort_keys=True)))
    r.update(report=rd["report"], source=rd["report_source"])
    note = read_note(p, rd["start_year"]) if rd["start_year"] else None
    if rd["model_version"] != accounts.model_version():
        note = ((note + " ") if note else "") + ("This read was saved with an earlier version of "
                                                 "the model; the bars and factors show the current one.")
    _show(r, p, rd["start_year"] or current_season_start(), note)


def home_page():
    players = accounts.players(ME["id"])
    p = current_player(players)
    nav(players)
    st.markdown(f"## {p['display_name']}")
    seasons = accounts.seasons(ME["id"], p["id"])
    reads = accounts.reads(ME["id"], p["id"])

    # ---------------- Hero: the current pathway read ----------------
    with st.container(border=True):
        if reads:
            rd = reads[0]
            r = replay(json.dumps(rd["inputs"], sort_keys=True))
            st.caption("YOUR CURRENT PATHWAY READ")
            if rd["tier"] == "guard":
                st.markdown("### No confident call yet")
            else:
                st.markdown(f"<h2 style='margin:0'>{PATHWAY[rd['t1']]}</h2>", unsafe_allow_html=True)
                if rd["gap"] < CLEAR_LEAN:
                    st.write(f"with {PATHWAY[rd['t2']]} also a realistic pathway")
            inp = rd["inputs"]
            tp = inp["G/GP (17)"] + inp["A/GP (17)"]
            b = ppg_vs_benchmark(tp, r["facts"]) if r["facts"]["block"] else None
            st.markdown(f"**{tp:.2f} points per game**"
                        + (f" · {b[0]} the typical future {b[2]} forward" if b else ""))
            if b:
                st.badge(b[1])
            season_txt = accounts.season_label(rd["start_year"]) if rd["start_year"] else "a saved season"
            st.caption(f"Based on your {season_txt} season · {rd['created_at']:%b %d, %Y}")
            st.button("Open full read", on_click=open_read, args=(p, rd))
        elif p["position"] not in accounts.READ_POSITIONS:
            st.markdown("### Track your seasons and games")
            st.write("Pathway reads currently cover forwards only, but you can track every "
                     "season and game here.")
        else:
            st.markdown("### Get your pathway read")
            st.write("Add your age-17 season (or your current one) to see which college pathway "
                     "your profile most resembles.")

    # ---------------- The two main actions ----------------
    a1, a2 = st.columns(2)
    a1.button("➕ Post Game", type="primary", use_container_width=True,
              on_click=go, args=("post_game",))
    if a2.button("📋 Add Season", use_container_width=True):
        st.session_state.adding_season = True
        go("seasons")
        st.rerun()

    # ---------------- Career chart ----------------
    played = [s for s in seasons if s["gp"]]
    if played:
        st.markdown("#### Points per game by season")
        by_season = {}
        for s in sorted(played, key=lambda s: s["start_year"]):
            t = by_season.setdefault(accounts.season_label(s["start_year"]), [0, 0])
            t[0] += s["g"] + s["a"]
            t[1] += s["gp"]
        chart = pd.DataFrame({"Your points per game": [v[0] / v[1] for v in by_season.values()]},
                             index=list(by_season))
        mark = ((r["facts"]["bench"] or {}).get("tppg") if reads and r["facts"]["block"] else None)
        if mark is not None:  # the same benchmark the hero card compares against
            chart[f"Typical future {PATHWAY[r['facts']['target']]} forward"] = mark
        st.line_chart(chart, y_label="Points per game")

    # ---------------- Recent games ----------------
    recent = accounts.games(ME["id"], p["id"], limit=5)
    st.markdown("#### Recent games")
    if recent:
        st.dataframe(_games_table(recent), hide_index=True, use_container_width=True)
    else:
        st.caption("No games posted yet. Tap **Post Game** after your next game.")

    # ---------------- Read history ----------------
    if len(reads) > 1:
        with st.expander(f"Read history ({len(reads)})"):
            for rd in reads:
                c1, c2 = st.columns([3, 1])
                name = "No confident call" if rd["tier"] == "guard" else PATHWAY[rd["t1"]]
                yr = accounts.season_label(rd["start_year"]) if rd["start_year"] else "deleted season"
                c1.write(f"{rd['created_at']:%b %d, %Y} · {yr} · **{name}**")
                c2.button("Open", key=f"open{rd['id']}", on_click=open_read, args=(p, rd))


def _games_table(rows):
    return pd.DataFrame([{
        "Date": g["game_date"], "Season": accounts.season_label(g["start_year"]),
        "Opponent": g["opponent"] or "", "Type": accounts.GAME_TYPES.get(g["game_type"], ""),
        "G": g["g"], "A": g["a"], "PTS": g["g"] + g["a"], "PIM": g["pim"],
        "+/-": g["plus_minus"], "Shots": g["shots"]} for g in rows])


def season_form(p, s=None):
    """Add (s=None) or edit one season. Returns True when saved or cancelled."""
    d = s or {}
    st.markdown("#### " + ("Edit season" if s else "Add a season"))
    years = list(range(current_season_start(), current_season_start() - 15, -1))
    start = st.selectbox("Season", years, index=_index(years, d.get("start_year")) or 0,
                         format_func=lambda y: f"{accounts.season_label(y)} "
                                               f"(age {accounts.season_age(p['birth_year'], y)})")
    team, league, level, team_score = where_played(d, season_word="season")
    status = st.radio("Status", ["complete", "in_progress"], horizontal=True,
                      index=0 if d.get("status", "complete") == "complete" else 1,
                      format_func={"complete": "Season finished",
                                   "in_progress": "Season in progress"}.get,
                      help="In progress: post each game as you play it and the totals update.")
    c1, c2, c3 = st.columns(3)
    gp = c1.number_input("Games played", min_value=0, max_value=100, value=d.get("gp", 0))
    g = c2.number_input("Goals", min_value=0, max_value=200, value=d.get("g", 0))
    a = c3.number_input("Assists", min_value=0, max_value=200, value=d.get("a", 0))
    pim = c1.number_input("PIM", min_value=0, max_value=500, value=d.get("pim", 0))
    pm = c2.number_input("+/- (optional)", min_value=-100, max_value=100,
                         value=d.get("plus_minus"), placeholder="—")
    with c3:
        last = next((x["height_cm"] for x in accounts.seasons(ME["id"], p["id"])), None)
        height = height_input(d.get("height_cm") or last)
    src_url = st.text_input("Stats link (optional)", value=d.get("source_url") or "",
                            placeholder="https://www.eliteprospects.com/player/...",
                            help="A link to your stats on Elite Prospects, GameSheet, or your "
                                 "league's site. Seasons with a link show as 'Linked source'.")
    b1, b2 = st.columns(2)
    if b1.button("Save season", type="primary", use_container_width=True):
        if team is None or league is None or level is None:
            st.warning("Please pick your team, league, and level.")
            return False
        if gp == 0 and (g or a or pim):
            st.warning("Games played is 0 but you entered stats. Please check games played.")
            return False
        if src_url and not src_url.startswith(("https://", "http://")):
            st.warning("The stats link should start with https://")
            return False
        accounts.save_season(ME["id"], p["id"], dict(
            start_year=start, team=team, league=league, level=level, team_score=team_score,
            height_cm=height, status=status, gp=gp, g=g, a=a, pim=pim, plus_minus=pm,
            source_url=src_url.strip() or None), s["id"] if s else None)
        return True
    return b2.button("Cancel", use_container_width=True)


def seasons_page():
    players = accounts.players(ME["id"])
    p = current_player(players)
    nav(players)
    st.markdown(f"## {p['display_name']}'s seasons")
    seasons = accounts.seasons(ME["id"], p["id"])

    editing = next((s for s in seasons if s["id"] == st.session_state.get("edit_season")), None)
    if editing or st.session_state.get("adding_season") or not seasons:
        with st.container(border=True):
            if not seasons and not editing:
                st.caption("Add your first season to see your pathway read. Start with your "
                           "age-17 season if you've played it, or your current one.")
            if season_form(p, editing):
                st.session_state.pop("edit_season", None)
                st.session_state.pop("adding_season", None)
                st.rerun()
        if not seasons:
            return
    else:
        st.button("➕ Add past or current season",
                  on_click=lambda: st.session_state.update(adding_season=True))

    # ---------------- EP-style table ----------------
    st.dataframe(pd.DataFrame([{
        "Season": accounts.season_label(s["start_year"]),
        "Age": accounts.season_age(p["birth_year"], s["start_year"]),
        "Team": _shown(s["team"]), "League": _shown(s["league"]), "Level": _shown(s["level"]),
        "GP": s["gp"], "G": s["g"], "A": s["a"], "TP": s["g"] + s["a"],
        "P/GP": round(_ppg(s), 2) if s["gp"] else None, "PIM": s["pim"], "+/-": s["plus_minus"],
        "Status": "In progress" if s["status"] == "in_progress" else "Final",
        "Source": "Linked source" if s["source_url"] else "Self-reported",
    } for s in seasons]), hide_index=True, use_container_width=True)

    # ---------------- Per-season actions ----------------
    use_llm = st.toggle("AI-written explanation", value=True,
                        help="On = your season details (never your name) are sent to an "
                             "outside AI service to write your explanation.")
    for s in seasons:
        with st.expander(f"{accounts.season_label(s['start_year'])} · {_shown(s['team'])}"):
            blocker = read_blocker(p, s)
            c1, c2, c3 = st.columns(3)
            if c1.button("Get pathway read", key=f"read{s['id']}", type="primary",
                         disabled=blocker is not None, use_container_width=True):
                read_season(p, s, use_llm)
            c2.button("Edit", key=f"edit{s['id']}", use_container_width=True,
                      on_click=lambda i=s["id"]: st.session_state.update(edit_season=i))
            if c3.button("Delete", key=f"del{s['id']}", use_container_width=True):
                accounts.delete_season(ME["id"], s["id"])
                st.rerun()
            if blocker:
                st.caption(blocker)
            elif note := read_note(p, s["start_year"], s["status"], s["gp"]):
                st.caption(note)
            if s["source_url"]:
                st.markdown(f"[Stats source]({s['source_url']})")


def post_game_page():
    players = accounts.players(ME["id"])
    p = current_player(players)
    nav(players)
    st.markdown("## Post Game")
    seasons = accounts.seasons(ME["id"], p["id"])
    if not seasons:
        st.info("Add the season you're playing first, then post each game to it.")
        if st.button("Add a season", type="primary"):
            st.session_state.adding_season = True
            go("seasons")
            st.rerun()
        return
    if done := st.session_state.pop("posted", None):
        st.success(done)

    ids = [s["id"] for s in seasons]
    names = {s["id"]: f"{accounts.season_label(s['start_year'])} · {_shown(s['team'])}"
             + (" (in progress)" if s["status"] == "in_progress" else "") for s in seasons}
    default = next((i for i, s in enumerate(seasons) if s["status"] == "in_progress"), 0)
    sid = st.selectbox("Season", ids, index=default, format_func=names.get)
    c1, c2 = st.columns(2)
    gdate = c1.date_input("Date", value=date.today(), max_value=date.today())
    opponent = c2.text_input("Opponent (optional)", max_chars=60)
    gtype = c1.selectbox("Game type", list(accounts.GAME_TYPES), format_func=accounts.GAME_TYPES.get)
    ha = c2.radio("Home or away (optional)", ["H", "A"], index=None, horizontal=True,
                  format_func={"H": "Home", "A": "Away"}.get)
    k1, k2, k3, k4 = st.columns(4)
    g = k1.number_input("Goals", min_value=0, max_value=10, value=0)
    a = k2.number_input("Assists", min_value=0, max_value=10, value=0)
    pim = k3.number_input("PIM", min_value=0, max_value=60, value=0)
    pm = k4.number_input("+/-", min_value=-10, max_value=10, value=None, placeholder="—")
    with st.expander("More stats (optional)"):
        shots = st.number_input("Shots on goal", min_value=0, max_value=30, value=None, placeholder="—")
    if g >= 5 or a >= 6 or pim >= 30:
        st.warning("That's a big game! Double-check the numbers before posting.")
    if st.button("Post Game", type="primary", use_container_width=True):
        ok = accounts.post_game(ME["id"], sid, dict(
            game_date=gdate, opponent=opponent.strip() or None, game_type=gtype, home_away=ha,
            g=g, a=a, pim=pim, plus_minus=pm, shots=shots))
        if ok:
            s = next(x for x in accounts.seasons(ME["id"], p["id"]) if x["id"] == sid)
            st.session_state.posted = (
                f"Game posted. {names[sid]}: {s['gp']} GP, {s['g']} G, {s['a']} A, "
                f"{s['g'] + s['a']} PTS ({_ppg(s):.2f} per game).")
            st.rerun()

    recent = accounts.games(ME["id"], p["id"], limit=20)
    if recent:
        st.markdown("#### Game log (last 20)")
        st.dataframe(_games_table(recent), hide_index=True, use_container_width=True)
        with st.expander("Fix a mistake"):
            gid = st.selectbox("Game", [x["id"] for x in recent],
                               format_func=lambda i: next(
                                   f"{x['game_date']} · {x['opponent'] or 'no opponent'} · "
                                   f"{x['g']}G {x['a']}A" for x in recent if x["id"] == i))
            if st.button("Delete this game"):
                accounts.delete_game(ME["id"], gid)
                st.session_state.posted = "Game deleted and removed from your season totals."
                st.rerun()


def profile_page():
    players = accounts.players(ME["id"])
    p = current_player(players)
    nav(players)
    st.markdown("## Profile & settings")

    with st.expander(f"Edit {p['display_name']}'s player profile"):
        if player_form(p):
            st.rerun()
    if ME["role"] == "parent":
        with st.expander("Add another player"):
            if player_form():
                st.rerun()

    st.markdown("#### Your data")
    stay = st.toggle(f"{APP_NAME} may email me about updates and research",
                     value=bool(ME["stay_in_touch"]))
    if stay != bool(ME["stay_in_touch"]):
        accounts.set_stay_in_touch(ME["id"], stay)
        st.rerun()
    st.download_button("Download my data", accounts.export_user(ME["id"]),
                       file_name="eliteinsight_my_data.json", mime="application/json")
    st.caption("Everything we store for this account: players, seasons, games, and reads.")

    with st.expander("Delete my account"):
        st.write("This permanently deletes your account and every player, season, game, and "
                 "read in it. It can't be undone.")
        st.caption(f"Your sign-in itself is held by our login provider. To remove it as well, "
                   f"email {CONTACT_EMAIL} after deleting.")
        if st.text_input("Type DELETE to confirm") == "DELETE":
            if st.button("Delete everything", type="primary"):
                accounts.delete_user(ME["id"])
                st.logout()

    st.divider()
    st.button("Sign out", on_click=st.logout)


# =============================================================================
# Reviews of EliteInSight, and the owner's admin page
# =============================================================================
REVIEW_HELP = (f"Found a bug, or want to tell us something privately? Email {CONTACT_EMAIL}. "
               "Private feedback never appears on this page.")


def is_owner():
    return bool(SUB) and accounts.is_owner()


def _plain(text):
    """Show user-written text as typed. Streamlit reads markdown, so without
    this a review could add links, images, or headings."""
    import html
    special = set(r"\`*_{}[]()#+-.!|~>$")
    return "".join("\\" + ch if ch in special else ch
                   for ch in html.escape(text or "", quote=False))


def _stars(n):
    return "★" * n + "☆" * (5 - n)


def review_prompt():
    """Asked after a result, of everyone who hasn't reviewed (never only
    happy users), at most once every two weeks."""
    with st.container(border=True):
        st.markdown(f"**How is {APP_NAME} working for you?**")
        stars = st.feedback("stars", key="prompt_stars")
        c1, c2 = st.columns([1, 3])
        if stars is not None:
            accounts.mark_review_asked(ME["id"])
            st.session_state.review_stars = stars + 1
            go("reviews")
            st.rerun()
        if c1.button("Not now"):
            accounts.mark_review_asked(ME["id"])
            st.rerun()
        c2.caption("Tap a star to write a short review. " + REVIEW_HELP)


def review_form(mine):
    """Write or edit this account's one review."""
    d = mine or {}
    key = "review_stars_widget"
    if key not in st.session_state:
        start = st.session_state.pop("review_stars", None) or d.get("stars")
        st.session_state[key] = start - 1 if start else None
    st.markdown("#### " + ("Edit your review" if mine else "Write a review"))
    stars = st.feedback("stars", key=key)
    title = st.text_input("Title (optional)", value=d.get("title") or "", max_chars=80)
    body = st.text_area("Your review (optional)", value=d.get("body") or "", max_chars=500,
                        placeholder="What did you use it for? What helped? What was missing or confusing?")
    players = accounts.players(ME["id"])
    default_name = d.get("display_name") or (players[0]["display_name"] if players else "")
    name = st.text_input("Name to show", value=default_name, max_chars=30,
                         help="A first name, nickname, or first name and last initial. "
                              "Please don't use your full name.")
    st.caption(f"Shown as **{name or '…'}** · {ME['role'].title()}. We never show your email, "
               "team, location, or photo.")
    insider = st.checkbox(f"I'm a friend, teammate, or relative of someone who makes {APP_NAME}.",
                          value=bool(d.get("insider")),
                          help="If so, your review will say so. That's the law for reviews (FTC).")
    public = st.checkbox("Post my review publicly on this page with the name above.",
                         value=bool(mine))
    c1, c2 = st.columns(2)
    if c1.button("Submit review", type="primary", use_container_width=True):
        if stars is None:
            st.warning("Please pick a star rating.")
        elif not name.strip():
            st.warning("Please add a name to show.")
        elif not public:
            st.warning("Please check the box to post publicly. For private feedback, email us.")
        else:
            accounts.save_review(ME["id"], stars + 1, title.strip(), body.strip(), name.strip(),
                                 accounts.model_version(), insider)
            st.session_state.pop(key, None)
            st.session_state.review_saved = True
            st.session_state.pop("writing_review", None)
            st.rerun()
    if c2.button("Cancel", use_container_width=True):
        st.session_state.pop(key, None)
        st.session_state.pop("writing_review", None)
        st.rerun()


def review_card(rv, can_report):
    with st.container(border=True):
        st.markdown(f"<span style='font-size:1.2rem;color:#f5a623'>{_stars(rv['stars'])}</span>"
                    + (f"&nbsp; **{_plain(rv['title'])}**" if rv["title"] else ""),
                    unsafe_allow_html=True)
        if rv["body"]:
            st.markdown(_plain(rv["body"]))
        bits = [_plain(rv["display_name"]), (rv["role"] or "").title(), f"{rv['created_at']:%b %d, %Y}"]
        if rv["verified"]:
            bits.append("✓ Ran a pathway read")
        if rv["insider"]:
            bits.append(f"Knows the {APP_NAME} team")
        st.caption(" · ".join(b for b in bits if b))
        if rv["owner_reply"]:
            with st.container(border=True):
                st.markdown(f"**Response from {APP_NAME}**")
                st.write(rv["owner_reply"])
        if can_report and st.button("Report", key=f"report{rv['id']}", type="tertiary"):
            accounts.report_review(ME["id"], rv["id"])
            st.toast("Thanks. We'll take a look.")


def reviews_page():
    if ME:
        nav(accounts.players(ME["id"]))
    else:
        st.button("← Home", on_click=go, args=("landing",))
    st.markdown(f"## What players and parents say about {APP_NAME}")
    counts = accounts.review_summary()
    n = sum(counts.values())

    # ---------------- Summary (average only once there are enough) ----------------
    with st.container(border=True):
        if n >= accounts.MIN_REVIEWS_FOR_AVERAGE:
            avg = sum(s * c for s, c in counts.items()) / n
            c1, c2 = st.columns([1, 2])
            c1.markdown(f"<h1 style='margin:0'>{avg:.1f}</h1>"
                        f"<span style='color:#f5a623;font-size:1.3rem'>{_stars(round(avg))}</span>",
                        unsafe_allow_html=True)
            c1.caption(f"{n} reviews")
            with c2:
                for s in range(5, 0, -1):
                    st.progress(counts[s] / n, text=f"{s} ★  ({counts[s]})")
        else:
            st.markdown(f"**{n} review{'s' if n != 1 else ''} so far.** {APP_NAME} is new. "
                        f"We'll show an average rating once there are "
                        f"{accounts.MIN_REVIEWS_FOR_AVERAGE} reviews.")
    st.caption("We post every review that follows our review policy, good or bad. New and "
               "edited reviews appear after a quick check, usually within 2 days.")
    with st.expander("Review policy"):
        st.write("We remove a review only if it is:")
        for reason in accounts.REMOVAL_REASONS.values():
            st.markdown(f"- {reason}")
        st.write("A low rating is never a reason to remove a review. Reviews from anyone who "
                 f"works on {APP_NAME}, or their family, must say so in the review. We never pay "
                 "or reward anyone for a review.")

    # ---------------- Your review ----------------
    if ME:
        mine = accounts.my_review(ME["id"])
        if st.session_state.pop("review_saved", False):
            st.success("Thanks! Your review will appear here after a quick check.")
        if st.session_state.get("writing_review") or "review_stars" in st.session_state or (
                "review_stars_widget" in st.session_state):
            with st.container(border=True):
                review_form(mine)
        elif mine:
            status = {"pending": "waiting for a quick check",
                      "published": "posted",
                      "removed": "removed ("
                                 + accounts.REMOVAL_REASONS.get(mine["removal_reason"] or "", "")
                                 + "). You can edit and resubmit it"}[mine["status"]]
            st.info(f"Your review ({_stars(mine['stars'])}) is {status}.")
            c1, c2 = st.columns(2)
            c1.button("Edit my review", use_container_width=True,
                      on_click=lambda: st.session_state.update(writing_review=True))
            if c2.button("Delete my review", use_container_width=True):
                accounts.delete_review(ME["id"])
                st.rerun()
        else:
            st.button("✍️ Write a review", type="primary",
                      on_click=lambda: st.session_state.update(writing_review=True))
    elif ACCOUNTS:
        sign_in_button("Sign in to write a review")
    st.caption(REVIEW_HELP)

    # ---------------- The reviews ----------------
    if n:
        c1, c2 = st.columns(2)
        sort = c1.selectbox("Sort by", ["newest", "highest", "lowest"],
                            format_func={"newest": "Newest", "highest": "Highest rated",
                                         "lowest": "Lowest rated"}.get)
        only = c2.pills("Stars", [5, 4, 3, 2, 1], format_func=lambda s: f"{s} ★")
        shown = [rv for rv in accounts.published_reviews(sort) if only is None or rv["stars"] == only]
        for rv in shown:
            review_card(rv, can_report=bool(ME) and rv["user_id"] != ME["id"])
        if not shown:
            st.caption("No reviews with that rating yet.")


def admin_page():
    if not is_owner():  # also checked by the router; never trust one check alone
        go("home")
        st.rerun()
    nav(accounts.players(ME["id"]))
    st.markdown("## Admin")
    st.caption("Only you can see this page. It shows players' data, so treat it carefully.")
    stats = accounts.admin_stats()
    for col, (k, v) in zip(st.columns(len(stats)), stats.items()):
        col.metric(k, v)

    t_reviews, t_players = st.tabs(["Reviews", "Players"])
    with t_reviews:
        status = st.segmented_control("Show", ["pending", "published", "removed"],
                                      default="pending", format_func=str.title)
        rows = accounts.admin_reviews(status)
        if not rows:
            st.caption(f"No {status} reviews.")
        for rv in rows:
            with st.container(border=True):
                st.markdown(f"{_stars(rv['stars'])} **{_plain(rv['title'])}**")
                if rv["body"]:
                    st.markdown(_plain(rv["body"]))
                st.caption(f"{_plain(rv['display_name'])} · {rv['role']} · {_plain(rv['email'])} · "
                           f"updated {rv['updated_at']:%b %d, %Y}"
                           + (" · ran a read" if rv["verified"] else " · no reads yet")
                           + (f" · reported {rv['reports']}×" if rv["reports"] else ""))
                if rv["auto_flags"]:
                    st.warning(f"Check before posting: contains {rv['auto_flags']}.")
                c1, c2, c3 = st.columns([1, 2, 1])
                if rv["status"] != "published" and c1.button("Publish", key=f"pub{rv['id']}",
                                                             type="primary"):
                    accounts.moderate_review(rv["id"], "published")
                    st.rerun()
                reason = c2.selectbox("Remove because", list(accounts.REMOVAL_REASONS),
                                      index=None, key=f"why{rv['id']}",
                                      format_func=accounts.REMOVAL_REASONS.get,
                                      label_visibility="collapsed", placeholder="Remove because...")
                if rv["status"] != "removed" and c3.button("Remove", key=f"rm{rv['id']}",
                                                           disabled=reason is None):
                    accounts.moderate_review(rv["id"], "removed", reason)
                    st.rerun()
                reply = st.text_area("Public reply", value=rv["owner_reply"] or "",
                                     key=f"reply{rv['id']}", max_chars=1000,
                                     help="Shown under the review. Reply to critical reviews too.")
                if reply != (rv["owner_reply"] or "") and st.button("Save reply", key=f"sr{rv['id']}"):
                    accounts.reply_to_review(rv["id"], reply.strip())
                    st.rerun()
    with t_players:
        players = accounts.admin_players()
        if not players:
            st.caption("No players yet.")
        else:
            st.dataframe(pd.DataFrame([{
                "Player": p["display_name"], "Account": p["email"], "Account type": p["role"],
                "Born": f"{p['birth_month']}/{p['birth_year']}", "Position": p["position"],
                "Seasons": p["seasons"], "Reads": p["reads"], "Joined": f"{p['created_at']:%Y-%m-%d}",
            } for p in players]), hide_index=True, use_container_width=True)
            names = {p["id"]: f"{p['display_name']} ({p['email']})" for p in players}
            pid = st.selectbox("Look at a player", list(names), index=None, format_func=names.get)
            if pid:
                seasons, reads = accounts.admin_player_detail(pid)
                st.markdown("**Seasons**")
                st.dataframe(pd.DataFrame(seasons).drop(columns=["player_id"], errors="ignore"),
                             hide_index=True, use_container_width=True)
                st.markdown("**Pathway reads**")
                st.dataframe(pd.DataFrame([{
                    "Date": f"{r['created_at']:%Y-%m-%d}", "Pathway": PATHWAY.get(r["t1"], r["t1"]),
                    "Second": PATHWAY.get(r["t2"], r["t2"]), "Tier": r["tier"],
                    "Model": r["model_version"], "Write-up": r["report_source"]} for r in reads]),
                    hide_index=True, use_container_width=True)


# =============================================================================
# Router
# =============================================================================
if SUB and ME is None:
    st.session_state.page = "onboarding"
elif ME and not accounts.players(ME["id"]) and not (
        st.session_state.page == "admin" and is_owner()):
    st.session_state.page = "new_player"
elif ME and st.session_state.page in ("landing", "input", "onboarding", "new_player"):
    st.session_state.page = "home"
elif not ME and st.session_state.page not in ("landing", "input", "results", "reviews"):
    st.session_state.page = "landing"  # account pages need a signed-in account
if st.session_state.page == "reviews" and not ACCOUNTS:
    st.session_state.page = "landing"
if st.session_state.page == "admin" and not is_owner():
    st.session_state.page = "home"
{"landing": landing_page, "input": input_page, "results": results_page,
 "onboarding": onboarding_page, "new_player": new_player_page, "home": home_page,
 "seasons": seasons_page, "post_game": post_game_page, "profile": profile_page,
 "reviews": reviews_page, "admin": admin_page,
 }[st.session_state.page]()
_scroll_to_top()
