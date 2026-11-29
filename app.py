"""
EliteInSight — Streamlit prototype (v6).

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
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

import streamlit as st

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


def _is_local():
    """True only when the app is opened on this computer (localhost)."""
    try:
        from urllib.parse import urlparse
        return urlparse(st.context.url or "").hostname in ("localhost", "127.0.0.1", "::1")
    except Exception:
        return False


def _is_dev():
    """Developer view: DEV_MODE secret (honored only on localhost, so copying
    it into the cloud secrets can never show it to the public), a DEV_KEY
    passed in the URL (?dev=...), or a logged-in viewer whose email matches
    DEV_EMAIL."""
    try:  # st.secrets raises when no secrets file exists at all (e.g. a fresh laptop)
        if st.secrets.get("DEV_MODE", False) and _is_local():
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
# Follow-ups offered after an answer, keyed by the question just asked.
# Typed questions (not in this map) get the GENERAL ones.
FOLLOW_UPS = {
    "What does this pathway mean?": ["What do players on this pathway usually do next?",
                                     "How is ACHA different from NCAA hockey?"],
    "How can I improve my chances?": ["What should I work on first?",
                                      "What should I talk to my coach about?"],
    "What leagues should I target next?": ["How do I know if I'm ready for a higher league?",
                                           "Should I stay with my current team?"],
    "What should I focus on over the next year?": ["How can I track my progress this season?",
                                                   "What is the biggest thing holding my profile back?"],
}
GENERAL_FOLLOW_UPS = ["What are my biggest strengths?",
                      "What is the biggest thing holding my profile back?"]
N_FOLLOW_UPS = 2


def follow_up_suggestions(chat):
    """Two questions to offer after an answer: one that follows on from the
    last question, and one new topic from the starter list. Never repeats a
    question already asked."""
    asked = {m["content"] for m in chat if m["role"] == "user"}
    last = next((m["content"] for m in reversed(chat) if m["role"] == "user"), None)
    follow = [q for q in FOLLOW_UPS.get(last, GENERAL_FOLLOW_UPS) if q not in asked]
    new = [q for q in SUGGESTED_QUESTIONS if q not in asked]
    spare = [q for qs in [*FOLLOW_UPS.values(), GENERAL_FOLLOW_UPS] for q in qs if q not in asked]
    picks = []
    for q in follow[:1] + new[:1] + follow[1:] + new[1:] + spare:
        if q not in picks:
            picks.append(q)
    return picks[:N_FOLLOW_UPS]
# Each chat question is a call to the AI service and uses your Hugging Face credit.
MAX_QUESTIONS = 20
MAX_QUESTION_CHARS = 500


def _norm(s):
    """Normalize level labels so 'US Jr1' matches 'US JR1' / 'us jr 1' etc."""
    return "".join(ch for ch in str(s).upper() if ch.isalnum())


LEVEL_SCORE_NORM = {_norm(k): v for k, v in LEVEL_SCORE.items()}


def _clean(v):
    return "MISSING" if (v is None or v == OTHER) else v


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
    team = st.selectbox("Team", list(art["team_info"].keys()) + [OTHER],
                        index=None, placeholder="Start typing your team name...",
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
    league = st.selectbox("League", league_opts, index=0 if known_leagues else None,
                          placeholder="Select your league...",
                          help="Auto-narrowed to your team's league(s) when the team is recognized.")

    if known_levels:
        level_opts = known_levels + [l for l in art["all_levels"] if l not in known_levels]
    else:
        level_opts = list(art["all_levels"])
    covered = {_norm(l) for l in level_opts}
    level_opts += [l for l in LEVEL_SCORE if _norm(l) not in covered]
    level_opts += [OTHER]
    level = st.selectbox("Level", level_opts, index=0 if known_levels else None,
                         placeholder="Select your level...",
                         help="Your league tier score (L-SCORE) is set automatically from this.")

    _ts_known = ti.get("team_score")
    team_score = st.number_input(
        "Team Score (from MyHockeyRankings)", min_value=0.0, max_value=100.0,
        value=float(_ts_known) if _ts_known else None,
        step=1.0, placeholder="e.g. 85",
        help="Your team's rating on MyHockeyRankings for the team you played for "
             "during your age-17 season. Most ratings fall between 60 and 100. "
             "Look up your team on [MyHockeyRankings.com](https://myhockeyrankings.com).")

    if level is not None and _norm(level) in LEVEL_SCORE_NORM:
        l_score, src = LEVEL_SCORE_NORM[_norm(level)], "level chart"
    elif league in art["league_lscore"]:
        l_score, src = art["league_lscore"][league], "league (dataset)"
    elif level in art["level_lscore"]:
        l_score, src = art["level_lscore"][level], "level (dataset)"
    else:
        l_score, src = art["numeric_medians"]["L-SCORE"], "dataset average"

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
    g_pg, a_pg, pim_pg = g_tot / gp, a_tot / gp, pim_tot / gp

    # ---------------- About you ----------------
    st.subheader("About you")

    def cat_options(col):
        opts = [o for o in art["categorical_options"][col] if o not in ("MISSING", "OTHER", "NAN")]
        return opts + [OTHER]

    def label(v):
        return VALUE_LABEL.get(v, v)

    c4, c5, c6 = st.columns(3)
    with c4:
        pos = st.selectbox("Position", cat_options("ForwardPos"), format_func=label)
        shoots = st.selectbox("Shoots", cat_options("Shoots"), format_func=label)
    with c5:
        unit = st.radio("Height units", ["cm", "ft / in"], horizontal=True)
        if unit == "cm":
            height = st.number_input("Height (cm)", min_value=150, max_value=210,
                                     value=int(art["numeric_medians"]["Height_cm"]))
        else:
            _med_in = round(art["numeric_medians"]["Height_cm"] / 2.54)
            hc1, hc2 = st.columns(2)
            feet = hc1.number_input("Feet", min_value=4, max_value=7, value=_med_in // 12)
            inches = hc2.number_input("Inches", min_value=0, max_value=11, value=_med_in % 12)
            height = min(max(int(round((feet * 12 + inches) * 2.54)), 150), 210)
            st.caption(f"= {height} cm")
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
        inputs = {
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
            "G/GP (17)": g_pg,
            "A/GP (17)": a_pg,
            "PIM/GP (17)": pim_pg,
            "Height_cm": height,
            "Birth_Month": birth_month,
        }
        with st.spinner("Analyzing your season..."):
            r = st.session_state.result = run_analysis(inputs, use_llm, src)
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


def results_page():
    r = st.session_state.get("result")
    if not r:
        go("input")
        st.rerun()
    inp, f = r["inputs"], r["facts"]
    guard = r["tier"] == "guard"
    clear_lean = r["gap"] >= CLEAR_LEAN

    st.button("← Back to input", on_click=go, args=("input",))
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
        st.markdown("**Season used**  \nAge-17 season")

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
            bench = f["bench"] or {}
            if "tppg" in bench:
                mark, div = bench["tppg"], PATHWAY[f["target"]]
                if tp > mark + 0.05:
                    verdict, tag = "above", "Above typical"
                elif tp < mark - 0.05:
                    verdict, tag = "below", "Room to grow"
                else:
                    verdict, tag = "right at", "On pace"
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
    if st.session_state.chat and not out_of_questions:
        turn = len(st.session_state.chat)  # new keys each turn, so old clicks don't repeat
        fc = st.columns(N_FOLLOW_UPS)
        for i, q in enumerate(follow_up_suggestions(st.session_state.chat)):
            if fc[i].button(q, key=f"fq{turn}_{i}", use_container_width=True):
                st.session_state.pending_q = q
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
    n1, n2 = st.columns(2)
    n1.button("🔄 New Analysis", type="primary", use_container_width=True,
              on_click=lambda: (st.session_state.pop("result", None), go("input")))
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
# Router
# =============================================================================
{"landing": landing_page, "input": input_page, "results": results_page}[st.session_state.page]()
_scroll_to_top()
