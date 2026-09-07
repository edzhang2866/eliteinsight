"""
EliteInSight — Streamlit chatbot prototype (v5).

v5 changes:
  - Title/branding standardized to "EliteInSight".
  - Team selectbox accepts free-typed teams (accept_new_options). Unrecognized
    teams leave League/Level/Team Score blank for the user to fill; the model
    still maps unseen teams to OTHER in build_feature_row.
  - Season stats entered as totals (goals, assists, PIM) and converted to
    per-game behind the scenes using games played.
  - Height accepts cm or feet/inches (converted to cm for the model).
  - L-SCORE derivation caption removed (still computed and used).
  - Team Score help text rewritten (MyHockeyRankings guidance).
  - LLM toggle label no longer names a model.
  - Developer detail expander gated behind DEV_MODE / DEV_EMAIL secrets.

v4 changes:
  - LLM-written explanations via the Hugging Face Inference API
    (llm_explain.py). Rule-based templates remain as the always-on fallback
    (LLM error, timeout, bad output, guard tier).
  - Artifacts path made absolute (relative to app.py) so the app can't load a
    stale deploy_artifacts from a different working directory.

v3 changes:
  - L-SCORE now comes from the Level_and_Competitive_Score.xlsx chart, keyed on
    the selected Level (normalized matching, so "US Jr1" == "US JR1"). Dataset
    league/level lookups remain only as fallbacks. myhockeyrankings-average
    column in the sheet is deliberately ignored.
  - Excel chart levels are merged into the Level dropdown so all 16 are
    selectable even if a label is absent from the training data.

v2 changes:
  - Team dropdown lists EVERY team from the raw dataset (pre-collapse), not
    just the post-collapse model vocab. Unseen teams still map to OTHER for
    inference (handled in build_feature_row).
  - Selecting a known team auto-narrows League and Level to what that team
    actually played in the data, and auto-fills Team Score.
  - st.form removed: forms don't rerun on widget change, which would break
    the cascading Team -> League -> Level behavior.

Run:  streamlit run app.py
"""

import time
from pathlib import Path

import streamlit as st

from explain import (build_feature_row, generate_player_report, load_artifacts,
                     predict_with_shap, PATHWAY)
from llm_explain import generate_llm_explanation, get_llm_client, MODEL_ID

st.set_page_config(page_title="EliteInSight", page_icon="🏒", layout="centered")


@st.cache_resource(show_spinner="Loading model...")
def get_artifacts():
    return load_artifacts(Path(__file__).parent / "deploy_artifacts")


@st.cache_resource
def get_client():
    return get_llm_client()


def _is_dev():
    """Developer view: DEV_MODE secret (local PC), a matching DEV_EMAIL for a
    logged-in viewer, or a DEV_KEY passed in the URL (?dev=...)."""
    if st.secrets.get("DEV_MODE", False):
        return True
    dev_key = st.secrets.get("DEV_KEY", "")
    if dev_key and st.query_params.get("dev") == dev_key:
        return True
    dev_email = st.secrets.get("DEV_EMAIL", "")
    try:
        return bool(dev_email) and getattr(st.user, "email", None) == dev_email
    except Exception:
        return False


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


def _norm(s):
    """Normalize level labels so 'US Jr1' matches 'US JR1' / 'us jr 1' etc."""
    return "".join(ch for ch in str(s).upper() if ch.isalnum())


LEVEL_SCORE_NORM = {_norm(k): v for k, v in LEVEL_SCORE.items()}

st.title("EliteInSight")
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
# ensure every Excel-chart level is selectable even if absent from the dataset
covered = {_norm(l) for l in level_opts}
level_opts += [l for l in LEVEL_SCORE if _norm(l) not in covered]
level_opts += [OTHER]
level = st.selectbox("Level", level_opts, index=0 if known_levels else None,
                     placeholder="Select your level...",
                     help="Your league tier score (L-SCORE) is set automatically from this.")

# ---------------- Derived / entered scores ----------------
_ts_known = ti.get("team_score")
team_score = st.number_input(
    "Team Score (from MyHockeyRankings)", min_value=0.0,
    value=float(_ts_known) if _ts_known else None,
    step=1.0, placeholder="e.g. 85",
    help="Your team's rating on MyHockeyRankings for the team you played for "
         "during your age-17 season. Most ratings fall between 60 and 100. "
         "Look up your team on MyHockeyRankings.com.")

# L-SCORE: Excel level chart first, then dataset fallbacks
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

# per-game values for the model, derived from totals
g_pg = g_tot / gp
a_pg = a_tot / gp
pim_pg = pim_tot / gp

# ---------------- About you ----------------
st.subheader("About you")


def cat_options(col):
    opts = [o for o in art["categorical_options"][col] if o not in ("MISSING", "OTHER")]
    return opts + [OTHER]


c4, c5, c6 = st.columns(3)
with c4:
    pos = st.selectbox("Position", cat_options("ForwardPos"))
    shoots = st.selectbox("Shoots", cat_options("Shoots"))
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
        height = int(round((feet * 12 + inches) * 2.54))
        height = min(max(height, 150), 210)
        st.caption(f"= {height} cm")
    birth_month = st.selectbox("Birth month", list(range(1, 13)),
                               index=int(art["numeric_medians"]["Birth_Month"]) - 1)
with c6:
    nation = st.selectbox("Nation", cat_options("Nation"))
    birth_country = st.selectbox("Birth country", cat_options("Birth_Country"))

ready = (team is not None and league is not None and level is not None
         and team_score is not None)
if not ready:
    st.info("Select your team, league, level, and Team Score to get a read.")
use_llm = st.toggle("AI-written explanation", value=True,
                    help="Off = rule-based template. The template is also the automatic "
                         "fallback if the LLM is slow, unavailable, or misbehaves.")
submitted = st.button("Get my read", type="primary", use_container_width=True, disabled=not ready)


def _clean(v):
    return "MISSING" if (v is None or v == OTHER) else v


if submitted:
    t0 = time.perf_counter()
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
    row_df = build_feature_row(inputs, art)
    proba, shap_row = predict_with_shap(row_df, art)
    fv = {f: row_df.iloc[0][f] for f in art["feature_cols"]}
    template_report, tier, t1, t2, gap = generate_player_report(shap_row, fv, proba, art)

    # LLM attempt (never for guard tier; template on any failure)
    report, source, llm_err, llm_ms = template_report, "template", None, None
    if use_llm and tier != "guard":
        t_llm = time.perf_counter()
        with st.spinner("Writing your explanation..."):
            llm_text, llm_src, llm_err = generate_llm_explanation(
                get_client(), shap_row, proba, art, player=inputs)
        llm_ms = (time.perf_counter() - t_llm) * 1000
        if llm_src == "llm":
            report, source = llm_text, "llm"
    elapsed = time.perf_counter() - t0

    st.divider()
    if tier == "guard":
        st.subheader("Our read: no confident call on this one")
    else:
        st.subheader(f"Closest pathway pattern: {PATHWAY[t1]}")
    st.write(report)
    st.caption("Estimates reflect historical patterns among ~3,800 forwards and are not a scouting "
               "evaluation. Coaches who see you play are the best guide.")

    if _is_dev():
        with st.expander("Developer detail (not player-facing)"):
            st.write({c: f"{p:.1%}" for c, p in zip(art["classes"], proba)})
            st.write(f"Tier: {tier} | top-1: {t1} | top-2: {t2} | gap: {gap:.3f}")
            st.write(f"Derived L-SCORE: {l_score} (source: {src}) | Team Score: {team_score}")
            st.write(f"Model-side team value: {row_df.iloc[0]['Team (17, per-game)']} | "
                     f"league value: {row_df.iloc[0]['League (17, per-game)']}")
            st.write(f"Explanation source: {source} ({MODEL_ID if source == 'llm' else 'rule-based'})"
                     + (f" | LLM call: {llm_ms:.0f} ms" if llm_ms is not None else ""))
            if llm_err:
                st.write(f"LLM fallback reason: {llm_err}")
            if source == "llm":
                st.write(f"Template (for comparison): {template_report}")
            st.write(f"End-to-end latency: {elapsed*1000:.0f} ms")
            top = sorted(
                ((art["feature_cols"][k], float(shap_row[art["class_index"][t1]][k]))
                 for k in range(len(art["feature_cols"]))),
                key=lambda x: -abs(x[1]))[:8]
            st.write({f: round(s, 3) for f, s in top})
