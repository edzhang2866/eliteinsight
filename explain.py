"""
EliteinSight — inference + plain-language explanation layer.

Ported from the research notebook (flat 3-class CatBoost + six-tier band
system). Two deliberate changes vs. the notebook:
  1. `_shap_row` module-global replaced by an explicit argument (thread-safety
     under Streamlit).
  2. Advice lever restricted to an explicit ADVISABLE set — fixes the notebook
     bug where barrier_toward could emit raw column names like
     "building G_to_A_ratio" in player-facing text.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool

# ---------------------------------------------------------------------------
# Artifact loading
# ---------------------------------------------------------------------------

def load_artifacts(deploy_dir="deploy_artifacts"):
    deploy_dir = Path(deploy_dir)
    model = CatBoostClassifier()
    model.load_model(str(deploy_dir / "model.cbm"))
    with open(deploy_dir / "artifacts.json") as f:
        art = json.load(f)
    art["model"] = model
    art["class_index"] = {c: i for i, c in enumerate(art["classes"])}
    return art


# ---------------------------------------------------------------------------
# Feature-row construction (mirrors notebook preprocessing for a single player)
# ---------------------------------------------------------------------------

def build_feature_row(inputs: dict, art: dict) -> pd.DataFrame:
    """inputs: raw form values. Returns a 1-row DataFrame in feature_cols order.

    Derived features are computed here so they can never be inconsistent with
    the base inputs (TP/GP = G/GP + A/GP; Competition Score = Team Score x
    L-SCORE; Prod_x_Comp and G_to_A_ratio from those).
    """
    row = {}

    # --- numerics -----------------------------------------------------------
    g = float(inputs["G/GP (17)"])
    a = float(inputs["A/GP (17)"])
    tp = g + a
    team_score = float(inputs["Team Score"])
    l_score = float(inputs["L-SCORE"])
    comp = inputs.get("Competition Score")
    comp = float(comp) if comp is not None else team_score * l_score

    row["G/GP (17)"] = g
    row["A/GP (17)"] = a
    row["TP/GP (17)"] = tp
    row["PIM/GP (17)"] = float(inputs["PIM/GP (17)"])
    row["GP (17)"] = float(inputs["GP (17)"])
    row["Team Score"] = team_score
    row["L-SCORE"] = l_score
    row["Competition Score"] = comp
    row["Height_cm"] = float(inputs["Height_cm"])
    row["Birth_Month"] = float(inputs["Birth_Month"])
    row["Prod_x_Comp"] = tp * comp / 1000.0
    row["G_to_A_ratio"] = g / (tp + 1e-6)

    # median-impute anything missing/NaN, exactly as in training
    for c in art["numeric_cols"]:
        v = row.get(c)
        if v is None or (isinstance(v, float) and np.isnan(v)):
            row[c] = art["numeric_medians"][c]

    # --- categoricals: map unseen values to OTHER (training used the same
    # collapse), keep MISSING as-is ------------------------------------------
    for c in art["categorical_cols"]:
        v = str(inputs.get(c, "MISSING")).strip()
        opts = set(art["categorical_options"][c])
        if v not in opts:
            v = "OTHER" if "OTHER" in opts else "MISSING"
        row[c] = v

    return pd.DataFrame([row])[art["feature_cols"]]


# ---------------------------------------------------------------------------
# Prediction + SHAP for one player
# ---------------------------------------------------------------------------

def predict_with_shap(row_df: pd.DataFrame, art: dict):
    model = art["model"]
    pool = Pool(row_df, cat_features=art["categorical_cols"])
    proba = model.predict_proba(row_df)[0]                       # (n_class,)
    sv = model.get_feature_importance(pool, type="ShapValues")   # (1, n_class, n_feat+1)
    shap_row = sv[0, :, :-1]                                     # (n_class, n_feat)
    return proba, shap_row


# ---------------------------------------------------------------------------
# Explanation layer (thresholds provisional, pending reliability calibration)
# ---------------------------------------------------------------------------

TOSS_UP = 0.10
CLEAR_LEAN = 0.30
OFFBAND_MAX = 0.25

RANK = {"ACHA": 0, "D3": 1, "D1": 2}
PATHWAY = {"D1": "NCAA Division I", "D3": "NCAA Division III", "ACHA": "ACHA"}

DISPLAY = {
    "League (17, per-game)": "the league you play in", "L-SCORE": "your league's tier",
    "Competition Score": "the strength of your competition", "Team Score": "your team's strength",
    "Prod_x_Comp": "your scoring against strong competition", "TP/GP (17)": "your points per game",
    "G/GP (17)": "your goal-scoring rate", "A/GP (17)": "your assist rate", "GP (17)": "your games played",
    "PIM/GP (17)": "your discipline (penalty minutes)",
    "Level": "your level of play", "Team (17, per-game)": "your team",
    "Height_cm": "your height", "ForwardPos": "your position", "Birth_Month": "your birth month",
    "Nation": "your nationality", "Birth_Country": "your birth country", "Shoots": "your handedness",
}
IMMUTABLE = {"Height_cm", "ForwardPos", "Birth_Month", "Nation", "Birth_Country", "Shoots"}
EFFORT = {"G/GP (17)", "A/GP (17)", "TP/GP (17)", "GP (17)", "Prod_x_Comp", "PIM/GP (17)"}
PLACEMENT = {"League (17, per-game)", "L-SCORE", "Competition Score", "Team Score", "Level"}
# Features allowed in the advice slot. Fixes a notebook bug where barrier_toward
# could surface G_to_A_ratio or the raw team name ("building G_to_A_ratio").
ADVISABLE = EFFORT | PLACEMENT

LEVER_EFFORT = {
    "G/GP (17)": "continuing to build your goal-scoring rate",
    "A/GP (17)": "continuing to build your assist rate",
    "TP/GP (17)": "continuing to build your overall production",
    "GP (17)": "getting a full season of games under your belt",
    "Prod_x_Comp": "keeping your production up against strong competition",
    "PIM/GP (17)": "keeping your penalty minutes in check",
}
LEVER_PLACEMENT = {
    "League (17, per-game)": "the league you choose to play in next season",
    "L-SCORE": "stepping up to a higher-tier league next season",
    "Competition Score": "playing against tougher competition next season",
    "Team Score": "the strength of the program you join next season",
    "Level": "moving to a higher level of play next season",
}


def nm(f):
    return DISPLAY.get(f, f)


def sentence_case(s):
    return s[0].upper() + s[1:] if s else s


def lever_phrase(f):
    if f in EFFORT:
        return LEVER_EFFORT.get(f, "continuing to build " + nm(f))
    if f in PLACEMENT:
        return LEVER_PLACEMENT.get(f, nm(f))
    return "building " + nm(f)


def genuine_strength(shap_row, art, t1, exclude=None):
    ci, fc = art["class_index"], art["feature_cols"]
    GOOD = EFFORT | PLACEMENT
    if t1 == "ACHA":
        sv = shap_row[ci["ACHA"]]
        for f, s in sorted(((fc[k], float(sv[k])) for k in range(len(fc))), key=lambda x: x[1]):
            if s < -0.01 and f in GOOD and f != exclude:
                return f
    else:
        sv = shap_row[ci[t1]]
        for f, s in sorted(((fc[k], float(sv[k])) for k in range(len(fc))), key=lambda x: -x[1]):
            if s > 0.02 and f in GOOD and f != exclude:
                return f
    return None


def barrier_toward(shap_row, art, cls, exclude=None, effort_only=False):
    ci, fc = art["class_index"], art["feature_cols"]
    sv = shap_row[ci[cls]]
    for f, s in sorted(((fc[k], float(sv[k])) for k in range(len(fc))), key=lambda x: x[1]):
        if s < -0.02 and f in ADVISABLE and f != exclude:
            if effort_only and f not in EFFORT:
                continue
            return f
    return None


def classify(proba_row, classes):
    order = np.argsort(proba_row)[::-1]
    t1, t2 = classes[order[0]], classes[order[1]]
    p1, p2 = proba_row[order[0]], proba_row[order[1]]
    gap = p1 - p2
    pair = {t1, t2}
    # With three classes the top two always hold at least 2/3, so the only
    # off-band check needed is the third class's share.
    if pair == {"D1", "ACHA"} or (1 - p1 - p2) > OFFBAND_MAX:
        return "guard", t1, t2, gap
    band = "1" if pair == {"D1", "D3"} else "2"
    if gap < TOSS_UP:
        sub = "a"
    elif t1 == ("D1" if band == "1" else "D3"):
        sub = "b"
    else:
        sub = "c"
    return band + sub, t1, t2, gap


def target_division(tier):
    """The division a player's next step points toward."""
    return "D1" if tier in ("1a", "1b", "1c") else "D3"


def next_step_feature(shap_row, art, tier, t1, gap, strength):
    """The feature behind the player's next step. Shared by the written read
    and the results-page facts so the two can never give different advice."""
    if tier == "2c" and gap >= CLEAR_LEAN:   # clear ACHA lean: growth-only advice
        return (barrier_toward(shap_row, art, "D3", exclude=strength, effort_only=True)
                or genuine_strength(shap_row, art, t1, exclude=strength))
    return (barrier_toward(shap_row, art, target_division(tier), exclude=strength)
            or barrier_toward(shap_row, art, t1, exclude=strength))


def tag(f, fv):
    v = fv.get(f)
    if f == "League (17, per-game)" and v not in (None, "MISSING", "-"):
        return f" ({str(v).upper()})"
    return ""


def generate_player_report(shap_row, fv, proba_row, art):
    classes = art["classes"]
    tier, t1, t2, gap = classify(proba_row, classes)
    clear = gap >= CLEAR_LEAN
    strength = genuine_strength(shap_row, art, t1)
    sp = (nm(strength) + tag(strength, fv)) if strength else None
    S = []

    if tier == "guard":
        if sp:
            S.append(f"Your profile has real strengths \u2014 {sp} in particular stands out.")
        S.append("Looking at the overall picture, though, your profile doesn't line up cleanly with the "
                 "usual patterns in our data, so the most honest thing we can do is not force a confident "
                 "read \u2014 that's a limit of the tool, not a reflection of you.")
        if sp:
            S.append(f"What we can say is that {sp} is a clear asset worth building on; a fuller season "
                     "often sharpens a read like this, and coaches who see you play directly are the best "
                     "guide for now.")
        return " ".join(S), tier, t1, t2, gap

    if tier == "2c":
        if sp:
            S.append(f"Your profile shows genuine strengths \u2014 {sp} in particular stands out, and it's a real thing to build on.")
        else:
            S.append("Your profile reflects a real commitment to the game, and there's a clear path to keep developing.")
    else:
        if sp:
            S.append(f"Your profile is a strong one \u2014 the kind that shows up among players who went on to play NCAA hockey. {sentence_case(sp)} in particular stands out.")
        else:
            S.append("Your profile is a solid one \u2014 the kind that shows up among players who went on to play NCAA hockey.")

    if tier in ("1a", "2a"):
        hi, lo = (("Division I", "Division III") if tier == "1a" else ("Division III", "ACHA"))
        S.append(f"Where your profile fits, it sits right in the conversation between {hi} and {lo} \u2014 "
                 "close enough that the data doesn't lean one way. Both are real college hockey, and which "
                 "fits often comes down to the school, the role, and the program as much as the level.")
    elif tier == "1b":
        S.append("Looking closer, it leans toward the group of players who went on to NCAA Division I \u2014 "
                 "an encouraging signal, though Division III stays well within reach, so read it as a "
                 "direction your profile points, not a guarantee.")
    elif tier == "1c":
        S.append("Looking closer, it most closely resembles past players who went on to NCAA Division III "
                 "\u2014 a genuinely strong place to be: competitive varsity programs, real development, and "
                 "often a meaningful on-ice role sooner. It's a path to be excited about, not a fallback.")
    elif tier == "2b":
        S.append("Looking closer, it leans toward the group who went on to NCAA Division III \u2014 an "
                 "encouraging signal, though ACHA stays a real path too, so read it as a direction your "
                 "profile points, not a guarantee.")
    elif tier == "2c":
        S.append("Where your profile fits, it most closely resembles past players who went on to play ACHA "
                 "\u2014 competitive college hockey with real programs and a real community, the right fit for "
                 "many players who want to keep competing while they study. It's a path to be genuinely "
                 "excited about, not a fallback.")

    lf = next_step_feature(shap_row, art, tier, t1, gap, strength)
    if tier == "2c" and clear:
        if lf:
            S.append(f"Wherever you end up playing, one thing worth keeping front and center is "
                     f"{lever_phrase(lf)} \u2014 that's what keeps you developing and competing at your best, "
                     f"whichever program you land with.")
    else:
        target = target_division(tier)
        if lf:
            if tier in ("1a", "2a"):
                S.append(f"Rather than treating this as one-or-the-other, the more useful question is how to "
                         f"keep building \u2014 the factor the data points to most is {lever_phrase(lf)}, the "
                         f"clearest way to raise your ceiling whichever path you choose.")
            else:
                S.append(f"If you're chasing the {PATHWAY[target]} path, the data points to one clear next "
                         f"step: {lever_phrase(lf)} \u2014 what most separated past players who made that jump.")
        else:
            sustain = sp if sp else "your production"
            if tier in ("1a", "2a"):
                S.append(f"With no single gap standing out, the most useful focus is simply sustaining "
                         f"{sustain} against tougher competition \u2014 that's what keeps every door open.")
            else:
                S.append(f"There's no single gap holding you back; the priority is sustaining {sustain} as "
                         f"the competition rises, which is what keeps you tracking toward the top of your range.")

    return " ".join(S), tier, t1, t2, gap
