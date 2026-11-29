"""
EliteInSight — LLM explanation layer, v4 (few-shot + follow-up advisor).

v4 changes vs v3:
  - result_facts(): the rule-computed facts behind a read, shared with the
    visual results page (cards) and the follow-up advisor.
  - answer_followup(): multi-turn Q&A grounded in the same verified facts
    block, with the same banned-pattern validation (no %, no model talk) and
    the same numeric whitelist.

v3 changes vs v2:
  - FEW-SHOT PROMPT: three worked examples (input block -> ideal answer) teach
    the model the exact register, structure, and specificity we want.
  - RAW STATS IN, RAW STATS OUT: the prompt carries the player's actual
    G/GP, A/GP, TP/GP, GP, team, league, level — never engineered features
    (L-SCORE, Competition Score, Team Score, Prod_x_Comp stay internal).
  - GROUNDED LEVERS: the next step is computed rule-side from
    deploy_artifacts/benchmarks.json (same-league medians of future D1/D3
    forwards + feeder-league lists) and handed to the LLM to phrase, so the
    LLM never invents a target.
  - NUMERIC WHITELIST VALIDATOR: replaces the old blanket \\d{2,} ban. Any
    number in the output must literally appear in the final data block we
    supplied; a fabricated stat (or one parroted from a few-shot example)
    fails validation and falls back to the rule-based template.

Carried over (locked):
  - No probabilities/percentages/confidence ever reach the player.
  - Immutable traits never framed as improvement areas.
  - Clear ACHA leans (2c, gap >= CLEAR_LEAN) get growth-only framing: no
    upward-division benchmarks, no "move up" push.
  - "guard" tier never goes to the LLM.
  - Rule-based generator remains the always-on fallback.
"""

import json
import os
import re
from pathlib import Path

from explain import (CLEAR_LEAN, PATHWAY, PLACEMENT, classify, genuine_strength,
                     lever_phrase, next_step_feature, target_division)

# Qwen2.5-7B was dropped by every Hugging Face provider in Nov 2026. The 72B
# model (same family, so the prompts and checks still fit) passed 20/20 sample
# reads in a side-by-side test. provider="auto" lets Hugging Face route to any
# provider that serves it, so one provider dropping it no longer breaks the app.
MODEL_ID = "Qwen/Qwen2.5-72B-Instruct"
LLM_TIMEOUT_S = 10.0          # hard cap so a slow call falls back to the template
MAX_NEW_TOKENS = 230         # 3-5 sentences; keeps generation fast

TIER_FIT = {
    "1a": "a genuine toss-up between NCAA Division I and NCAA Division III — the data does not lean either way",
    "1b": "leaning toward NCAA Division I, with Division III still well within reach",
    "1c": "most closely resembling players who went on to NCAA Division III, with Division I the stretch goal",
    "2a": "a genuine toss-up between NCAA Division III and ACHA — the data does not lean either way",
    "2b": "leaning toward NCAA Division III, with ACHA also a real path",
    "2c": "most closely resembling players who went on to ACHA — competitive college hockey in its own right",
}

# ---------------------------------------------------------------------------
# Benchmarks (written by the notebook's benchmark-export cell)
# ---------------------------------------------------------------------------

_BM_CACHE = None


def _benchmarks():
    global _BM_CACHE
    if _BM_CACHE is None:
        try:
            path = Path(__file__).parent / "deploy_artifacts" / "benchmarks.json"
            with open(path) as f:
                _BM_CACHE = json.load(f)
        except Exception:
            _BM_CACHE = {}          # graceful: levers fall back to qualitative
    return _BM_CACHE


def get_llm_client():
    """Build the HF client. Token from Streamlit secrets or environment."""
    from huggingface_hub import InferenceClient
    token = os.environ.get("HF_TOKEN")
    try:
        import streamlit as st
        token = st.secrets.get("HF_TOKEN", token)
    except Exception:
        pass
    if not token:
        return None
    return InferenceClient(model=MODEL_ID, provider="auto",
                           token=token, timeout=LLM_TIMEOUT_S)


# ---------------------------------------------------------------------------
# Player-fact helpers (raw stats only — engineered features never surface)
# ---------------------------------------------------------------------------

def _r2(x):
    return f"{float(x):.2f}"


def _pf(player):
    """Normalize the raw app `inputs` dict into what the prompt needs."""
    g = float(player["G/GP (17)"])
    a = float(player["A/GP (17)"])
    team = str(player.get("Team (17, per-game)", "MISSING"))
    league = str(player.get("League (17, per-game)", "MISSING"))
    level = str(player.get("Level", "MISSING"))
    return {
        "g": g, "a": a, "tp": g + a,
        "gp": int(float(player["GP (17)"])),
        "pim": float(player.get("PIM/GP (17)", 0.0)),
        "team": None if team in ("MISSING", "OTHER") else team,
        "league": None if league in ("MISSING", "OTHER") else league,
        "level": None if level in ("MISSING", "OTHER") else level,
    }


def _league_bench(league, division):
    if not league:
        return None
    return _benchmarks().get("league_division", {}).get(league, {}).get(division)


def _division_bench(division):
    return _benchmarks().get("division_medians", {}).get(division)


def _bench_scope(league, division):
    """(bench dict, human scope phrase) — same-league if published, else overall."""
    b = _league_bench(league, division)
    if b:
        return b, f"in the {league}"
    b = _division_bench(division)
    if b:
        return b, "across all leagues"
    return None, None


def _strength_fact(feat, p):
    """Map a SHAP-selected strength feature to a verifiable raw-stat sentence."""
    if feat is None:
        return None
    if feat in ("TP/GP (17)", "Prod_x_Comp"):
        where = f" against {p['league']} competition" if (feat == "Prod_x_Comp" and p["league"]) else ""
        return f"production: {_r2(p['tp'])} points per game ({_r2(p['g'])} goals, {_r2(p['a'])} assists){where}"
    if feat == "G/GP (17)":
        return f"goal scoring: {_r2(p['g'])} goals per game"
    if feat == "A/GP (17)":
        return f"playmaking: {_r2(p['a'])} assists per game"
    if feat == "GP (17)":
        return f"durability: a {p['gp']}-game season"
    if feat == "PIM/GP (17)":
        return f"discipline: only {_r2(p['pim'])} penalty minutes per game"
    if feat in ("League (17, per-game)", "L-SCORE", "Competition Score", "Level"):
        if p["league"]:
            lvl = f" at the {p['level']} level" if p["level"] else ""
            return f"environment: playing in the {p['league']}{lvl}, a strong circuit for this age"
        return None
    if feat in ("Team Score", "Team (17, per-game)"):
        if p["team"]:
            return f"program: playing for {p['team']}, a strong program"
        return None
    return None


_FACT_CATEGORY = {
    "TP/GP (17)": "production", "Prod_x_Comp": "production",
    "G/GP (17)": "production", "A/GP (17)": "production",
    "GP (17)": "durability", "PIM/GP (17)": "discipline",
    "League (17, per-game)": "environment", "L-SCORE": "environment",
    "Competition Score": "environment", "Level": "environment",
    "Team Score": "program", "Team (17, per-game)": "program",
}


def _strength_facts(shap_row, art, t1, p):
    """Up to two verified strength lines, SHAP-ranked, one per category."""
    facts, seen = [], set()
    s1 = genuine_strength(shap_row, art, t1)
    s2 = genuine_strength(shap_row, art, t1, exclude=s1) if s1 else None
    for f in (s1, s2):
        line = _strength_fact(f, p)
        cat = _FACT_CATEGORY.get(f)
        if line and cat not in seen:
            facts.append(line)
            seen.add(cat)
    if not facts:
        facts.append(f"production: {_r2(p['tp'])} points per game "
                     f"({_r2(p['g'])} goals, {_r2(p['a'])} assists) over {p['gp']} games")
    return facts, s1


_STAT_KEYS = {"G/GP (17)": ("g", "gpg", "goals per game"),
              "A/GP (17)": ("a", "apg", "assists per game"),
              "TP/GP (17)": ("tp", "tppg", "points per game"),
              "Prod_x_Comp": ("tp", "tppg", "points per game")}


def _lever_hint(lf, p, target, growth_only):
    """Turn the SHAP-selected lever feature into a concrete, quantified next
    step. Every number here is rule-computed; the LLM only rephrases it."""
    div = PATHWAY.get(target, target)

    if growth_only:
        # No division benchmarks, no upward framing — specifics come from the
        # player's own season only.
        if lf == "GP (17)" or (lf is None and p["gp"] < 20):
            return (f"getting a fuller season than {p['gp']} games under your belt — "
                    f"a bigger body of work is the clearest way to keep developing")
        if lf in _STAT_KEYS:
            pk, _, label = _STAT_KEYS[lf]
            return (f"building your {_r2(p[pk])} {label} season over season, "
                    f"wherever you play")
        if lf == "PIM/GP (17)":
            return f"bringing your {_r2(p['pim'])} penalty minutes per game down"
        return lever_phrase(lf) if lf else "building your all-around production season over season"

    if lf in _STAT_KEYS:
        pk, bk, label = _STAT_KEYS[lf]
        bench, scope = _bench_scope(p["league"], target)
        if bench and bk in bench:
            own, mark = p[pk], bench[bk]
            if own < mark - 0.005:
                return (f"raising your {label} from {_r2(own)} toward {_r2(mark)} — "
                        f"the typical mark for future {div} forwards {scope}")
            return (f"sustaining your {_r2(own)} {label} against tougher competition — "
                    f"you are already at the {_r2(mark)} mark typical of future {div} forwards {scope}")
        return f"continuing to build your {_r2(p[pk])} {label}"

    if lf == "GP (17)":
        bench, scope = _bench_scope(p["league"], target)
        if bench and "gp" in bench and p["gp"] < bench["gp"]:
            return (f"getting a fuller season — future {div} forwards {scope} "
                    f"typically played about {bench['gp']} games, versus your {p['gp']}")
        return f"getting a full season of games under your belt"

    if lf == "PIM/GP (17)":
        bench, _ = _bench_scope(p["league"], target)
        if bench and "pimpg" in bench and p["pim"] > bench["pimpg"] + 0.1:
            return (f"cutting your {_r2(p['pim'])} penalty minutes per game closer to the "
                    f"{_r2(bench['pimpg'])} typical of future {div} forwards")
        return "keeping your penalty minutes in check"

    if lf in PLACEMENT:
        feeders = [l for l in _benchmarks().get("feeder_leagues", {}).get(target, [])
                   if l != p["league"]][:3]
        if feeders:
            return (f"earning a spot in a league like the {', the '.join(feeders)} — "
                    f"where future {div} forwards most often played at this age")
        return f"stepping up to a stronger league next season"

    return lever_phrase(lf) if lf else "sustaining your production as the competition rises"


def _bench_line(p, target, growth_only):
    """One verified comparison line the LLM may cite. Omitted for growth-only
    profiles so no upward-division framing can leak in."""
    if growth_only:
        return None
    bench, scope = _bench_scope(p["league"], target)
    if not bench:
        return None
    bits = []
    if "tppg" in bench:
        bits.append(f"about {_r2(bench['tppg'])} points per game")
    if "gpg" in bench and "apg" in bench:
        bits.append(f"({_r2(bench['gpg'])} goals, {_r2(bench['apg'])} assists)")
    if "gp" in bench:
        bits.append(f"over roughly {bench['gp']} games")
    if not bits:
        return None
    return (f"Future {PATHWAY[target]} forwards {scope} at 17 typically posted "
            + " ".join(bits))


# ---------------------------------------------------------------------------
# Prompt assembly (few-shot)
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = """You are a friendly, honest hockey advisor writing a short read for a 17-year-old player and their family.

You will receive a data block with VERIFIED facts. Write 3-5 natural sentences that:
1. Open by highlighting the player's listed strengths, using their exact numbers, team, and league from the block.
2. State where the profile fits, rephrasing the FIT line in your own words.
3. Close with the NEXT STEP, keeping every specific number and league name it contains.

Hard rules:
- Use ONLY numbers that appear in the data block. Never invent, estimate, or round differently.
- Never mention percentages, probabilities, confidence, models, scores, ratings, or tiers.
- Never suggest changing physical traits (height, age, birth month).
- ACHA and Division III are real, respectable college hockey — never call them fallbacks or lesser.
- Warm and encouraging, but honest — no guarantees, no hype."""

# --- Few-shot example 1: band 1b (leans D1), production strength, placement lever
_SHOT1_USER = """PLAYER FACTS (verified — use only these numbers):
- Season: 0.70 goals + 0.95 assists per game (1.65 points per game) over 27 games
- Team: Northfield Raiders | League: USHS-MN | Level: USHS
STRENGTHS TO HIGHLIGHT (verified):
- production: 1.65 points per game (0.70 goals, 0.95 assists)
COMPARISON (verified — you may cite it):
- Future NCAA Division I forwards in the USHS-MN at 17 typically posted about 1.61 points per game (0.67 goals, 0.92 assists) over roughly 27 games
FIT: leaning toward NCAA Division I, with Division III still well within reach
NEXT STEP (keep the specifics, phrase naturally): earning a spot in a league like the USHL, the NAHL, or the BCHL — where future NCAA Division I forwards most often played at this age"""

_SHOT1_ASSISTANT = ("Your season with the Northfield Raiders is genuinely strong — 1.65 points per game, "
                    "built on 0.70 goals and 0.95 assists, over a 27-game schedule. That production actually "
                    "sits right at the level future Division I forwards typically posted in the USHS-MN, "
                    "which is why your profile leans toward NCAA Division I, with Division III still well "
                    "within reach. Read that as a direction, not a promise. The clearest next step is earning "
                    "a spot in a league like the USHL, the NAHL, or the BCHL — the circuits where future "
                    "Division I forwards most often played at this age — and showing you can keep producing "
                    "there.")

# --- Few-shot example 2: band 2b (leans D3), durability strength, production lever
_SHOT2_USER = """PLAYER FACTS (verified — use only these numbers):
- Season: 0.25 goals + 0.30 assists per game (0.55 points per game) over 44 games
- Team: Twin Cities Selects 18U | League: 18U AAA | Level: US AAA
STRENGTHS TO HIGHLIGHT (verified):
- durability: a 44-game season
- environment: playing in the 18U AAA at the US AAA level, a strong circuit for this age
COMPARISON (verified — you may cite it):
- Future NCAA Division III forwards in the 18U AAA at 17 typically posted about 0.65 points per game (0.29 goals, 0.34 assists) over roughly 47 games
FIT: leaning toward NCAA Division III, with ACHA also a real path
NEXT STEP (keep the specifics, phrase naturally): raising your points per game from 0.55 toward 0.65 — the typical mark for future NCAA Division III forwards in the 18U AAA"""

_SHOT2_ASSISTANT = ("Playing a full 44-game season in the 18U AAA is a real strength — that is a demanding "
                    "circuit, and a complete year against it says a lot about your game. With 0.25 goals and "
                    "0.30 assists per game, your profile leans toward NCAA Division III, with ACHA a genuine "
                    "path as well — both are competitive college hockey worth being excited about. The most "
                    "concrete next step is lifting your production from 0.55 toward the 0.65 points per game "
                    "that future Division III forwards typically posted in this league. Close that gap while "
                    "keeping your full-season habits, and you strengthen your case on every path in front of "
                    "you.")

# --- Few-shot example 3: band 2c clear (growth-only: no benchmarks, no upward push)
_SHOT3_USER = """PLAYER FACTS (verified — use only these numbers):
- Season: 0.20 goals + 0.25 assists per game (0.45 points per game) over 18 games
- Team: Ridgeline High | League: USHS-PA | Level: USHS
STRENGTHS TO HIGHLIGHT (verified):
- production: 0.45 points per game (0.20 goals, 0.25 assists)
FIT: most closely resembling players who went on to ACHA — competitive college hockey in its own right
NEXT STEP (keep the specifics, phrase naturally): getting a fuller season than 18 games under your belt — a bigger body of work is the clearest way to keep developing"""

_SHOT3_ASSISTANT = ("Your 0.45 points per game for Ridgeline High — 0.20 goals and 0.25 assists — shows "
                    "balanced, two-way scoring, and that is a real asset to build on. Your profile most "
                    "closely resembles players who went on to ACHA hockey: competitive college programs with "
                    "real seasons and a real community, a path worth being genuinely excited about. Wherever "
                    "you end up playing, the thing to keep front and center is getting a fuller season than "
                    "this year's 18 games — a bigger body of work is what drives development and lets your "
                    "game speak for itself.")

FEW_SHOTS = [(_SHOT1_USER, _SHOT1_ASSISTANT),
             (_SHOT2_USER, _SHOT2_ASSISTANT),
             (_SHOT3_USER, _SHOT3_ASSISTANT)]


def _player_block(p, facts, bench_line, fit_text, hint, tossup):
    where = " | ".join(x for x in
                       [f"Team: {p['team']}" if p['team'] else None,
                        f"League: {p['league']}" if p['league'] else None,
                        f"Level: {p['level']}" if p['level'] else None] if x)
    lines = ["PLAYER FACTS (verified — use only these numbers):",
             f"- Season: {_r2(p['g'])} goals + {_r2(p['a'])} assists per game "
             f"({_r2(p['tp'])} points per game) over {p['gp']} games"]
    if where:
        lines.append(f"- {where}")
    if p["pim"] >= 1.0:
        lines.append(f"- Penalties: {_r2(p['pim'])} penalty minutes per game")
    lines.append("STRENGTHS TO HIGHLIGHT (verified):")
    lines += [f"- {f}" for f in facts]
    if bench_line:
        lines += ["COMPARISON (verified — you may cite it):", f"- {bench_line}"]
    lines.append(f"FIT: {fit_text}")
    step = hint
    if tossup:
        step += " — frame this as raising your ceiling on both paths, not as picking one"
    lines.append(f"NEXT STEP (keep the specifics, phrase naturally): {step}")
    return "\n".join(lines)


def result_facts(shap_row, proba_row, art, player):
    """Rule-computed facts behind a read, shared by the LLM prompt, the visual
    results page, and the follow-up advisor. Every value here is verified
    rule-side; nothing is LLM-generated. `block` is None for the guard tier."""
    tier, t1, t2, gap = classify(proba_row, art["classes"])
    r = {"tier": tier, "t1": t1, "t2": t2, "gap": gap, "fit": TIER_FIT.get(tier),
         "block": None, "p": None, "facts": [], "strength": None, "hint": None,
         "bench": None, "scope": None, "target": None, "growth_only": False}
    if tier == "guard" or player is None:
        return r

    p = _pf(player)
    growth_only = (tier == "2c" and gap >= CLEAR_LEAN)
    target = target_division(tier)
    facts, strength = _strength_facts(shap_row, art, t1, p)
    lf = next_step_feature(shap_row, art, tier, t1, gap, strength)
    hint = _lever_hint(lf, p, target, growth_only)
    bench, scope = (None, None) if growth_only else _bench_scope(p["league"], target)
    block = _player_block(p, facts, _bench_line(p, target, growth_only),
                          TIER_FIT[tier], hint, tossup=tier in ("1a", "2a"))
    r.update(p=p, facts=facts, strength=strength, hint=hint, bench=bench,
             scope=scope, target=target, block=block, growth_only=growth_only)
    return r


def build_llm_messages(shap_row, proba_row, art, player):
    """Returns (messages, tier, t1, final_block). messages is None when the
    guardrail fires or player facts are missing — caller uses the template."""
    r = result_facts(shap_row, proba_row, art, player)
    tier, t1, block = r["tier"], r["t1"], r["block"]
    if block is None:
        return None, tier, t1, None

    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    for u, a in FEW_SHOTS:
        messages.append({"role": "user", "content": u})
        messages.append({"role": "assistant", "content": a})
    messages.append({"role": "user", "content": block})
    return messages, tier, t1, block


# ---------------------------------------------------------------------------
# Output validation: numeric whitelist + banned patterns
# ---------------------------------------------------------------------------

_NUM_RE = re.compile(r"\d+(?:\.\d+)?")
# %/probability/confidence/model talk, and any engineered-feature name. Kept
# narrow on purpose: "play with confidence" and "role model" are fine advice.
_BAD_PATTERNS = re.compile(
    r"%|\bpercent|probabilit|"
    r"confidence\s+(?:level|score|interval)|\b(?:how|very|fairly|not)\s+confident\b|"
    r"\b(?:the|our|this|statistical|machine[\s-]learning)\s+model\b|\bodds\b|"
    r"l[\s-]?score|competition\s+score|team\s+score|comp\s+score|"
    r"prod[\s_]*x[\s_]*comp|tier\s+score|\brating\b",
    re.IGNORECASE)


def _allowed_numbers(final_block):
    """Every number literally present in the final data block, plus trimmed
    decimal variants (0.70 -> 0.7) and a few safe constants."""
    allowed = set(_NUM_RE.findall(final_block))
    for n in list(allowed):
        if "." in n:
            allowed.add(n.rstrip("0").rstrip("."))
    allowed |= {str(i) for i in range(10)} | {"17"}
    return allowed


def _finished(text):
    """False if the AI ran out of tokens mid-sentence."""
    return text.rstrip(" \"')”’")[-1:] in (".", "!", "?")


def _numbers_ok(text, source):
    """True if every number in `text` literally appears in `source`."""
    allowed = _allowed_numbers(source)
    for num in _NUM_RE.findall(text):
        trimmed = num.rstrip("0").rstrip(".") if "." in num else num
        if num not in allowed and trimmed not in allowed:
            return False
    return True


def _acceptable(text, final_block):
    """Right length, no banned talk, and — critically — no number that was not
    in the data block (kills fabricated stats AND parroted few-shot numbers)."""
    if not text or not _finished(text):
        return False
    # Count sentence ends only: the dot in "0.66" must not count as a sentence.
    n_sentences = len(re.findall(r"[.!?](?:\s|$)", text))
    if not (2 <= n_sentences <= 8) or len(text) > 1400:
        return False
    if _BAD_PATTERNS.search(text):
        return False
    return _numbers_ok(text, final_block)


# ---------------------------------------------------------------------------
# Generation
# ---------------------------------------------------------------------------

def generate_llm_explanation(client, shap_row, proba_row, art, player=None):
    """Returns (text, source, error). source is 'llm' or None (caller should
    fall back to the rule-based template). Never raises.

    `player` is the raw app `inputs` dict (real team/league names + raw stats).
    Without it the LLM is skipped — raw stats are the point of this layer.
    """
    messages, tier, _, final_block = build_llm_messages(shap_row, proba_row, art, player)
    if messages is None:
        if tier == "guard":
            return None, None, None
        return None, None, ("no HF token configured" if client is None
                            else "player facts not provided")
    if client is None:
        return None, None, "no HF token configured"

    try:
        out = client.chat_completion(messages=messages,
                                     max_tokens=MAX_NEW_TOKENS, temperature=0.65)
        text = out.choices[0].message.content.strip()
    except Exception as e1:
        try:
            wrapped = "".join(
                f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in messages
            ) + "<|im_start|>assistant\n"
            text = client.text_generation(
                wrapped, max_new_tokens=MAX_NEW_TOKENS, temperature=0.65).strip()
        except Exception as e2:
            return None, None, f"chat: {e1} | text_gen: {e2}"

    if not _acceptable(text, final_block):
        return None, None, f"output failed validation: {text[:120]!r}"
    return text, "llm", None


# ---------------------------------------------------------------------------
# Follow-up advisor (multi-turn Q&A after the read)
# ---------------------------------------------------------------------------

CHAT_SYSTEM = """You are the EliteInSight advisor. A 17-year-old hockey forward (or their family) has just received the read below and is asking follow-up questions. Answer in 2-5 plain, friendly sentences.

Hard rules:
- Ground every answer in the PLAYER READ and the FACTS block. Use ONLY numbers that appear there; never invent, estimate, or round differently.
- Never mention percentages, probabilities, confidence, models, scores, ratings, or tiers. If asked how sure the read is, say it reflects patterns among past players, not a prediction about them.
- Never suggest changing physical traits (height, age, birth month) and never treat position, shooting side, or nationality as things to fix.
- ACHA and Division III are real, respectable college hockey — never call them fallbacks or lesser.
- For questions outside these facts (specific colleges, coaches, recruiting rules, academics), answer in general terms only and point them to their coaches, who see them play.
- Honest and encouraging, no guarantees, no hype."""

CHAT_MAX_TOKENS = 320
CHAT_HISTORY_TURNS = 8


def answer_followup(client, block, report, history, question):
    """Returns (answer, error). `history` is a list of {"role","content"} dicts
    from earlier turns (user/assistant only). Never raises."""
    if client is None:
        return None, "no HF token configured"
    if not question or not question.strip():
        return None, "empty question"
    context = (CHAT_SYSTEM + "\n\nPLAYER READ (already shown to the player):\n" + (report or "")
               + "\n\nFACTS:\n" + (block or "(no verified facts block for this profile)"))
    messages = ([{"role": "system", "content": context}]
                + [m for m in history if m.get("role") in ("user", "assistant")][-CHAT_HISTORY_TURNS:]
                + [{"role": "user", "content": question.strip()}])
    try:
        out = client.chat_completion(messages=messages, max_tokens=CHAT_MAX_TOKENS,
                                     temperature=0.6)
        text = out.choices[0].message.content.strip()
    except Exception as e:
        return None, str(e)
    if not text or len(text) > 2000 or _BAD_PATTERNS.search(text):
        return None, f"answer failed validation: {text[:120]!r}"
    if not _finished(text):
        return None, f"answer was cut off: {text[-120:]!r}"
    # Same number whitelist as the read: the facts, the read, the earlier turns
    # (assistant turns already passed this check) and the player's own question.
    source = "\n".join([block or "", report or "", question]
                       + [m["content"] for m in history])
    if not _numbers_ok(text, source):
        return None, f"answer used a number not in the facts: {text[:120]!r}"
    return text, None
