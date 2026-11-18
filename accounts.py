"""Player accounts: who is signed in, and their saved players, seasons, games
and pathway reads.

Sign-in is Streamlit's built-in st.login (an Auth0 account behind it), so this
app never sees or stores a password. Data lives in the database named by the
[connections.db] secret: Postgres (Neon) on the live app, or a local SQLite
file for testing.

Privacy rule: every query is limited to the signed-in account. The account is
found only from st.user.sub (Auth0's permanent ID), never from a form field or
the web address, and every value goes in through a bound parameter.
"""

import hashlib
import json
from datetime import date, datetime, timezone
from pathlib import Path

import sqlalchemy as sa
import streamlit as st

MODEL_FILE = Path(__file__).parent / "deploy_artifacts" / "model.cbm"
POSITIONS = ["C", "W", "F", "D", "G"]          # the model reads C, W and F only
READ_POSITIONS = {"C", "W", "F"}
GAME_TYPES = {"regular": "Regular season", "playoff": "Playoff", "tournament": "Tournament / showcase"}
MIN_AGE = 13       # younger players need a parent's account (COPPA)
ADULT_AGE = 18     # parent / guardian accounts

meta = sa.MetaData()
_id = lambda: sa.Column("id", sa.Integer, primary_key=True, autoincrement=True)  # noqa: E731
_now = lambda: datetime.now(timezone.utc)  # noqa: E731

app_user = sa.Table(
    "app_user", meta, _id(),
    sa.Column("auth_sub", sa.String, nullable=False, unique=True),
    sa.Column("email", sa.String),
    sa.Column("role", sa.String, nullable=False),           # 'player' or 'parent'
    sa.Column("birth_year", sa.Integer, nullable=False),
    sa.Column("birth_month", sa.Integer, nullable=False),
    sa.Column("stay_in_touch", sa.Boolean, default=False),
    sa.Column("review_asked_at", sa.DateTime(timezone=True)),  # last time we asked for a review
    sa.Column("review_asks", sa.Integer, default=0),           # asks in the past year
    sa.Column("consent_at", sa.DateTime(timezone=True), nullable=False),
    sa.Column("created_at", sa.DateTime(timezone=True), default=_now),
)
player = sa.Table(
    "player", meta, _id(),
    sa.Column("owner_id", sa.ForeignKey("app_user.id", ondelete="CASCADE"), nullable=False, index=True),
    sa.Column("display_name", sa.String, nullable=False),   # first name or nickname only
    sa.Column("birth_year", sa.Integer, nullable=False),
    sa.Column("birth_month", sa.Integer, nullable=False),
    sa.Column("position", sa.String, nullable=False),
    sa.Column("shoots", sa.String, nullable=False),
    sa.Column("nation", sa.String, nullable=False),
    sa.Column("birth_country", sa.String, nullable=False),
    sa.Column("created_at", sa.DateTime(timezone=True), default=_now),
)
season = sa.Table(
    "season", meta, _id(),
    sa.Column("player_id", sa.ForeignKey("player.id", ondelete="CASCADE"), nullable=False, index=True),
    sa.Column("start_year", sa.Integer, nullable=False),     # 2025 = the 2025-26 season
    sa.Column("team", sa.String, nullable=False),
    sa.Column("league", sa.String, nullable=False),
    sa.Column("level", sa.String, nullable=False),
    sa.Column("team_score", sa.Float),
    sa.Column("height_cm", sa.Integer, nullable=False),
    sa.Column("status", sa.String, nullable=False, default="complete"),  # or 'in_progress'
    sa.Column("gp", sa.Integer, nullable=False, default=0),
    sa.Column("g", sa.Integer, nullable=False, default=0),
    sa.Column("a", sa.Integer, nullable=False, default=0),
    sa.Column("pim", sa.Integer, nullable=False, default=0),
    sa.Column("plus_minus", sa.Integer),
    sa.Column("source_url", sa.String),
    sa.Column("updated_at", sa.DateTime(timezone=True), default=_now, onupdate=_now),
)
game = sa.Table(
    "game", meta, _id(),
    sa.Column("season_id", sa.ForeignKey("season.id", ondelete="CASCADE"), nullable=False, index=True),
    sa.Column("game_date", sa.Date, nullable=False),
    sa.Column("opponent", sa.String),
    sa.Column("game_type", sa.String, nullable=False),
    sa.Column("home_away", sa.String),
    sa.Column("g", sa.Integer, nullable=False, default=0),
    sa.Column("a", sa.Integer, nullable=False, default=0),
    sa.Column("pim", sa.Integer, nullable=False, default=0),
    sa.Column("plus_minus", sa.Integer),
    sa.Column("shots", sa.Integer),
    sa.Column("created_at", sa.DateTime(timezone=True), default=_now),
)
pathway_read = sa.Table(
    "pathway_read", meta, _id(),
    sa.Column("player_id", sa.ForeignKey("player.id", ondelete="CASCADE"), nullable=False, index=True),
    sa.Column("season_id", sa.ForeignKey("season.id", ondelete="SET NULL")),
    sa.Column("model_version", sa.String, nullable=False),
    sa.Column("inputs", sa.Text, nullable=False),            # JSON: the exact model inputs
    sa.Column("t1", sa.String), sa.Column("t2", sa.String),
    sa.Column("tier", sa.String), sa.Column("gap", sa.Float),
    sa.Column("proba", sa.Text),                             # JSON; developer view only
    sa.Column("report", sa.Text), sa.Column("report_source", sa.String),
    sa.Column("created_at", sa.DateTime(timezone=True), default=_now),
)


review = sa.Table(  # one review per account, about EliteInSight itself
    "review", meta, _id(),
    sa.Column("user_id", sa.ForeignKey("app_user.id", ondelete="CASCADE"), nullable=False, unique=True),
    sa.Column("stars", sa.Integer, nullable=False),          # 1-5
    sa.Column("title", sa.String),
    sa.Column("body", sa.Text),
    sa.Column("display_name", sa.String, nullable=False),   # nickname or first name + initial
    sa.Column("insider", sa.Boolean, default=False),         # friend/family/teammate of the team (FTC)
    sa.Column("status", sa.String, nullable=False, default="pending"),  # pending/published/removed
    sa.Column("removal_reason", sa.String),
    sa.Column("auto_flags", sa.String),                      # filter hits, for the moderator only
    sa.Column("owner_reply", sa.Text),
    sa.Column("reply_at", sa.DateTime(timezone=True)),
    sa.Column("app_version", sa.String),
    sa.Column("created_at", sa.DateTime(timezone=True), default=_now),
    sa.Column("updated_at", sa.DateTime(timezone=True), default=_now),
)
review_flag = sa.Table(  # "Report" clicks; one per account per review
    "review_flag", meta,
    sa.Column("review_id", sa.ForeignKey("review.id", ondelete="CASCADE"), primary_key=True),
    sa.Column("user_id", sa.ForeignKey("app_user.id", ondelete="CASCADE"), primary_key=True),
    sa.Column("created_at", sa.DateTime(timezone=True), default=_now),
)

# Reasons a review may be removed. Taken from the FTC Consumer Reviews rule
# (16 CFR 465.7): removal must follow published reasons applied the same way
# whatever the star rating. Low ratings are never a reason.
REMOVAL_REASONS = {
    "personal_info": "Shares someone's personal information",
    "harassment": "Harassing, abusive, or threatening",
    "obscene": "Obscene or vulgar",
    "discriminatory": "Discriminatory",
    "fake": "Reasonably believed to be fake",
    "off_topic": "Not about EliteInSight",
    "spam": "Spam or advertising",
}


# -----------------------------------------------------------------------------
# Setup
# -----------------------------------------------------------------------------
def enabled():
    """Accounts switch on only when both sign-in and the database are set up in
    secrets. Until then the app runs exactly as before, with no sign-in."""
    try:
        return "auth" in st.secrets and "db" in st.secrets.get("connections", {})
    except Exception:  # no secrets file at all
        return False


@st.cache_resource
def engine():
    # pool_pre_ping: Neon closes idle connections when it scales to zero; test
    # each one before use instead of failing the first query after a quiet spell.
    eng = sa.create_engine(st.secrets["connections"]["db"]["url"], pool_pre_ping=True)
    if eng.dialect.name == "sqlite":  # SQLite needs this for ON DELETE CASCADE
        sa.event.listen(eng, "connect", lambda c, _: c.execute("PRAGMA foreign_keys=ON"))
    meta.create_all(eng)  # creates missing tables; never changes existing ones
    return eng


@st.cache_resource
def model_version():
    return hashlib.sha256(MODEL_FILE.read_bytes()).hexdigest()[:12]


def signed_in_sub():
    """Auth0's permanent ID for the signed-in person, or None."""
    return st.user.get("sub") if st.user.is_logged_in else None


def is_owner():
    """The app owner: signed in with the ADMIN_EMAIL address, and Auth0 has
    confirmed they own it. Deliberately not the ?dev= key: a key in a web
    address can leak, and the admin page shows players' data."""
    try:
        owner = st.secrets.get("ADMIN_EMAIL", "")
    except Exception:
        return False
    return bool(owner) and st.user.is_logged_in and st.user.get("email") == owner         and st.user.get("email_verified") is True


def age_on(birth_year, birth_month, today=None):
    """Whole years, counting a birthday as reached on the 1st of its month
    (we store year and month, not the full date)."""
    today = today or date.today()
    return today.year - birth_year - (today.month < birth_month)


def season_age(birth_year, start_year):
    """Age in a season, as the player's age at the end of that season's first
    calendar year (born 2008 -> 17 in 2025-26). ASSUMPTION: check this matches
    how the training data's '(17)' columns were defined."""
    return start_year - birth_year


def season_label(start_year):
    return f"{start_year}-{(start_year + 1) % 100:02d}"


# -----------------------------------------------------------------------------
# Account
# -----------------------------------------------------------------------------
def _row(r):
    return dict(r._mapping) if r is not None else None


def get_user(sub):
    with engine().connect() as c:
        return _row(c.execute(sa.select(app_user).where(app_user.c.auth_sub == sub)).first())


def create_user(sub, email, role, birth_year, birth_month, stay_in_touch):
    with engine().begin() as c:
        c.execute(sa.insert(app_user).values(
            auth_sub=sub, email=email, role=role, birth_year=birth_year,
            birth_month=birth_month, stay_in_touch=stay_in_touch, consent_at=_now()))
    return get_user(sub)


def set_stay_in_touch(user_id, value):
    with engine().begin() as c:
        c.execute(sa.update(app_user).where(app_user.c.id == user_id).values(stay_in_touch=value))


def delete_user(user_id):
    """Deletes the account and, through ON DELETE CASCADE, every player,
    season, game and read under it."""
    with engine().begin() as c:
        c.execute(sa.delete(app_user).where(app_user.c.id == user_id))


def export_user(user_id):
    """Everything stored for this account, as JSON text."""
    with engine().connect() as c:
        out = {"account": _row(c.execute(sa.select(app_user).where(app_user.c.id == user_id)).first())}
        pids = sa.select(player.c.id).where(player.c.owner_id == user_id)
        sids = sa.select(season.c.id).where(season.c.player_id.in_(pids))
        for name, t, cond in (("players", player, player.c.owner_id == user_id),
                              ("seasons", season, season.c.player_id.in_(pids)),
                              ("games", game, game.c.season_id.in_(sids)),
                              ("pathway_reads", pathway_read, pathway_read.c.player_id.in_(pids)),
                              ("review", review, review.c.user_id == user_id)):
            out[name] = [dict(r._mapping) for r in c.execute(sa.select(t).where(cond))]
    return json.dumps(out, indent=2, default=str)


# -----------------------------------------------------------------------------
# Players (an account owns one or more; a parent may add several)
# -----------------------------------------------------------------------------
def players(user_id):
    with engine().connect() as c:
        return [dict(r._mapping) for r in c.execute(
            sa.select(player).where(player.c.owner_id == user_id).order_by(player.c.id))]


def save_player(user_id, values, player_id=None):
    with engine().begin() as c:
        if player_id is None:
            return c.execute(sa.insert(player).values(owner_id=user_id, **values)).inserted_primary_key[0]
        c.execute(sa.update(player).where(player.c.id == player_id, player.c.owner_id == user_id)
                  .values(**values))
        return player_id


def _owned_player(user_id):
    return sa.select(player.c.id).where(player.c.owner_id == user_id)


def delete_player(user_id, player_id):
    with engine().begin() as c:
        c.execute(sa.delete(player).where(player.c.id == player_id, player.c.owner_id == user_id))


# -----------------------------------------------------------------------------
# Seasons and games
# -----------------------------------------------------------------------------
def seasons(user_id, player_id):
    with engine().connect() as c:
        return [dict(r._mapping) for r in c.execute(
            sa.select(season).where(season.c.player_id == player_id,
                                    season.c.player_id.in_(_owned_player(user_id)))
            .order_by(season.c.start_year.desc(), season.c.id.desc()))]


def save_season(user_id, player_id, values, season_id=None):
    """Insert or update one season. Returns its id, or None if the player
    isn't this account's."""
    with engine().begin() as c:
        owned = c.execute(sa.select(player.c.id).where(
            player.c.id == player_id, player.c.owner_id == user_id)).first()
        if not owned:
            return None
        if season_id is None:
            return c.execute(sa.insert(season).values(player_id=player_id, **values)).inserted_primary_key[0]
        c.execute(sa.update(season).where(season.c.id == season_id, season.c.player_id == player_id)
                  .values(**values))
        return season_id


def delete_season(user_id, season_id):
    with engine().begin() as c:
        c.execute(sa.delete(season).where(season.c.id == season_id,
                                          season.c.player_id.in_(_owned_player(user_id))))


def _owned_season(user_id):
    return sa.select(season.c.id).where(season.c.player_id.in_(_owned_player(user_id)))


def games(user_id, player_id, limit=20):
    with engine().connect() as c:
        q = (sa.select(game, season.c.start_year, season.c.team)
             .join(season, game.c.season_id == season.c.id)
             .where(season.c.player_id == player_id, season.c.player_id.in_(_owned_player(user_id)))
             .order_by(game.c.game_date.desc(), game.c.id.desc()).limit(limit))
        return [dict(r._mapping) for r in c.execute(q)]


def post_game(user_id, season_id, values):
    """Save one game and add it to its season's totals, in one transaction so
    the game log and the totals can't disagree. Returns False if the season
    isn't this account's."""
    with engine().begin() as c:
        if not c.execute(sa.select(season.c.id).where(
                season.c.id == season_id, season.c.id.in_(_owned_season(user_id)))).first():
            return False
        c.execute(sa.insert(game).values(season_id=season_id, **values))
        c.execute(sa.update(season).where(season.c.id == season_id).values(
            gp=season.c.gp + 1, g=season.c.g + values["g"], a=season.c.a + values["a"],
            pim=season.c.pim + values["pim"],
            plus_minus=(sa.func.coalesce(season.c.plus_minus, 0) + values["plus_minus"]
                        if values.get("plus_minus") is not None else season.c.plus_minus)))
        return True


def delete_game(user_id, game_id):
    """Remove a game and take it back out of its season's totals."""
    with engine().begin() as c:
        gm = c.execute(sa.select(game).where(
            game.c.id == game_id, game.c.season_id.in_(_owned_season(user_id)))).first()
        if not gm:
            return
        c.execute(sa.delete(game).where(game.c.id == game_id))
        c.execute(sa.update(season).where(season.c.id == gm.season_id).values(
            gp=sa.func.max(season.c.gp - 1, 0) if engine().dialect.name == "sqlite"
            else sa.func.greatest(season.c.gp - 1, 0),
            g=season.c.g - gm.g, a=season.c.a - gm.a, pim=season.c.pim - gm.pim,
            plus_minus=(season.c.plus_minus - gm.plus_minus
                        if gm.plus_minus is not None else season.c.plus_minus)))


# -----------------------------------------------------------------------------
# Pathway reads (the GHIN "revision history")
# -----------------------------------------------------------------------------
def save_read(user_id, player_id, season_id, r):
    with engine().begin() as c:
        owned = c.execute(sa.select(player.c.id).where(
            player.c.id == player_id, player.c.owner_id == user_id)).first()
        if not owned:
            return None
        return c.execute(sa.insert(pathway_read).values(
            player_id=player_id, season_id=season_id, model_version=model_version(),
            inputs=json.dumps(r["inputs"]), t1=r["t1"], t2=r["t2"], tier=r["tier"],
            gap=float(r["gap"]), proba=json.dumps(r["proba"]), report=r["report"],
            report_source=r["source"])).inserted_primary_key[0]


def reads(user_id, player_id):
    with engine().connect() as c:
        rows = c.execute(
            sa.select(pathway_read, season.c.start_year)
            .join(season, pathway_read.c.season_id == season.c.id, isouter=True)
            .where(pathway_read.c.player_id == player_id,
                   pathway_read.c.player_id.in_(_owned_player(user_id)))
            .order_by(pathway_read.c.created_at.desc(), pathway_read.c.id.desc()))
        return [{**r._mapping, "inputs": json.loads(r.inputs)} for r in rows]


# -----------------------------------------------------------------------------
# Reviews of EliteInSight
# -----------------------------------------------------------------------------
REVIEW_ASK_GAP_DAYS = 14   # at least two weeks between review prompts...
REVIEW_ASKS_PER_YEAR = 3   # ...and at most three a year (Apple's limit for its own prompt)
MIN_REVIEWS_FOR_AVERAGE = 5

_FLAG_PATTERNS = {
    "email": r"[\w.+-]+@[\w-]+\.[\w.]+",
    "phone": r"(?:\+?\d[\s.-]?)?\(?\d{3}\)?[\s.-]?\d{3}[\s.-]?\d{4}",
    "link": r"https?://|www\.|\.(?:com|net|org|ca|io)\b",
    "social handle": r"(?<![\w@])@\w{2,}",
    "language": r"\b(?:fuck\w*|shit\w*|bitch\w*|asshole\w*|cunt\w*|dick\b|retard\w*|fag\w*)",
}


def auto_flags(*texts):
    """Things the moderator should look at before publishing. Flags only;
    nothing is deleted automatically."""
    import re
    text = " ".join(t for t in texts if t)
    return ", ".join(name for name, pat in _FLAG_PATTERNS.items() if re.search(pat, text, re.I))


def my_review(user_id):
    with engine().connect() as c:
        return _row(c.execute(sa.select(review).where(review.c.user_id == user_id)).first())


def save_review(user_id, stars, title, body, display_name, app_version, insider=False):
    """Create or update this account's review. Every new or edited review
    waits for approval, whatever its rating."""
    if not 1 <= int(stars) <= 5:
        raise ValueError("stars must be 1-5")
    values = dict(stars=int(stars), title=title or None, body=body or None,
                  display_name=display_name, insider=bool(insider),
                  status="pending", removal_reason=None,
                  auto_flags=auto_flags(title, body, display_name) or None,
                  app_version=app_version, updated_at=_now())
    with engine().begin() as c:
        if c.execute(sa.select(review.c.id).where(review.c.user_id == user_id)).first():
            c.execute(sa.update(review).where(review.c.user_id == user_id).values(**values))
        else:
            c.execute(sa.insert(review).values(user_id=user_id, **values))


def delete_review(user_id):
    with engine().begin() as c:
        c.execute(sa.delete(review).where(review.c.user_id == user_id))


def mark_review_asked(user_id):
    with engine().begin() as c:
        u = c.execute(sa.select(app_user.c.review_asked_at, app_user.c.review_asks)
                      .where(app_user.c.id == user_id)).first()
        fresh_year = u.review_asked_at is None or _days_since(u.review_asked_at) >= 365
        c.execute(sa.update(app_user).where(app_user.c.id == user_id).values(
            review_asked_at=_now(), review_asks=1 if fresh_year else (u.review_asks or 0) + 1))


def _days_since(t):
    if t.tzinfo is None:  # SQLite returns naive UTC times
        t = t.replace(tzinfo=timezone.utc)
    return (_now() - t).days


def should_ask_for_review(user):
    """Ask everyone (never only happy users), but not someone who already
    reviewed, not within REVIEW_ASK_GAP_DAYS of the last ask, and not more
    than REVIEW_ASKS_PER_YEAR times in a year."""
    if my_review(user["id"]):
        return False
    last = user.get("review_asked_at")
    if last is None:
        return True
    days = _days_since(last)
    if days >= 365:
        return True
    return days >= REVIEW_ASK_GAP_DAYS and (user.get("review_asks") or 0) < REVIEW_ASKS_PER_YEAR


def _review_select():
    """Review rows with the reviewer's role and whether they have run a read."""
    has_read = sa.exists().where(pathway_read.c.player_id == player.c.id,
                                 player.c.owner_id == review.c.user_id)
    return (sa.select(review, app_user.c.role, app_user.c.email, has_read.label("verified"),
                      sa.select(sa.func.count()).where(review_flag.c.review_id == review.c.id)
                      .scalar_subquery().label("reports"))
            .join(app_user, app_user.c.id == review.c.user_id))


def published_reviews(sort="newest"):
    order = {"newest": [review.c.created_at.desc()],
             "highest": [review.c.stars.desc(), review.c.created_at.desc()],
             "lowest": [review.c.stars.asc(), review.c.created_at.desc()]}[sort]
    with engine().connect() as c:
        rows = c.execute(_review_select().where(review.c.status == "published").order_by(*order, review.c.id.desc()))
        # the email column is for the moderator view only
        return [{k: v for k, v in r._mapping.items() if k != "email"} for r in rows]


def review_summary():
    """{stars: count} over published reviews."""
    with engine().connect() as c:
        rows = c.execute(sa.select(review.c.stars, sa.func.count()).where(review.c.status == "published")
                         .group_by(review.c.stars))
        counts = {s: 0 for s in range(1, 6)}
        counts.update({s: n for s, n in rows})
        return counts


def report_review(user_id, review_id):
    with engine().begin() as c:
        if not c.execute(sa.select(review_flag).where(review_flag.c.review_id == review_id,
                                                      review_flag.c.user_id == user_id)).first():
            c.execute(sa.insert(review_flag).values(review_id=review_id, user_id=user_id))


# -----------------------------------------------------------------------------
# Owner (admin) view. app.py only calls these for the verified owner email.
# -----------------------------------------------------------------------------
def admin_reviews(status=None):
    q = _review_select().order_by(review.c.updated_at.desc())
    if status:
        q = q.where(review.c.status == status)
    with engine().connect() as c:
        return [dict(r._mapping) for r in c.execute(q)]


def moderate_review(review_id, status, reason=None):
    if status == "removed" and reason not in REMOVAL_REASONS:
        raise ValueError("removing a review needs one of the published reasons")
    with engine().begin() as c:
        c.execute(sa.update(review).where(review.c.id == review_id).values(
            status=status, removal_reason=reason if status == "removed" else None))


def reply_to_review(review_id, text):
    with engine().begin() as c:
        c.execute(sa.update(review).where(review.c.id == review_id).values(
            owner_reply=text or None, reply_at=_now() if text else None))


def admin_stats():
    with engine().connect() as c:
        return {name: c.execute(sa.select(sa.func.count()).select_from(t)).scalar()
                for name, t in (("Accounts", app_user), ("Players", player), ("Seasons", season),
                                ("Games", game), ("Pathway reads", pathway_read), ("Reviews", review))}


def admin_players():
    """Every player with their account and activity counts."""
    n_seasons = (sa.select(sa.func.count()).where(season.c.player_id == player.c.id)
                 .scalar_subquery())
    n_reads = (sa.select(sa.func.count()).where(pathway_read.c.player_id == player.c.id)
               .scalar_subquery())
    with engine().connect() as c:
        return [dict(r._mapping) for r in c.execute(
            sa.select(player, app_user.c.email, app_user.c.role,
                      n_seasons.label("seasons"), n_reads.label("reads"))
            .join(app_user, app_user.c.id == player.c.owner_id).order_by(player.c.id.desc()))]


def admin_player_detail(player_id):
    """Seasons and reads for one player (owner view: no account filter)."""
    with engine().connect() as c:
        ss = [dict(r._mapping) for r in c.execute(
            sa.select(season).where(season.c.player_id == player_id).order_by(season.c.start_year.desc()))]
        rs = [{**r._mapping, "inputs": json.loads(r.inputs)} for r in c.execute(
            sa.select(pathway_read).where(pathway_read.c.player_id == player_id)
            .order_by(pathway_read.c.created_at.desc()))]
    return ss, rs
