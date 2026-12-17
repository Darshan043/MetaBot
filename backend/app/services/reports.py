"""Decide which reports the worker should write. Each becomes a chat on the Bot page."""

from dataclasses import dataclass
from datetime import date, datetime, timedelta

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from ..models import AdAsset, Asset, ChatMessage, ChatSession, DailyInsight, utcnow
from . import config_store

MAX_ATTEMPTS = 3
AD_REPORT_EVERY_DAYS = 7


@dataclass
class Due:
    key: str
    title: str
    command: str  # what a user would type to get the same report


def today() -> date:
    return date.today()


def period_for(kind: str, on: date) -> tuple[date, date]:
    """The most recent complete day, week (Mon-Sun) or calendar month."""
    if kind == "daily":
        return on - timedelta(days=1), on - timedelta(days=1)
    if kind == "weekly":
        until = on - timedelta(days=on.weekday() + 1)
        return until - timedelta(days=6), until
    if kind == "monthly":
        until = on.replace(day=1) - timedelta(days=1)
        return until.replace(day=1), until
    raise ValueError(kind)


def _blocked(statuses: list[str]) -> bool:
    return any(s != "error" for s in statuses) or len(statuses) >= MAX_ATTEMPTS


def _period_reports(db: Session, now: datetime) -> list[Due]:
    wanted = []
    for kind in ("daily", "weekly", "monthly"):
        if not config_store.get(db, f"report_{kind}"):
            continue
        since, until = period_for(kind, now.date())
        if not db.scalar(select(DailyInsight.ad_id).where(
                DailyInsight.day >= since, DailyInsight.day <= until).limit(1)):
            continue  # nothing to report on
        key = f"{kind}:{until.isoformat()}"
        statuses = list(db.scalars(select(ChatSession.status).where(ChatSession.report_key == key)))
        if _blocked(statuses):
            continue
        span = until.isoformat() if since == until else f"{since.isoformat()} to {until.isoformat()}"
        wanted.append(Due(key, f"{kind.title()} report · {span}", f"{kind} report"))
    return wanted


def _ad_reports(db: Session, now: datetime) -> list[Due]:
    """A first report once an ad has enough data, then weekly while it is still delivering."""
    if not config_store.get(db, "auto_report"):
        return []
    minimum = config_store.get(db, "min_impressions")
    waiting = set(db.scalars(select(Asset.ref_code).where(
        Asset.source == "folder", Asset.analysis_status.in_(
            ("pending", "waiting", "hybrid", "analysing", "retry")))))
    codes = list(db.scalars(select(Asset.ref_code).where(Asset.source == "folder").distinct()))
    wanted = []
    for code in sorted(codes):
        if code in waiting:
            continue  # report once the creative has been read
        ads = select(AdAsset.ad_id).join(Asset, Asset.id == AdAsset.asset_id).where(Asset.ref_code == code)
        impressions, latest = db.execute(
            select(func.sum(DailyInsight.impressions), func.max(DailyInsight.day))
            .where(DailyInsight.ad_id.in_(ads), DailyInsight.impressions > 0)).one()
        if not impressions or impressions < minimum or latest < now.date() - timedelta(days=7):
            continue
        recent = list(db.scalars(select(ChatSession.status).where(
            ChatSession.report_key.startswith(f"ad:{code}:", autoescape=True),
            ChatSession.created_at >= utcnow() - timedelta(days=AD_REPORT_EVERY_DAYS))))
        if _blocked(recent):
            continue
        wanted.append(Due(f"ad:{code}:{now.date().isoformat()}", f"Ad report · {code}", f"report {code}"))
    return wanted


def due(db: Session, now: datetime) -> list[Due]:
    if now.hour < int(config_store.get(db, "report_hour")):
        return []
    return _period_reports(db, now) + _ad_reports(db, now)


def create(db: Session, item: Due) -> int:
    chat = ChatSession(title=item.title[:300], kind="report", report_key=item.key[:80],
                       status="running", unread=True)
    db.add(chat)
    db.flush()
    db.add(ChatMessage(chat_id=chat.id, role="user", content=item.command))
    db.commit()
    return chat.id
