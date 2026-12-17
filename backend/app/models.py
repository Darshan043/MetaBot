from datetime import date, datetime, timezone

from sqlalchemy import JSON, Boolean, Date, DateTime, Float, ForeignKey, Integer, String, Text, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column

from .db import Base


def utcnow() -> datetime:
    """Naive UTC, so SQLite and PostgreSQL behave the same."""
    return datetime.now(timezone.utc).replace(tzinfo=None)


class Setting(Base):
    __tablename__ = "settings"
    key: Mapped[str] = mapped_column(String(100), primary_key=True)
    value: Mapped[str] = mapped_column(Text)
    updated_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow, onupdate=utcnow)


class AdAccount(Base):
    __tablename__ = "ad_accounts"
    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    platform: Mapped[str] = mapped_column(String(20))
    name: Mapped[str] = mapped_column(String(300))
    currency: Mapped[str] = mapped_column(String(10), default="USD")
    timezone: Mapped[str] = mapped_column(String(80), default="")
    selected: Mapped[bool] = mapped_column(Boolean, default=False)
    is_sample: Mapped[bool] = mapped_column(Boolean, default=False)


class Campaign(Base):
    __tablename__ = "campaigns"
    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    account_id: Mapped[str] = mapped_column(ForeignKey("ad_accounts.id", ondelete="CASCADE"), index=True)
    name: Mapped[str] = mapped_column(String(500))
    objective: Mapped[str] = mapped_column(String(80), default="")
    status: Mapped[str] = mapped_column(String(40), default="")


class AdSet(Base):
    __tablename__ = "adsets"
    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    campaign_id: Mapped[str] = mapped_column(ForeignKey("campaigns.id", ondelete="CASCADE"), index=True)
    name: Mapped[str] = mapped_column(String(500))
    status: Mapped[str] = mapped_column(String(40), default="")
    optimization_goal: Mapped[str] = mapped_column(String(80), default="")
    audience: Mapped[str] = mapped_column(Text, default="")


class Ad(Base):
    __tablename__ = "ads"
    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    account_id: Mapped[str] = mapped_column(ForeignKey("ad_accounts.id", ondelete="CASCADE"), index=True)
    campaign_id: Mapped[str] = mapped_column(String(64), index=True)
    adset_id: Mapped[str] = mapped_column(String(64), index=True)
    name: Mapped[str] = mapped_column(String(500))
    status: Mapped[str] = mapped_column(String(40), default="")
    launched_on: Mapped[date | None] = mapped_column(Date, nullable=True)


class Asset(Base):
    """One creative file or card. Shared by every ad that runs it."""

    __tablename__ = "assets"
    __table_args__ = (UniqueConstraint("platform", "external_id", name="uq_asset_external"),)
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    platform: Mapped[str] = mapped_column(String(20))
    external_id: Mapped[str] = mapped_column(String(200))
    kind: Mapped[str] = mapped_column(String(20))  # image | video | unknown
    source: Mapped[str] = mapped_column(String(20), default="api")  # api | upload | folder | sample
    ref_code: Mapped[str | None] = mapped_column(String(80), nullable=True, index=True)
    analysis_status: Mapped[str] = mapped_column(String(20), default="none", server_default="none",
                                                 index=True)  # none | pending | waiting | hybrid | analysing | retry | done | failed
    analysis_error: Mapped[str] = mapped_column(Text, default="", server_default="")
    file_path: Mapped[str] = mapped_column(String(500), default="")  # relative to storage/
    preview_only: Mapped[bool] = mapped_column(Boolean, default=False)  # only a thumbnail was retrievable
    headline: Mapped[str] = mapped_column(Text, default="")
    body: Mapped[str] = mapped_column(Text, default="")
    cta: Mapped[str] = mapped_column(String(80), default="")


class CreativeFolder(Base):
    """A folder of creatives. `code` is put in the Meta ad name. `name` is only a label."""

    __tablename__ = "creative_folders"
    code: Mapped[str] = mapped_column(String(80), primary_key=True)
    name: Mapped[str] = mapped_column(String(80), default="", server_default="")
    folder: Mapped[str] = mapped_column(String(255))
    status: Mapped[str] = mapped_column(String(20), default="empty")  # empty | copying | ready | error | missing
    error: Mapped[str] = mapped_column(Text, default="")
    fingerprint: Mapped[str] = mapped_column(String(64), default="")
    notes: Mapped[str] = mapped_column(Text, default="")
    updated_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow, onupdate=utcnow)


class AdAsset(Base):
    __tablename__ = "ad_assets"
    ad_id: Mapped[str] = mapped_column(ForeignKey("ads.id", ondelete="CASCADE"), primary_key=True)
    asset_id: Mapped[int] = mapped_column(ForeignKey("assets.id", ondelete="CASCADE"), primary_key=True)


class DailyInsight(Base):
    __tablename__ = "daily_insights"
    ad_id: Mapped[str] = mapped_column(ForeignKey("ads.id", ondelete="CASCADE"), primary_key=True)
    day: Mapped[date] = mapped_column(Date, primary_key=True, index=True)
    spend: Mapped[float] = mapped_column(Float, default=0)
    impressions: Mapped[int] = mapped_column(Integer, default=0)
    reach: Mapped[int] = mapped_column(Integer, default=0)  # single-day reach; never sum across days
    clicks: Mapped[int] = mapped_column(Integer, default=0)
    link_clicks: Mapped[int] = mapped_column(Integer, default=0)
    engagements: Mapped[int] = mapped_column(Integer, default=0)
    video_3s: Mapped[int] = mapped_column(Integer, default=0)
    thruplays: Mapped[int] = mapped_column(Integer, default=0)
    video_p25: Mapped[int] = mapped_column(Integer, default=0)
    video_p50: Mapped[int] = mapped_column(Integer, default=0)
    video_p75: Mapped[int] = mapped_column(Integer, default=0)
    video_p100: Mapped[int] = mapped_column(Integer, default=0)
    # Raw action counts and values, so the conversion definition can change without a re-sync.
    actions: Mapped[dict] = mapped_column(JSON, default=dict)
    action_values: Mapped[dict] = mapped_column(JSON, default=dict)


class PeriodReach(Base):
    __tablename__ = "period_reach"
    account_id: Mapped[str] = mapped_column(ForeignKey("ad_accounts.id", ondelete="CASCADE"), primary_key=True)
    since: Mapped[date] = mapped_column(Date, primary_key=True)
    until: Mapped[date] = mapped_column(Date, primary_key=True)
    reach: Mapped[int] = mapped_column(Integer, default=0)


class MetaSnapshot(Base):
    """One report exactly as Meta returned it. A new row is kept for each day it is fetched."""

    __tablename__ = "meta_snapshots"
    __table_args__ = (UniqueConstraint("account_id", "level", "breakdown", "days", "until", name="uq_meta_snapshot"),)
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    account_id: Mapped[str] = mapped_column(ForeignKey("ad_accounts.id", ondelete="CASCADE"))
    level: Mapped[str] = mapped_column(String(20))
    breakdown: Mapped[str] = mapped_column(String(20))
    days: Mapped[int] = mapped_column(Integer)  # 0 means all the history Meta keeps
    until: Mapped[date] = mapped_column(Date)
    data: Mapped[dict] = mapped_column(JSON)  # {"rows": [...], "notes": [...]}
    fetched_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)


class CreativeAnalysis(Base):
    __tablename__ = "creative_analyses"
    asset_id: Mapped[int] = mapped_column(ForeignKey("assets.id", ondelete="CASCADE"), primary_key=True)
    model: Mapped[str] = mapped_column(String(80))
    data: Mapped[dict] = mapped_column(JSON)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)


class AnalysisStage(Base):
    """One saved step for a creative file.

    TwelveLabs writes current visual-analysis rows with stage ``twelvelabs``.
    Historical Gemini rows with stage ``gemini`` are retained for existing reports.
    """

    __tablename__ = "analysis_stages"
    __table_args__ = (
        UniqueConstraint("asset_id", "stage", "content_key", name="uq_analysis_stage"),
    )
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    asset_id: Mapped[int] = mapped_column(ForeignKey("assets.id", ondelete="CASCADE"), index=True)
    file_sha256: Mapped[str] = mapped_column(String(64))
    stage: Mapped[str] = mapped_column(String(20))
    status: Mapped[str] = mapped_column(String(20))
    remote_id: Mapped[str] = mapped_column(String(200), default="")
    model: Mapped[str] = mapped_column(String(80), default="")
    content_key: Mapped[str] = mapped_column(String(64), default="")
    result: Mapped[dict] = mapped_column(JSON, default=dict)
    safe_error: Mapped[str] = mapped_column(Text, default="")
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)
    updated_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow, onupdate=utcnow)


class ApiUsage(Base):
    """One provider request. The request id stops the same call from being recorded twice."""

    __tablename__ = "api_usage"
    __table_args__ = (UniqueConstraint("request_id", name="uq_api_usage_request"),)
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    request_id: Mapped[str] = mapped_column(String(120))
    asset_id: Mapped[int | None] = mapped_column(ForeignKey("assets.id", ondelete="SET NULL"), nullable=True, index=True)
    provider: Mapped[str] = mapped_column(String(20))
    model: Mapped[str] = mapped_column(String(80))
    input_tokens: Mapped[int | None] = mapped_column(Integer, nullable=True)
    output_tokens: Mapped[int | None] = mapped_column(Integer, nullable=True)
    total_tokens: Mapped[int | None] = mapped_column(Integer, nullable=True)
    estimated_cost: Mapped[float | None] = mapped_column(Float, nullable=True)
    currency: Mapped[str] = mapped_column(String(10), default="USD")
    status: Mapped[str] = mapped_column(String(20))  # succeeded | failed
    requested_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)


class Recommendation(Base):
    __tablename__ = "recommendations"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    title: Mapped[str] = mapped_column(String(300))
    detail: Mapped[str] = mapped_column(Text)
    category: Mapped[str] = mapped_column(String(40), default="test")
    asset_id: Mapped[int | None] = mapped_column(ForeignKey("assets.id", ondelete="SET NULL"), nullable=True)
    is_sample: Mapped[bool] = mapped_column(Boolean, default=False)
    status: Mapped[str] = mapped_column(String(20), default="open")  # open | done | dismissed
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)


class Alert(Base):
    __tablename__ = "alerts"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    kind: Mapped[str] = mapped_column(String(40))
    title: Mapped[str] = mapped_column(String(300))
    detail: Mapped[str] = mapped_column(Text)
    dedupe_key: Mapped[str] = mapped_column(String(200), unique=True)
    is_sample: Mapped[bool] = mapped_column(Boolean, default=False)
    read: Mapped[bool] = mapped_column(Boolean, default=False)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)


class ChatSession(Base):
    __tablename__ = "chat_sessions"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    title: Mapped[str] = mapped_column(String(300), default="New chat")
    kind: Mapped[str] = mapped_column(String(20), default="chat")  # chat | report
    report_key: Mapped[str | None] = mapped_column(String(80), nullable=True, index=True)
    status: Mapped[str] = mapped_column(String(20), default="idle")  # idle | running | error
    unread: Mapped[bool] = mapped_column(Boolean, default=False)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)
    updated_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow, onupdate=utcnow)


class ChatMessage(Base):
    __tablename__ = "chat_messages"
    __table_args__ = (UniqueConstraint("chat_id", "event_id", name="uq_message_event"),)
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    chat_id: Mapped[int] = mapped_column(ForeignKey("chat_sessions.id", ondelete="CASCADE"), index=True)
    role: Mapped[str] = mapped_column(String(20))  # user | assistant | tool | notice
    content: Mapped[str] = mapped_column(Text, default="")
    data: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    event_id: Mapped[str | None] = mapped_column(String(100), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)


class SyncRun(Base):
    __tablename__ = "sync_runs"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    kind: Mapped[str] = mapped_column(String(20))  # daily | backfill | manual
    status: Mapped[str] = mapped_column(String(20), default="running")  # running | success | partial | failed
    message: Mapped[str] = mapped_column(Text, default="")
    since: Mapped[date] = mapped_column(Date)
    until: Mapped[date] = mapped_column(Date)
    counts: Mapped[dict] = mapped_column(JSON, default=dict)
    started_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)
    heartbeat_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)
    finished_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)
