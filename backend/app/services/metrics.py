"""All performance numbers are calculated here, never by the model."""

from collections.abc import Iterable
from dataclasses import dataclass
from datetime import date, timedelta
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from ..models import Ad, AdAccount, AdAsset, AdSet, Asset, Campaign, CreativeAnalysis, DailyInsight
from . import config_store

SUM_FIELDS = (
    "spend", "impressions", "clicks", "link_clicks", "engagements", "video_3s",
    "thruplays", "video_p25", "video_p50", "video_p75", "video_p100",
)
ANALYSIS_DIMENSIONS = ("hook_type", "style", "pain_point", "positioning")
GROUP_DIMENSIONS = (
    "day", "account", "platform", "campaign", "adset", "ad", "creative", "format", "audience",
    "objective", "cta", *ANALYSIS_DIMENSIONS,
)


@dataclass
class Row:
    """One ad-day joined to everything it can be grouped by."""

    insight: DailyInsight
    ad: Ad
    account: AdAccount
    campaign: Campaign | None
    adset: AdSet | None
    assets: list[Asset]
    analyses: dict[int, dict]


def default_range(days: int = 30, today: date | None = None) -> tuple[date, date]:
    until = (today or date.today()) - timedelta(days=1)
    return until - timedelta(days=days - 1), until


def previous_range(since: date, until: date) -> tuple[date, date]:
    length = (until - since).days + 1
    return since - timedelta(days=length), since - timedelta(days=1)


def active_account_ids(db: Session, account_id: str | None = None) -> list[str]:
    query = select(AdAccount.id).where(AdAccount.selected.is_(True))
    if account_id:
        query = query.where(AdAccount.id == account_id)
    return list(db.scalars(query))


def load_rows(
    db: Session, since: date, until: date, *, account_id: str | None = None,
    campaign_id: str | None = None, adset_id: str | None = None, ad_ids: Iterable[str] | None = None,
) -> list[Row]:
    query = (
        select(DailyInsight, Ad, AdAccount, Campaign, AdSet)
        .join(Ad, Ad.id == DailyInsight.ad_id)
        .join(AdAccount, AdAccount.id == Ad.account_id)
        .outerjoin(Campaign, Campaign.id == Ad.campaign_id)
        .outerjoin(AdSet, AdSet.id == Ad.adset_id)
        .where(DailyInsight.day >= since, DailyInsight.day <= until)
        .where(Ad.account_id.in_(active_account_ids(db, account_id)))
    )
    if campaign_id:
        query = query.where(Ad.campaign_id == campaign_id)
    if adset_id:
        query = query.where(Ad.adset_id == adset_id)
    if ad_ids is not None:
        query = query.where(Ad.id.in_(list(ad_ids)))
    records = db.execute(query).all()

    wanted = {ad.id for _, ad, *_ in records}
    assets_by_ad: dict[str, list[Asset]] = {}
    analyses: dict[int, dict] = {}
    if wanted:
        links = db.execute(
            select(AdAsset.ad_id, Asset, CreativeAnalysis)
            .join(Asset, Asset.id == AdAsset.asset_id)
            .outerjoin(CreativeAnalysis, CreativeAnalysis.asset_id == Asset.id)
            .where(AdAsset.ad_id.in_(wanted))
        ).all()
        for ad_id, asset, analysis in links:
            assets_by_ad.setdefault(ad_id, []).append(asset)
            if analysis:
                analyses[asset.id] = analysis.data

    return [
        Row(insight, ad, account, campaign, adset, assets_by_ad.get(ad.id, []), analyses)
        for insight, ad, account, campaign, adset in records
    ]


def primary_asset(assets: list[Asset]) -> Asset | None:
    """The asset an ad's numbers belong to, if that can be said honestly."""
    if len(assets) == 1:
        return assets[0]
    # Several files from one creative folder are versions of one creative.
    codes = {a.ref_code for a in assets}
    if assets and len(codes) == 1 and None not in codes:
        return min(assets, key=lambda a: (a.kind != "video", a.id))
    return None


def group_key(row: Row, dimension: str) -> tuple[str, str, dict[str, Any]]:
    """Return (key, label, extra fields) for one row under a grouping dimension."""
    single = primary_asset(row.assets)
    if dimension == "day":
        day = row.insight.day.isoformat()
        return day, day, {}
    if dimension == "account":
        return row.account.id, row.account.name, {}
    if dimension == "platform":
        return row.account.platform, row.account.platform.title(), {}
    if dimension == "campaign":
        name = row.campaign.name if row.campaign else row.ad.campaign_id
        return row.ad.campaign_id, name, {}
    if dimension == "adset":
        name = row.adset.name if row.adset else row.ad.adset_id
        return row.ad.adset_id, name, {}
    if dimension == "ad":
        return row.ad.id, row.ad.name, {"ad_id": row.ad.id}
    if dimension == "audience":
        value = (row.adset.audience if row.adset else "") or "Unknown audience"
        return value, value, {}
    if dimension == "objective":
        value = (row.campaign.objective if row.campaign else "") or "Unknown objective"
        return value, value, {}
    if dimension == "creative":
        if single:
            label = single.ref_code or single.headline or row.ad.name
            return f"asset:{single.id}", label, {
                "asset_id": single.id, "format": single.kind, "has_file": bool(single.file_path),
                "platform": single.platform, "ref_code": single.ref_code,
            }
        # With several assets (or none) the platform's per-ad numbers cannot be split honestly.
        note = "multiple assets" if row.assets else "no asset"
        return f"ad:{row.ad.id}", f"{row.ad.name} ({note})", {"ad_id": row.ad.id, "format": note}
    if not row.assets:
        return "unknown", "No creative linked", {}
    if dimension == "format":
        kinds = {a.kind for a in row.assets}
        value = kinds.pop() if len(kinds) == 1 else "mixed"
        return value, value.title(), {}
    if single is None:
        return "mixed", "Multiple assets", {}
    if dimension == "cta":
        value = single.cta or "No CTA recorded"
        return value, value, {}
    if dimension in ANALYSIS_DIMENSIONS:
        value = str(row.analyses.get(single.id, {}).get(dimension) or "Not analysed")
        return value, value, {}
    raise ValueError(f"Unknown grouping: {dimension}")


def _ratio(numerator: float, denominator: float, scale: float = 1, digits: int = 2) -> float | None:
    return round(numerator / denominator * scale, digits) if denominator else None


def derive(totals: dict[str, float]) -> dict[str, Any]:
    spend, impressions = totals["spend"], totals["impressions"]
    clicks, link_clicks = totals["clicks"], totals["link_clicks"]
    conversions, revenue = totals["conversions"], totals["revenue"]
    video_impressions = totals["video_impressions"]
    return {
        **{k: (round(v, 2) if k in ("spend", "revenue", "conversions") else int(v))
           for k, v in totals.items() if k != "video_impressions"},
        "ctr": _ratio(clicks, impressions, 100),
        "link_ctr": _ratio(link_clicks, impressions, 100),
        "cpc": _ratio(spend, clicks),
        "cpm": _ratio(spend, impressions, 1000),
        "cvr": _ratio(conversions, link_clicks, 100),
        "cpl": _ratio(spend, conversions),
        "roas": _ratio(revenue, spend) if revenue else None,
        "hook_rate": _ratio(totals["video_3s"], video_impressions, 100),
        "hold_rate": _ratio(totals["thruplays"], totals["video_3s"], 100),
    }


def aggregate(db: Session, rows: list[Row], dimension: str | None = None) -> list[dict[str, Any]]:
    """Sum rows into groups. Different currencies are never added together."""
    conversion_types = config_store.get(db, "conversion_action_types")
    revenue_types = config_store.get(db, "revenue_action_types")
    groups: dict[tuple[str, str], dict[str, Any]] = {}

    for row in rows:
        key, label, extra = group_key(row, dimension) if dimension else ("total", "Total", {})
        currency = row.account.currency
        group = groups.get((key, currency))
        if group is None:
            group = groups[(key, currency)] = {
                "key": key, "label": label, "currency": currency, **extra,
                "ads": set(), "days": set(),
                "totals": dict.fromkeys((*SUM_FIELDS, "conversions", "revenue", "video_impressions"), 0),
            }
        totals, insight = group["totals"], row.insight
        for name in SUM_FIELDS:
            totals[name] += getattr(insight, name) or 0
        totals["conversions"] += sum(float(insight.actions.get(t, 0)) for t in conversion_types)
        totals["revenue"] += sum(float(insight.action_values.get(t, 0)) for t in revenue_types)
        # Hook rate only makes sense over impressions that could play a video.
        if insight.video_3s:
            totals["video_impressions"] += insight.impressions
        group["ads"].add(row.ad.id)
        group["days"].add(insight.day)

    result = []
    for group in groups.values():
        totals = group.pop("totals")
        ads, days = group.pop("ads"), group.pop("days")
        result.append({**group, "ad_count": len(ads), "active_days": len(days), **derive(totals)})
    if dimension == "day":
        return sorted(result, key=lambda g: (g["key"], g["currency"]))
    return sorted(result, key=lambda g: g["spend"], reverse=True)
