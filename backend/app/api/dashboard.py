import mimetypes
from datetime import date

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel
from sqlalchemy import select
from sqlalchemy.orm import Session

from ..connectors.meta import MetaError
from ..core.security import require_admin
from ..db import get_db
from ..models import Ad, AdAccount, AdAsset, Asset, CreativeAnalysis, PeriodReach, Recommendation
from ..services import creative_text, folders, insights, meta_data, metrics, sample_data, storage, sync

router = APIRouter(prefix="/api", tags=["dashboard"], dependencies=[Depends(require_admin)])


class RecommendationStatus(BaseModel):
    status: str


def posted_ads(db: Session, rows: list) -> list[dict]:
    """Every ad that ran, with the files it posted. An ad with several files lists them all."""
    by_ad = {r.ad.id: r.assets for r in rows}
    result = []
    for group in sorted(metrics.aggregate(db, rows, "ad"), key=lambda g: -g["spend"]):
        assets = sorted(by_ad[group["ad_id"]], key=lambda a: (a.kind != "video", a.id))
        result.append({
            **group,
            "headline": next((a.headline for a in assets if a.headline), ""),
            "body": next((a.body for a in assets if a.body), ""),
            "files": [{"asset_id": a.id, "kind": a.kind, "thumbnail_only": a.preview_only}
                      for a in assets if a.file_path],
        })
    return result


@router.get("/dashboard")
def dashboard(since: date | None = None, until: date | None = None, account_id: str | None = None,
              currency: str | None = None, db: Session = Depends(get_db)):
    default_since, default_until = metrics.default_range()
    until = until or default_until
    since = since or default_since
    if since > until or (until - since).days > 1100:
        raise HTTPException(422, "Choose a valid date range.")

    accounts = list(db.scalars(select(AdAccount).where(AdAccount.selected.is_(True)).order_by(AdAccount.name)))
    chosen = [a for a in accounts if not account_id or a.id == account_id]
    currencies = sorted({a.currency for a in chosen})
    currency = currency if currency in currencies else (currencies[0] if currencies else None)

    previous_since, previous_until = metrics.previous_range(since, until)
    rows = metrics.load_rows(db, since, until, account_id=account_id)
    rows = [r for r in rows if r.account.currency == currency]
    previous = [r for r in metrics.load_rows(db, previous_since, previous_until, account_id=account_id)
                if r.account.currency == currency]

    def total(items):
        result = metrics.aggregate(db, items)
        return result[0] if result else None

    creatives = metrics.aggregate(db, rows, "creative")
    in_scope = [a.id for a in chosen if a.currency == currency]
    reach = None
    if len(in_scope) == 1:  # reach cannot be added across accounts
        reach = db.scalar(select(PeriodReach.reach).where(
            PeriodReach.account_id == in_scope[0], PeriodReach.since == since, PeriodReach.until == until))

    recommendations = db.scalars(select(Recommendation).where(Recommendation.status == "open")
                                 .order_by(Recommendation.id.desc()).limit(20))
    with_asset = {r.ad.id for r in rows if r.assets and any(a.file_path for a in r.assets)}
    all_ads = {r.ad.id for r in rows}

    return {
        "since": since.isoformat(), "until": until.isoformat(),
        "accounts": [{"id": a.id, "name": a.name, "currency": a.currency, "platform": a.platform}
                     for a in accounts],
        "currencies": currencies, "currency": currency,
        "sample_data": sample_data.present(db),
        "totals": total(rows), "previous_totals": total(previous), "reach": reach,
        "trend": metrics.aggregate(db, rows, "day"),
        "creatives": creatives[:200],
        "posted": posted_ads(db, rows)[:200],
        "by_format": metrics.aggregate(db, rows, "format"),
        "by_platform": metrics.aggregate(db, rows, "platform"),
        "ranked_ctr": insights.rank(db, creatives, "ctr", 3),
        "ranked_cpl": insights.rank(db, creatives, "cpl", 3),
        "fatigue": insights.detect_fatigue(db, until, account_id),
        "recommendations": [{"id": r.id, "title": r.title, "detail": r.detail, "category": r.category,
                             "asset_id": r.asset_id, "created_at": r.created_at.isoformat() + "Z"}
                            for r in recommendations],
        "creative_coverage": {"ads": len(all_ads), "with_file": len(with_asset)},
        "folders": folders.overview(db)[:100],
        "unmatched_ads": [{"id": a.id, "name": a.name, "status": a.status} for a in db.scalars(
            select(Ad).where(Ad.account_id.in_(in_scope), Ad.id.not_in(
                select(AdAsset.ad_id).join(Asset, Asset.id == AdAsset.asset_id).where(Asset.source == "folder")))
            .order_by(Ad.status, Ad.name).limit(50))],
        "last_sync": next(iter(sync.latest_runs(db, 1)), None),
    }


@router.get("/meta/data")
def meta_report(level: str = "ad", days: int = 30, breakdown: str = "none", account_id: str | None = None,
                refresh: bool = False, db: Session = Depends(get_db)):
    """Meta's own report, saved in the database once a day. days=0 means all the history Meta keeps."""
    if level not in meta_data.LEVELS or breakdown not in meta_data.BREAKDOWNS or not 0 <= days <= 1100:
        raise HTTPException(422, "Choose a valid level, period and breakdown.")
    try:
        return meta_data.fetch(db, level, days, breakdown, account_id, refresh=refresh)
    except MetaError as exc:
        raise HTTPException(502, str(exc)) from exc


@router.post("/recommendations/{item_id}/status")
def set_recommendation(item_id: int, body: RecommendationStatus, db: Session = Depends(get_db)):
    if body.status not in ("open", "done", "dismissed"):
        raise HTTPException(422, "Unknown status.")
    item = db.get(Recommendation, item_id)
    if item is None:
        raise HTTPException(404, "Recommendation not found.")
    item.status = body.status
    db.commit()
    return {"ok": True}


@router.get("/creatives/text")
def creative_text_report(since: date | None = None, until: date | None = None,
                         account_id: str | None = None, db: Session = Depends(get_db)):
    """Headline, primary text, CTA and delivery. Calculated on read; nothing is stored."""
    default_since, default_until = metrics.default_range()
    until = until or default_until
    since = since or default_since
    if since > until or (until - since).days > 1100:
        raise HTTPException(422, "Choose a valid date range.")
    return creative_text.report(db, since, until, account_id)


@router.get("/assets/{asset_id}/analysis")
def asset_analysis(asset_id: int, db: Session = Depends(get_db)):
    asset = db.get(Asset, asset_id)
    if asset is None:
        raise HTTPException(404, "Creative not found.")
    record = db.get(CreativeAnalysis, asset_id)
    return {"asset_id": asset_id, "kind": asset.kind, "ref_code": asset.ref_code,
            "status": asset.analysis_status, "detail": asset.analysis_error,
            "model": record.model if record else None, "data": record.data if record else None}


@router.get("/assets/{asset_id}/file")
def asset_file(asset_id: int, db: Session = Depends(get_db)):
    asset = db.get(Asset, asset_id)
    path = storage.resolve(asset.file_path) if asset else None
    if path is None:
        raise HTTPException(404, "No file for this creative.")
    return FileResponse(path, media_type=mimetypes.guess_type(path.name)[0] or "application/octet-stream",
                        headers={
                            "X-Content-Type-Options": "nosniff",
                            "Content-Security-Policy": "default-src 'none'; style-src 'unsafe-inline'; sandbox",
                            "Cache-Control": "private, max-age=300",
                        })
