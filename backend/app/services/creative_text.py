"""Creative text and CTA comparison, calculated from stored assets and delivery. Nothing is saved."""

from datetime import date
from typing import Any

from sqlalchemy.orm import Session

from ..models import Asset
from . import insights, metrics

_PERFORMANCE = ("spend", "impressions", "clicks", "ctr", "conversions", "cpl")


def _clean(value: str | None) -> str:
    return (value or "").strip()


def describe_asset(asset: Asset) -> dict[str, Any]:
    """Headline, primary text and CTA as stored, plus whether each is missing or a question."""
    headline, body, cta = _clean(asset.headline), _clean(asset.body), _clean(asset.cta)
    missing = [name for name, text in (("headline", headline), ("primary_text", body), ("cta", cta)) if not text]
    return {
        "asset_id": asset.id,
        "kind": asset.kind,
        "has_file": bool(asset.file_path),
        "preview_only": bool(asset.preview_only),
        "headline": {"present": bool(headline), "characters": len(headline), "question": "?" in headline},
        "primary_text": {"present": bool(body), "characters": len(body), "question": "?" in body},
        "cta": {"present": bool(cta), "type": cta or None},
        "missing": missing,
    }


def _performance(group: dict) -> dict[str, Any]:
    return {name: group[name] for name in _PERFORMANCE}


def _ads(db: Session, rows: list) -> list[dict[str, Any]]:
    """One entry per ad. Several assets keep the ad's numbers together and list each asset's text."""
    by_ad: dict[str, list] = {}
    for row in rows:
        by_ad.setdefault(row.ad.id, []).append(row)
    entries = []
    for ad_id, ad_rows in by_ad.items():
        [group] = metrics.aggregate(db, ad_rows, "ad")
        assets = sorted(ad_rows[0].assets, key=lambda asset: asset.id)
        entries.append({
            "ad_id": ad_id,
            "ad_name": ad_rows[0].ad.name,
            "currency": group["currency"],
            # One asset can carry the ad's numbers. Several cannot be split honestly.
            "attribution": "asset" if len(assets) == 1 else "ad",
            "performance": _performance(group),
            "assets": [describe_asset(asset) for asset in assets],
        })
    return sorted(entries, key=lambda entry: (entry["ad_name"], entry["ad_id"]))


def _cta_row(db: Session, group: dict) -> dict[str, Any]:
    return {
        "currency": group["currency"],
        "cta": group["label"],
        "ad_count": group["ad_count"],
        **_performance(group),
        "comparable": {
            "ctr": insights.meets_minimum(db, group, "ctr"),
            "cpl": insights.meets_minimum(db, group, "cpl"),
        },
    }


def cta_comparison(db: Session, rows: list) -> dict[str, Any]:
    """CTA types from metrics.aggregate. Currencies stay apart. Thin groups stay out of the ranks."""
    groups = metrics.aggregate(db, rows, "cta")
    return {
        "groups": [_cta_row(db, group) for group in groups],
        "ranked_ctr": insights.rank(db, groups, "ctr"),
        "ranked_cpl": insights.rank(db, groups, "cpl"),
    }


def report(db: Session, since: date, until: date, account_id: str | None = None) -> dict[str, Any]:
    """Text, ad-level delivery, and CTA comparison for the selected accounts in one period."""
    rows = metrics.load_rows(db, since, until, account_id=account_id)
    return {
        "since": since.isoformat(),
        "until": until.isoformat(),
        "ads": _ads(db, rows),
        "cta": cta_comparison(db, rows),
    }
