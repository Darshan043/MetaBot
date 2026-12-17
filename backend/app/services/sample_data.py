"""Invented data for trying the UI before a Meta token works. Always flagged as sample."""

import random
from datetime import date, timedelta

from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from ..db import upsert
from ..models import (Ad, AdAccount, AdAsset, AdSet, Alert, Asset, Campaign, CreativeAnalysis,
                      DailyInsight, PeriodReach, Recommendation)
from . import insights, storage

ACCOUNT_ID = "sample_account"
DAYS = 90

# name, kind, colour, hook, style, pain point, positioning, headline, cta, ctr %, cvr %, fatigues
CREATIVES = [
    ("Customer testimonial", "video", "#2a6f97", "testimonial", "talking head", "wasted ad spend",
     "proof from peers", "“We cut reporting time in half”", "LEARN_MORE", 2.1, 7.5, False),
    ("Pain point question", "video", "#7b4b94", "question", "text on motion", "manual reporting",
     "time saver", "Still building reports by hand?", "SIGN_UP", 1.8, 9.0, False),
    ("Product walkthrough", "video", "#3c7a57", "product demo", "screen recording", "tool sprawl",
     "all in one", "See every campaign in one place", "LEARN_MORE", 1.2, 6.0, False),
    ("Bold statistic", "image", "#b5562b", "statistic", "graphic design", "wasted ad spend",
     "measurable savings", "31% of ad budget goes unnoticed", "DOWNLOAD", 1.5, 4.0, True),
    ("Founder photo", "image", "#8a6d1d", "bold statement", "photo", "lack of insight",
     "expert guidance", "Marketing clarity, without the guesswork", "CONTACT_US", 0.9, 5.0, False),
    ("Feature checklist", "image", "#4a5568", "other", "graphic design", "tool sprawl",
     "all in one", "Reports, alerts and creative insight", "SIGN_UP", 0.7, 3.5, False),
]
CAMPAIGNS = [("sample_c1", "Sample · Lead generation", "OUTCOME_LEADS"),
             ("sample_c2", "Sample · Demo requests", "OUTCOME_LEADS")]
ADSETS = [("sample_s1", "sample_c1", "Marketing managers", "IN, age 25-44, interests: marketing", 1.0),
          ("sample_s2", "sample_c1", "Business owners", "IN, age 30-55, interests: small business", 0.75),
          ("sample_s3", "sample_c2", "Website visitors", "custom: visitors 30 days", 1.25),
          ("sample_s4", "sample_c2", "Lookalike", "custom: lookalike 1%", 0.85)]


class RealDataPresent(RuntimeError):
    pass


def present(db: Session) -> bool:
    return db.get(AdAccount, ACCOUNT_ID) is not None


def _svg(title: str, colour: str, kind: str) -> str:
    badge = '<polygon points="270,150 270,210 322,180" fill="#fff"/>' if kind == "video" else ""
    return (
        '<svg xmlns="http://www.w3.org/2000/svg" width="600" height="600" viewBox="0 0 600 600">'
        f'<rect width="600" height="600" fill="{colour}"/>{badge}'
        '<g font-family="Arial, sans-serif" fill="#fff" text-anchor="middle">'
        f'<text x="300" y="320" font-size="40" font-weight="bold">{title}</text>'
        '<text x="300" y="560" font-size="26" opacity="0.8">SAMPLE CREATIVE</text></g></svg>'
    )


def load(db: Session, today: date | None = None) -> None:
    if db.scalar(select(AdAccount.id).where(AdAccount.is_sample.is_(False)).limit(1)):
        raise RealDataPresent("Real ad accounts exist, so sample data cannot be added.")
    remove(db)
    today = today or date.today()
    rng = random.Random(7)

    upsert(db, AdAccount, [{"id": ACCOUNT_ID, "platform": "meta", "name": "Sample account",
                            "currency": "INR", "timezone": "Asia/Kolkata", "selected": True,
                            "is_sample": True}], ("id",))
    upsert(db, Campaign, [{"id": i, "account_id": ACCOUNT_ID, "name": n, "objective": o,
                           "status": "ACTIVE"} for i, n, o in CAMPAIGNS], ("id",))
    upsert(db, AdSet, [{"id": i, "campaign_id": c, "name": f"Sample · {n}", "status": "ACTIVE",
                        "optimization_goal": "LEAD_GENERATION", "audience": a}
                       for i, c, n, a, _ in ADSETS], ("id",))

    assets = []
    for index, (name, kind, colour, hook, style, pain, positioning, headline, cta, *_) in enumerate(CREATIVES):
        path = storage.stem_for("sample", f"creative_{index}").with_suffix(".svg")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(_svg(name, colour, kind), encoding="utf-8")
        asset = Asset(platform="meta", external_id=f"sample_asset_{index}", kind=kind, source="sample",
                      file_path=storage.relative(path), preview_only=kind == "video",
                      headline=headline, body=f"Sample ad copy about {pain}.", cta=cta)
        db.add(asset)
        db.flush()
        db.add(CreativeAnalysis(asset_id=asset.id, model="sample", data={
            "hook_type": hook, "style": style, "pain_point": pain, "positioning": positioning,
            "summary": f"Sample analysis: {style} creative opening with a {hook}.",
        }))
        assets.append(asset)

    ads, links, rows = [], [], []
    for adset_id, campaign_id, _, _, audience_factor in ADSETS:
        for index, spec in enumerate(CREATIVES):
            name, kind, ctr, cvr, fatigues = spec[0], spec[1], spec[9], spec[10], spec[11]
            ad_id = f"sample_ad_{adset_id[-2:]}_{index}"
            ads.append({"id": ad_id, "account_id": ACCOUNT_ID, "campaign_id": campaign_id,
                        "adset_id": adset_id, "name": f"Sample · {name}", "status": "ACTIVE",
                        "launched_on": today - timedelta(days=DAYS)})
            links.append({"ad_id": ad_id, "asset_id": assets[index].id})
            for offset in range(DAYS, 0, -1):
                impressions = int(rng.uniform(350, 900))
                decay, frequency = 1.0, rng.uniform(1.05, 1.2)
                if fatigues and offset <= 10:
                    decay, frequency = 0.55, rng.uniform(1.6, 1.9)
                clicks = round(impressions * ctr / 100 * decay * audience_factor * rng.uniform(0.85, 1.15))
                link_clicks = round(clicks * 0.8)
                leads = sum(rng.random() < cvr / 100 * audience_factor for _ in range(link_clicks))
                views = round(impressions * rng.uniform(0.2, 0.35)) if kind == "video" else 0
                rows.append({
                    "ad_id": ad_id, "day": today - timedelta(days=offset),
                    "spend": round(impressions * rng.uniform(0.18, 0.24), 2),
                    "impressions": impressions, "reach": int(impressions / frequency),
                    "clicks": clicks, "link_clicks": link_clicks, "engagements": round(clicks * 1.4),
                    "video_3s": views, "thruplays": round(views * 0.3), "video_p25": round(views * 0.6),
                    "video_p50": round(views * 0.4), "video_p75": round(views * 0.27),
                    "video_p100": round(views * 0.18),
                    "actions": {"lead": leads, "link_click": link_clicks}, "action_values": {},
                })
    upsert(db, Ad, ads, ("id",))
    upsert(db, AdAsset, links, ("ad_id", "asset_id"))
    upsert(db, DailyInsight, rows, ("ad_id", "day"))
    db.commit()
    insights.refresh_alerts(db, today - timedelta(days=1))


def remove(db: Session) -> None:
    if not present(db):
        return
    sample_ads = select(Ad.id).where(Ad.account_id == ACCOUNT_ID)
    sample_campaigns = select(Campaign.id).where(Campaign.account_id == ACCOUNT_ID)
    sample_assets = select(Asset.id).where(Asset.source == "sample")
    files = [storage.resolve(p) for p in db.scalars(select(Asset.file_path).where(Asset.source == "sample"))]
    for statement in (
        delete(DailyInsight).where(DailyInsight.ad_id.in_(sample_ads)),
        delete(AdAsset).where(AdAsset.ad_id.in_(sample_ads)),
        delete(Recommendation).where(Recommendation.is_sample.is_(True)),
        delete(Alert).where(Alert.is_sample.is_(True)),
        delete(CreativeAnalysis).where(CreativeAnalysis.asset_id.in_(sample_assets)),
        delete(Asset).where(Asset.source == "sample"),
        delete(AdSet).where(AdSet.campaign_id.in_(sample_campaigns)),
        delete(Ad).where(Ad.account_id == ACCOUNT_ID),
        delete(Campaign).where(Campaign.account_id == ACCOUNT_ID),
        delete(PeriodReach).where(PeriodReach.account_id == ACCOUNT_ID),
        delete(AdAccount).where(AdAccount.id == ACCOUNT_ID),
    ):
        db.execute(statement)
    db.commit()
    for path in filter(None, files):
        path.unlink(missing_ok=True)
