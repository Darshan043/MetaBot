"""Creative text, safe ad attribution, and CTA comparison. Calculated, never stored."""

from datetime import date, timedelta

from fastapi.testclient import TestClient

from app.main import app
from app.models import Ad, AdAccount, AdAsset, Asset, DailyInsight
from app.services import creative_text

DAY = date.today() - timedelta(days=1)
RATES = {"spend", "impressions", "clicks", "ctr", "conversions", "cpl"}


def add_account(db, account_id="act_in", currency="INR"):
    db.add(AdAccount(id=account_id, platform="meta", name=account_id, currency=currency, selected=True))
    db.flush()


def add_ad(db, ad_id, account_id, name, assets, spend, impressions, clicks, leads):
    db.add(Ad(id=ad_id, account_id=account_id, campaign_id="c", adset_id="s", name=name, status="ACTIVE"))
    db.flush()
    for index, spec in enumerate(assets):
        asset = Asset(platform="meta", external_id=f"{ad_id}-{index}", kind=spec.get("kind", "image"),
                      headline=spec.get("headline", ""), body=spec.get("body", ""), cta=spec.get("cta", ""),
                      file_path=spec.get("file_path", ""), preview_only=spec.get("preview_only", False))
        db.add(asset)
        db.flush()
        db.add(AdAsset(ad_id=ad_id, asset_id=asset.id))
    db.add(DailyInsight(ad_id=ad_id, day=DAY, spend=spend, impressions=impressions, clicks=clicks,
                        link_clicks=clicks, actions={"lead": leads}))
    db.commit()


def opened(db):
    return creative_text.report(db, DAY, DAY)


def test_headline_and_primary_text_analysis(db):
    add_account(db)
    add_ad(db, "ad1", "act_in", "Offer", [{
        "headline": "Ready?", "body": "This is the offer.", "cta": "LEARN_MORE", "file_path": "a.jpg",
    }], spend=80, impressions=4000, clicks=80, leads=16)
    [ad] = opened(db)["ads"]
    text = ad["assets"][0]
    assert text["headline"] == {"present": True, "characters": 6, "question": True}
    assert text["primary_text"] == {"present": True, "characters": 18, "question": False}
    assert text["missing"] == []


def test_missing_creative_text(db):
    add_account(db)
    add_ad(db, "ad1", "act_in", "Blank", [{"headline": "  ", "body": "", "cta": ""}],
           spend=80, impressions=4000, clicks=80, leads=16)
    text = opened(db)["ads"][0]["assets"][0]
    assert text["headline"]["present"] is False and text["headline"]["characters"] == 0
    assert text["primary_text"]["present"] is False and text["primary_text"]["question"] is False
    assert text["cta"] == {"present": False, "type": None}
    assert text["missing"] == ["headline", "primary_text", "cta"]


def test_cta_classification(db):
    add_account(db)
    add_ad(db, "ad1", "act_in", "Offer", [{"headline": "Hello", "body": "More?", "cta": " LEARN_MORE "}],
           spend=80, impressions=4000, clicks=80, leads=16)
    text = opened(db)["ads"][0]["assets"][0]
    assert text["cta"] == {"present": True, "type": "LEARN_MORE"}
    assert text["primary_text"]["question"] is True
    assert "cta" not in text["missing"]


def test_single_asset_performance(db):
    add_account(db)
    add_ad(db, "ad1", "act_in", "Offer", [{"headline": "Hello", "body": "Body", "cta": "LEARN_MORE"}],
           spend=80, impressions=4000, clicks=80, leads=16)
    [ad] = opened(db)["ads"]
    assert ad["attribution"] == "asset"
    assert ad["performance"] == {
        "spend": 80.0, "impressions": 4000, "clicks": 80, "ctr": 2.0, "conversions": 16.0, "cpl": 5.0,
    }
    assert RATES.isdisjoint(ad["assets"][0])


def test_multi_asset_metrics_stay_on_the_ad(db):
    add_account(db)
    add_ad(db, "ad1", "act_in", "Carousel", [
        {"headline": "One?", "body": "First", "cta": "LEARN_MORE"},
        {"headline": "Two", "body": "Second?", "cta": "SIGN_UP"},
    ], spend=150, impressions=5000, clicks=100, leads=20)
    [ad] = opened(db)["ads"]
    assert ad["attribution"] == "ad"
    assert ad["performance"]["spend"] == 150.0 and ad["performance"]["conversions"] == 20.0
    assert len(ad["assets"]) == 2
    assert all(RATES.isdisjoint(asset) for asset in ad["assets"])
    assert [asset["headline"]["question"] for asset in ad["assets"]] == [True, False]
    [group] = opened(db)["cta"]["groups"]
    assert group["cta"] == "Multiple assets" and group["spend"] == 150.0 and group["ad_count"] == 1


def test_cta_performance_groups_ads_and_keeps_currencies_separate(db):
    add_account(db, "act_in", "INR")
    add_account(db, "act_us", "USD")
    add_ad(db, "in1", "act_in", "One", [{"headline": "A", "body": "A", "cta": "LEARN_MORE"}],
           spend=100, impressions=2000, clicks=40, leads=10)
    add_ad(db, "in2", "act_in", "Two", [{"headline": "B", "body": "B", "cta": "LEARN_MORE"}],
           spend=50, impressions=2000, clicks=20, leads=10)
    add_ad(db, "us1", "act_us", "Three", [{"headline": "C", "body": "C", "cta": "LEARN_MORE"}],
           spend=7, impressions=2000, clicks=20, leads=10)
    groups = {(g["currency"], g["cta"]): g for g in opened(db)["cta"]["groups"]}
    assert set(groups) == {("INR", "LEARN_MORE"), ("USD", "LEARN_MORE")}
    assert groups["INR", "LEARN_MORE"]["ad_count"] == 2
    assert groups["INR", "LEARN_MORE"]["spend"] == 150.0
    assert groups["USD", "LEARN_MORE"]["spend"] == 7.0
    assert groups["INR", "LEARN_MORE"]["impressions"] == 4000
    assert groups["USD", "LEARN_MORE"]["impressions"] == 2000


def test_thin_cta_groups_stay_out_of_the_ranking(db):
    add_account(db)
    add_ad(db, "thick", "act_in", "Thick", [{"headline": "A", "body": "A", "cta": "LEARN_MORE"}],
           spend=200, impressions=5000, clicks=100, leads=20)
    add_ad(db, "mid", "act_in", "Mid", [{"headline": "B", "body": "B", "cta": "GET_QUOTE"}],
           spend=90, impressions=2000, clicks=20, leads=3)
    add_ad(db, "thin", "act_in", "Thin", [{"headline": "C", "body": "C", "cta": "SIGN_UP"}],
           spend=10, impressions=100, clicks=10, leads=1)
    result = opened(db)
    flags = {g["cta"]: g["comparable"] for g in result["cta"]["groups"]}
    assert flags["LEARN_MORE"] == {"ctr": True, "cpl": True}
    assert flags["GET_QUOTE"] == {"ctr": True, "cpl": False}
    assert flags["SIGN_UP"] == {"ctr": False, "cpl": False}
    assert result["cta"]["ranked_ctr"]["excluded_low_data"] == 1
    assert result["cta"]["ranked_cpl"]["excluded_low_data"] == 2
    ctr_top = [g["label"] for block in result["cta"]["ranked_ctr"]["rankings"] for g in block["top"]]
    cpl_top = [g["label"] for block in result["cta"]["ranked_cpl"]["rankings"] for g in block["top"]]
    assert "SIGN_UP" not in ctr_top and cpl_top == ["LEARN_MORE"]


def test_creative_text_endpoint(db):
    add_account(db)
    add_ad(db, "ad1", "act_in", "Offer", [{"headline": "Ready?", "body": "Details.", "cta": "LEARN_MORE"}],
           spend=80, impressions=4000, clicks=80, leads=16)
    with TestClient(app) as client:
        assert client.get("/api/creatives/text").status_code == 401
        assert client.post("/api/auth/login", json={"password": "test-password"}).status_code == 200
        refused = client.get("/api/creatives/text", params={"since": "2026-12-10", "until": "2026-12-01"})
        assert refused.status_code == 422
        response = client.get("/api/creatives/text", params={"since": DAY.isoformat(), "until": DAY.isoformat()})
    assert response.status_code == 200
    body = response.json()
    assert set(body) == {"since", "until", "ads", "cta"}
    assert body["ads"][0]["attribution"] == "asset"
    assert body["ads"][0]["assets"][0]["headline"]["question"] is True
    assert body["cta"]["groups"][0]["cta"] == "LEARN_MORE"
    assert body["cta"]["groups"][0]["ad_count"] == 1
