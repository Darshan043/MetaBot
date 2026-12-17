from datetime import date, timedelta

from app.models import Ad, AdAccount, AdAsset, Asset, DailyInsight
from app.services import config_store, insights, metrics

DAY = date.today() - timedelta(days=1)


def add_account(db, account_id="act_1", currency="INR"):
    db.add(AdAccount(id=account_id, platform="meta", name=account_id, currency=currency, selected=True))
    db.flush()


def add_ad(db, ad_id, account_id="act_1", assets=1, day=DAY, **values):
    db.add(Ad(id=ad_id, account_id=account_id, campaign_id="c", adset_id="s", name=ad_id))
    db.flush()
    for index in range(assets):
        asset = Asset(platform="meta", external_id=f"{ad_id}-{index}", kind="image")
        db.add(asset)
        db.flush()
        db.add(AdAsset(ad_id=ad_id, asset_id=asset.id))
    db.add(DailyInsight(ad_id=ad_id, day=day, **values))
    db.commit()


def test_derived_metrics_and_changeable_conversion_definition(db):
    add_account(db)
    add_ad(db, "a", spend=100, impressions=2000, clicks=50, link_clicks=40, video_3s=500, thruplays=100,
           actions={"lead": 4, "purchase": 1}, action_values={"omni_purchase": 250})
    [total] = metrics.aggregate(db, metrics.load_rows(db, DAY, DAY))
    assert (total["ctr"], total["cpc"], total["cpm"]) == (2.5, 2.0, 50.0)
    assert (total["conversions"], total["cpl"], total["cvr"], total["roas"]) == (4, 25.0, 10.0, 2.5)
    assert (total["hook_rate"], total["hold_rate"]) == (25.0, 20.0)

    config_store.put(db, "conversion_action_types", ["purchase"])
    db.commit()
    [total] = metrics.aggregate(db, metrics.load_rows(db, DAY, DAY))
    assert (total["conversions"], total["cpl"]) == (1, 100.0)


def test_zero_denominators_give_none(db):
    add_account(db)
    add_ad(db, "a", spend=10)
    [total] = metrics.aggregate(db, metrics.load_rows(db, DAY, DAY))
    assert total["ctr"] is None and total["cpl"] is None and total["roas"] is None


def test_currencies_are_never_added_together(db):
    add_account(db, "act_1", "INR")
    add_account(db, "act_2", "USD")
    add_ad(db, "a", "act_1", spend=100)
    add_ad(db, "b", "act_2", spend=5)
    totals = metrics.aggregate(db, metrics.load_rows(db, DAY, DAY))
    assert {(t["currency"], t["spend"]) for t in totals} == {("INR", 100), ("USD", 5)}


def test_ad_with_several_assets_is_not_attributed_to_each(db):
    add_account(db)
    add_ad(db, "multi", assets=2, spend=100, impressions=1000)
    [group] = metrics.aggregate(db, metrics.load_rows(db, DAY, DAY), "creative")
    assert group["spend"] == 100 and "asset_id" not in group and "multiple assets" in group["label"]


def test_unselected_accounts_are_excluded(db):
    add_account(db)
    add_ad(db, "a", spend=100)
    db.get(AdAccount, "act_1").selected = False
    db.commit()
    assert metrics.load_rows(db, DAY, DAY) == []


def test_ranking_ignores_low_data_and_never_repeats(db):
    add_account(db)
    add_ad(db, "good", impressions=5000, clicks=200)
    add_ad(db, "poor", impressions=5000, clicks=20)
    add_ad(db, "tiny", impressions=10, clicks=9)
    groups = metrics.aggregate(db, metrics.load_rows(db, DAY, DAY), "creative")
    result = insights.rank(db, groups, "ctr", limit=5)
    [ranking] = result["rankings"]
    assert [g["ctr"] for g in ranking["top"]] == [4.0, 0.4]
    assert ranking["bottom"] == [] and result["excluded_low_data"] == 1
    [ranking] = insights.rank(db, groups, "ctr", limit=1)["rankings"]
    assert ranking["top"][0]["ctr"] == 4.0 and ranking["bottom"][0]["ctr"] == 0.4


def test_previous_range_has_same_length():
    assert metrics.previous_range(date(2026, 3, 8), date(2026, 3, 14)) == (date(2026, 3, 1), date(2026, 3, 7))


def test_sample_data_shows_the_planted_fatigue(sample):
    findings = insights.detect_fatigue(sample)
    assert findings and all("31% of ad budget" in f["label"] for f in findings)
    assert findings[0]["ctr_drop_pct"] >= 20


def test_budget_suggestions_stay_inside_a_campaign(sample):
    result = insights.budget_suggestions(sample, *metrics.default_range())
    assert result["suggestions"]
    for item in result["suggestions"]:
        assert item["shift_to"]["cpl"] < item["shift_from"]["cpl"]


def test_alerts_are_not_duplicated(sample):
    assert insights.refresh_alerts(sample) == 0
