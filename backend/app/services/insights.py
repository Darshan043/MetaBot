"""Deterministic rankings, fatigue detection and budget suggestions."""

from datetime import date, timedelta
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from ..models import Alert, AdAccount
from . import config_store, metrics

LOWER_IS_BETTER = {"cpc", "cpm", "cpl"}
RANK_METRICS = ("ctr", "link_ctr", "cpc", "cpm", "cvr", "cpl", "roas", "hook_rate", "hold_rate", "conversions", "spend")
CONVERSION_METRICS = {"cpl", "cvr", "roas"}
FATIGUE_WINDOW = 7
BASELINE_DAYS = 21


def meets_minimum(db: Session, group: dict, metric: str) -> bool:
    if group["impressions"] < config_store.get(db, "min_impressions"):
        return False
    if metric in CONVERSION_METRICS:
        return group["conversions"] >= config_store.get(db, "min_conversions")
    return True


def rank(db: Session, groups: list[dict], metric: str, limit: int = 5) -> dict[str, Any]:
    """Best and worst groups for a metric, ignoring ones with too little data. Ranked per currency."""
    if metric not in RANK_METRICS:
        raise ValueError(f"Unknown metric: {metric}")
    eligible = [g for g in groups if g[metric] is not None and meets_minimum(db, g, metric)]
    by_currency: dict[str, list[dict]] = {}
    for group in eligible:
        by_currency.setdefault(group["currency"], []).append(group)

    rankings = []
    for currency, items in by_currency.items():
        items.sort(key=lambda g: g[metric], reverse=metric not in LOWER_IS_BETTER)
        top = items[:limit]
        # Never list the same creative as both best and worst.
        bottom = items[len(top):][::-1][:limit]
        rankings.append({"currency": currency, "top": top, "bottom": bottom})
    return {
        "metric": metric,
        "rankings": rankings,
        "eligible": len(eligible),
        "excluded_low_data": len(groups) - len(eligible),
        "minimums": {
            "impressions": config_store.get(db, "min_impressions"),
            "conversions": config_store.get(db, "min_conversions") if metric in CONVERSION_METRICS else None,
        },
    }


def detect_fatigue(db: Session, until: date | None = None, account_id: str | None = None) -> list[dict]:
    """CTR in the last 7 days is well below the previous 21 days while daily frequency rose."""
    until = until or date.today() - timedelta(days=1)
    recent_since = until - timedelta(days=FATIGUE_WINDOW - 1)
    base_since = recent_since - timedelta(days=BASELINE_DAYS)
    rows = metrics.load_rows(db, base_since, until, account_id=account_id)
    threshold = config_store.get(db, "fatigue_ctr_drop_pct")
    minimum = config_store.get(db, "min_impressions")

    def split(recent: bool) -> list[metrics.Row]:
        return [r for r in rows if (r.insight.day >= recent_since) is recent]

    def frequency(window: list[metrics.Row]) -> dict[str, float]:
        sums: dict[str, list[int]] = {}
        for row in window:
            key = metrics.group_key(row, "creative")[0]
            pair = sums.setdefault(key, [0, 0])
            pair[0] += row.insight.impressions
            pair[1] += row.insight.reach
        # Average single-day frequency: daily reach cannot be summed into period reach.
        return {k: i / r for k, (i, r) in sums.items() if r}

    recent_rows, base_rows = split(True), split(False)
    recent = {(g["key"], g["currency"]): g for g in metrics.aggregate(db, recent_rows, "creative")}
    baseline = {(g["key"], g["currency"]): g for g in metrics.aggregate(db, base_rows, "creative")}
    recent_freq, base_freq = frequency(recent_rows), frequency(base_rows)

    findings = []
    for key, now in recent.items():
        before = baseline.get(key)
        if not before or now["impressions"] < minimum or before["impressions"] < minimum:
            continue
        if not before["ctr"] or now["ctr"] is None:
            continue
        drop = (before["ctr"] - now["ctr"]) / before["ctr"] * 100
        freq_now, freq_before = recent_freq.get(key[0]), base_freq.get(key[0])
        if drop < threshold or freq_now is None or freq_before is None or freq_now <= freq_before:
            continue
        findings.append({
            "key": key[0], "label": now["label"], "asset_id": now.get("asset_id"),
            "currency": now["currency"],
            "ctr_recent": now["ctr"], "ctr_baseline": before["ctr"], "ctr_drop_pct": round(drop, 1),
            "frequency_recent": round(freq_now, 2), "frequency_baseline": round(freq_before, 2),
            "impressions_recent": now["impressions"], "impressions_baseline": before["impressions"],
            "recent_window": [recent_since.isoformat(), until.isoformat()],
            "baseline_window": [base_since.isoformat(), (recent_since - timedelta(days=1)).isoformat()],
        })
    return sorted(findings, key=lambda f: f["ctr_drop_pct"], reverse=True)


def refresh_alerts(db: Session, until: date | None = None) -> int:
    """Raise at most one fatigue alert per creative per calendar week."""
    sample = bool(db.scalar(select(AdAccount.id).where(AdAccount.is_sample.is_(True)).limit(1)))
    created = 0
    for finding in detect_fatigue(db, until):
        year, week, _ = date.fromisoformat(finding["recent_window"][1]).isocalendar()
        key = f"fatigue:{finding['key']}:{year}-{week}"
        if db.scalar(select(Alert.id).where(Alert.dedupe_key == key)):
            continue
        db.add(Alert(
            kind="fatigue", dedupe_key=key, is_sample=sample,
            title=f"Creative fatigue: {finding['label']}"[:300],
            detail=(
                f"CTR fell {finding['ctr_drop_pct']}% (from {finding['ctr_baseline']}% to "
                f"{finding['ctr_recent']}%) in the week to {finding['recent_window'][1]}, while average "
                f"daily frequency rose from {finding['frequency_baseline']} to {finding['frequency_recent']}. "
                "Consider testing a new hook or visual."
            ),
        ))
        created += 1
    db.commit()
    return created


def budget_suggestions(db: Session, since: date, until: date, account_id: str | None = None) -> dict:
    """Compare ad sets inside each campaign on cost per conversion. Suggestions only."""
    rows = metrics.load_rows(db, since, until, account_id=account_id)
    by_campaign: dict[str, list[metrics.Row]] = {}
    for row in rows:
        by_campaign.setdefault(row.ad.campaign_id, []).append(row)

    suggestions, skipped = [], 0
    minimum = config_store.get(db, "min_conversions")
    for campaign_rows in by_campaign.values():
        adsets = [g for g in metrics.aggregate(db, campaign_rows, "adset")
                  if g["conversions"] >= minimum and g["cpl"]]
        if len(adsets) < 2:
            skipped += 1
            continue
        adsets.sort(key=lambda g: g["cpl"])
        best, worst = adsets[0], adsets[-1]
        gap = (worst["cpl"] - best["cpl"]) / worst["cpl"] * 100
        if gap < 20:
            continue
        campaign = campaign_rows[0].campaign
        suggestions.append({
            "campaign": campaign.name if campaign else campaign_rows[0].ad.campaign_id,
            "currency": best["currency"],
            "shift_from": {k: worst[k] for k in ("label", "spend", "conversions", "cpl")},
            "shift_to": {k: best[k] for k in ("label", "spend", "conversions", "cpl")},
            "cpl_gap_pct": round(gap, 1),
            "suggested_test_amount": round(worst["spend"] * 0.2, 2),
        })
    return {
        "since": since.isoformat(), "until": until.isoformat(),
        "suggestions": sorted(suggestions, key=lambda s: s["cpl_gap_pct"], reverse=True),
        "campaigns_without_enough_data": skipped,
        "caveat": (
            "Based on past cost per conversion. Results may not scale with more budget: test a "
            "partial shift (the suggested amount is 20% of the weaker ad set's spend) and re-check. "
            "If a campaign uses campaign-level budgets, the platform already allocates between ad sets."
        ),
    }
