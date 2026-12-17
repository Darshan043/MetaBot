"""Everything Meta reports for the selected accounts, fetched live and shown as Meta returns it.

Reach, frequency and unique counts cannot be added up from daily rows, so Meta is asked for the
whole period. Only GET requests are made. Every report is saved, and read back from the database
until the next day or until a refresh is asked for.
"""

import time
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from ..connectors.meta import MetaError
from ..db import upsert
from ..models import AdAccount, MetaSnapshot, utcnow
from . import metrics, sync

LEVELS = ("account", "campaign", "adset", "ad")
BREAKDOWNS = {
    "none": "", "age_gender": "age,gender", "placement": "publisher_platform,platform_position",
    "device": "impression_device", "country": "country", "region": "region", "day": "",
}
MAX_ROWS = 5000
# Saved after every sync, so the Dashboard and the bot can answer without waiting for Meta.
SYNC_PERIODS = (7, 30)
SYNC_REPORTS = (("account", "none"), ("account", "age_gender"), ("account", "placement"), ("account", "device"),
                ("account", "region"), ("campaign", "none"), ("ad", "none"))

CORE = (
    "spend", "impressions", "reach", "frequency", "clicks", "ctr", "cpc", "cpm", "inline_link_clicks",
    "actions", "cost_per_action_type",
)
MORE = (
    "unique_clicks", "unique_ctr", "cpp", "cost_per_unique_click", "inline_link_click_ctr",
    "cost_per_inline_link_click", "unique_inline_link_clicks", "unique_inline_link_click_ctr",
    "cost_per_unique_inline_link_click", "inline_post_engagement", "cost_per_inline_post_engagement",
    "outbound_clicks", "outbound_clicks_ctr", "cost_per_outbound_click", "unique_outbound_clicks",
    "website_ctr", "social_spend", "action_values", "unique_actions", "cost_per_unique_action_type",
    "conversions", "cost_per_conversion", "purchase_roas", "website_purchase_roas",
    "video_play_actions", "video_thruplay_watched_actions", "cost_per_thruplay",
    "video_30_sec_watched_actions", "video_avg_time_watched_actions", "video_p25_watched_actions",
    "video_p50_watched_actions", "video_p75_watched_actions", "video_p95_watched_actions",
    "video_p100_watched_actions", "objective", "optimization_goal", "buying_type", "attribution_setting",
)
RANKINGS = ("quality_ranking", "engagement_rate_ranking", "conversion_rate_ranking")
# Delivery settings, which live on the objects themselves rather than in the report.
SETTINGS = {
    "campaign": ("campaigns", "effective_status,objective,buying_type,bid_strategy,daily_budget,"
                              "lifetime_budget,budget_remaining,start_time,stop_time,created_time"),
    "adset": ("adsets", "effective_status,optimization_goal,billing_event,bid_strategy,bid_amount,daily_budget,"
                        "lifetime_budget,budget_remaining,start_time,end_time,created_time"),
    "ad": ("ads", "effective_status,created_time,updated_time,preview_shareable_link"),
}
MONEY_SETTINGS = ("daily_budget", "lifetime_budget", "budget_remaining", "bid_amount")
NO_MINOR_UNIT = {"CLP", "COP", "CRC", "HUF", "ISK", "IDR", "JPY", "KRW", "PYG", "TWD", "VND"}


def names(level: str) -> list[str]:
    columns = ["account_name"]
    for part in ("campaign", "adset", "ad")[:LEVELS.index(level)]:
        columns += [f"{part}_name", f"{part}_id"]
    return columns


def flatten(row: dict) -> dict[str, Any]:
    """Meta nests counts as lists of {action_type, value}; give each its own column."""
    flat: dict[str, Any] = {}
    for key, value in row.items():
        if isinstance(value, list):
            for item in value:
                if not isinstance(item, dict) or "value" not in item:
                    continue
                kind = item.get("action_type", "")
                single = len(value) == 1 and (kind in ("video_view", "outbound_click") and key != "actions"
                                              and not key.startswith(("cost_per_action", "unique_actions")))
                flat[key if single or not kind else f"{key}:{kind}"] = _number(item["value"])
        elif not isinstance(value, dict):
            flat[key] = value if key.endswith(("_id", "_name")) else _number(value)
    return flat


def _number(value: Any) -> Any:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return value
    return int(number) if number.is_integer() else round(number, 4)


def _report(client, account_id: str, level: str, days: int, breakdown: str) -> tuple[list[dict], bool]:
    """Return rows, and whether Meta accepted only the basic columns."""
    params: dict[str, Any] = {"level": level, "limit": "500", "use_unified_attribution_setting": "true"}
    if days:
        since, until = metrics.default_range(days)
        params["time_range"] = {"since": since.isoformat(), "until": until.isoformat()}
    else:
        params["date_preset"] = "maximum"
    if BREAKDOWNS[breakdown]:
        params["breakdowns"] = BREAKDOWNS[breakdown]
    if breakdown == "day":
        params["time_increment"] = "1"
    wanted = [*names(level), *CORE, *MORE, *(RANKINGS if level == "ad" else ())]

    def fetch(fields: list[str]) -> list[dict]:
        rows = []
        for row in client.paginate(f"{account_id}/insights", fields=",".join(fields), **params):
            rows.append(row)
            if len(rows) > MAX_ROWS:
                break
        return rows

    try:
        return fetch(wanted), False
    except MetaError as exc:
        if exc.code != 100:  # 100: this combination of columns and breakdown is not allowed
            raise
        return fetch([*names(level), *CORE]), True


def _settings(client, account: AdAccount, level: str) -> dict[str, dict]:
    if level not in SETTINGS:
        return {}
    edge, fields = SETTINGS[level]
    found = {}
    for item in client.paginate(f"{account.id}/{edge}", fields=f"id,{fields}", limit="200"):
        values = {}
        for key, value in item.items():
            if key == "id":
                continue
            if key in MONEY_SETTINGS:
                amount = _number(value)
                if not amount:
                    continue
                value = amount if account.currency in NO_MINOR_UNIT else round(amount / 100, 2)
            values[key] = value
        found[item["id"]] = values
    return found


def _quick_client(db: Session):
    client = sync.make_client(db)
    client._sleep = lambda seconds: time.sleep(min(seconds, 3))  # someone is waiting on the page
    return client


def accounts_for(db: Session, account_id: str | None = None) -> list[AdAccount]:
    return [a for a in db.scalars(select(AdAccount).where(
        AdAccount.selected.is_(True), AdAccount.platform == "meta", AdAccount.is_sample.is_(False))
        .order_by(AdAccount.name)) if not account_id or a.id == account_id]


def latest(db: Session, account_id: str, level: str, breakdown: str, days: int) -> MetaSnapshot | None:
    return db.scalar(select(MetaSnapshot).where(
        MetaSnapshot.account_id == account_id, MetaSnapshot.level == level,
        MetaSnapshot.breakdown == breakdown, MetaSnapshot.days == days)
        .order_by(MetaSnapshot.until.desc()).limit(1))


def _live(client, account: AdAccount, level: str, days: int, breakdown: str) -> dict:
    report, basic = _report(client, account.id, level, days, breakdown)
    notes = [f"{account.name}: Meta allows only the basic columns for this combination."] if basic else []
    try:
        settings = _settings(client, account, level)
    except MetaError as exc:
        settings = {}
        notes.append(f"{account.name}: delivery settings unavailable ({exc}).")
    rows = []
    for raw in report[:MAX_ROWS]:
        row = flatten(raw)
        row.update(settings.get(row.get(f"{level}_id", ""), {}))
        row["currency"] = account.currency
        rows.append(row)
    if len(report) > MAX_ROWS:
        notes.append(f"{account.name}: only the first {MAX_ROWS:,} rows are kept. Choose a shorter period.")
    return {"rows": rows, "notes": notes}


def fetch(db: Session, level: str, days: int, breakdown: str, account_id: str | None = None,
          client_factory=_quick_client, refresh: bool = False) -> dict:
    accounts = accounts_for(db, account_id)
    if not accounts:
        raise MetaError("No connected Meta ad account is selected. Connect one on the Config page.")
    until = metrics.default_range(days or 1)[1]
    rows: list[dict] = []
    notes: list[str] = []
    errors: list[str] = []
    fetched: list = []
    client = None
    try:
        for account in accounts:
            saved = latest(db, account.id, level, breakdown, days)
            if saved and saved.until == until and not refresh:
                data, when = saved.data, saved.fetched_at
            else:
                try:
                    client = client or client_factory(db)
                    data, when = _live(client, account, level, days, breakdown), utcnow()
                    upsert(db, MetaSnapshot, [{
                        "account_id": account.id, "level": level, "breakdown": breakdown, "days": days,
                        "until": until, "data": data, "fetched_at": when,
                    }], ("account_id", "level", "breakdown", "days", "until"))
                    db.commit()
                except MetaError as exc:
                    if not saved:
                        errors.append(f"{account.name}: {exc}")
                        continue
                    data, when = saved.data, saved.fetched_at
                    notes.append(f"{account.name}: Meta could not be asked, so this is the report saved for "
                                 f"the period ending {saved.until.isoformat()}. {exc}")
            rows += data["rows"]
            notes += data["notes"]
            fetched.append(when)
    finally:
        if client is not None:
            client.__exit__(None, None, None)
    if errors and not fetched:
        raise MetaError(" ".join(errors))
    columns: dict[str, None] = {}
    for row in rows:
        columns.update(dict.fromkeys(row))
    return {"columns": list(columns), "rows": rows, "notes": notes + errors,
            "fetched_at": min(fetched).isoformat() + "Z" if fetched else None}


def collect(db: Session, client_factory=_quick_client, progress=lambda: None) -> int:
    """Fetch and save the standard reports. Returns how many could not be fetched."""
    failed = 0
    for days in SYNC_PERIODS:
        for level, breakdown in SYNC_REPORTS:
            try:
                fetch(db, level, days, breakdown, client_factory=client_factory, refresh=True)
            except MetaError:
                db.rollback()
                failed += 1
            progress()
    return failed
