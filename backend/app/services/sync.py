"""Pull Meta data into our database."""

import logging
import threading
from datetime import date, datetime, timedelta

from sqlalchemy import delete, select, update
from sqlalchemy.orm import Session

from ..connectors.meta import MetaClient, MetaError
from ..core.settings import get_settings
from ..db import SessionLocal, upsert
from ..models import (Ad, AdAccount, AdAsset, AdSet, Asset, Campaign, DailyInsight, PeriodReach,
                      SyncRun, utcnow)
from . import config_store, folders, insights, sample_data, storage

log = logging.getLogger(__name__)

REFRESH_DAYS = 28  # conversions keep arriving after the day itself
CHUNK_DAYS = 7
MAX_BACKFILL_DAYS = 1095
STALE_AFTER = timedelta(minutes=30)
_start_lock = threading.Lock()


class SyncBusy(RuntimeError):
    pass


def make_client(db: Session) -> MetaClient:
    return MetaClient(
        config_store.get(db, "meta_access_token"),
        config_store.get(db, "meta_app_secret"),
        get_settings().meta_graph_version,
    )


def import_accounts(db: Session, remote: list[dict]) -> None:
    """Add or refresh ad accounts. New ones are selected only if named in .env or if there is just one."""
    preferred = get_settings().meta_ad_account_id
    rows = [{
        "id": a["id"], "platform": "meta", "name": (a.get("name") or a["id"])[:300],
        "currency": a.get("currency", "USD"), "timezone": a.get("timezone_name", ""),
        "selected": a["id"] == preferred or len(remote) == 1, "is_sample": False,
    } for a in remote]
    upsert(db, AdAccount, rows, ("id",), update=("name", "currency", "timezone"))
    db.commit()


# --- parsing -----------------------------------------------------------------

def _actions(items: list[dict] | None) -> dict[str, float]:
    return {i["action_type"]: float(i.get("value", 0)) for i in items or []}


def _total(items: list[dict] | None) -> int:
    return int(sum(float(i.get("value", 0)) for i in items or []))


def parse_insight(row: dict) -> dict:
    actions = _actions(row.get("actions"))
    return {
        "ad_id": row["ad_id"],
        "day": date.fromisoformat(row["date_start"]),
        "spend": float(row.get("spend", 0)),
        "impressions": int(row.get("impressions", 0)),
        "reach": int(row.get("reach", 0)),
        "clicks": int(row.get("clicks", 0)),
        "link_clicks": int(row.get("inline_link_clicks", 0)),
        "engagements": int(actions.get("post_engagement", 0)),
        "video_3s": int(actions.get("video_view", 0)),
        "thruplays": _total(row.get("video_thruplay_watched_actions")),
        "video_p25": _total(row.get("video_p25_watched_actions")),
        "video_p50": _total(row.get("video_p50_watched_actions")),
        "video_p75": _total(row.get("video_p75_watched_actions")),
        "video_p100": _total(row.get("video_p100_watched_actions")),
        "actions": actions,
        "action_values": _actions(row.get("action_values")),
    }


def describe_audience(targeting: dict | None) -> str:
    """A short, stable label so ad sets with the same audience group together."""
    if not targeting:
        return ""
    parts = []
    countries = targeting.get("geo_locations", {}).get("countries")
    if countries:
        parts.append("/".join(sorted(countries)))
    if "age_min" in targeting or "age_max" in targeting:
        parts.append(f"age {targeting.get('age_min', 18)}-{targeting.get('age_max', 65)}")
    genders = targeting.get("genders")
    if genders:
        parts.append({1: "men", 2: "women"}.get(genders[0], "all genders") if len(genders) == 1 else "all genders")
    interests = [i.get("name", "") for spec in targeting.get("flexible_spec", []) for i in spec.get("interests", [])]
    if interests:
        parts.append("interests: " + ", ".join(sorted(interests)[:4]))
    audiences = [a.get("name") or a.get("id", "") for a in targeting.get("custom_audiences", [])]
    if audiences:
        parts.append("custom: " + ", ".join(sorted(audiences)[:3]))
    return ", ".join(parts)


def creative_assets(creative: dict | None) -> list[dict]:
    """Flatten a Meta creative into assets: dynamic, carousel, video or single image."""
    if not creative:
        return []
    story = creative.get("object_story_spec") or {}
    feed = creative.get("asset_feed_spec") or {}
    video_data, link_data = story.get("video_data") or {}, story.get("link_data") or {}
    base = {
        "headline": creative.get("title") or video_data.get("title") or link_data.get("name") or "",
        "body": creative.get("body") or video_data.get("message") or link_data.get("message") or "",
        "cta": creative.get("call_to_action_type")
        or (video_data.get("call_to_action") or link_data.get("call_to_action") or {}).get("type", ""),
    }

    def asset(kind: str, external_id: str, **extra) -> dict:
        return {"kind": kind, "external_id": external_id, "thumbnail_url": "", **base, **extra}

    found = [asset("video", v["video_id"], thumbnail_url=v.get("thumbnail_url", ""))
             for v in feed.get("videos", []) if v.get("video_id")]
    found += [asset("image", i["hash"]) for i in feed.get("images", []) if i.get("hash")]
    if found:
        return found
    for card in link_data.get("child_attachments", []):
        extra = {"headline": card.get("name") or base["headline"]}
        if card.get("video_id"):
            found.append(asset("video", card["video_id"], thumbnail_url=card.get("picture", ""), **extra))
        elif card.get("image_hash"):
            found.append(asset("image", card["image_hash"], **extra))
    if found:
        return found
    video_id = creative.get("video_id") or video_data.get("video_id")
    if video_id:
        return [asset("video", video_id,
                      thumbnail_url=video_data.get("image_url") or creative.get("thumbnail_url", ""))]
    image_hash = creative.get("image_hash") or link_data.get("image_hash")
    if image_hash:
        return [asset("image", image_hash, thumbnail_url=creative.get("image_url", ""))]
    return [asset("unknown", f"creative-{creative['id']}",
                  thumbnail_url=creative.get("image_url") or creative.get("thumbnail_url", ""))]


# --- steps -------------------------------------------------------------------

def _sync_structure(db: Session, client: MetaClient, account_id: str) -> dict:
    # PostgreSQL enforces column lengths, so long platform names are trimmed.
    campaigns = [{
        "id": c["id"], "account_id": account_id, "name": c.get("name", c["id"])[:500],
        "objective": c.get("objective", ""), "status": c.get("effective_status", ""),
    } for c in client.campaigns(account_id)]
    upsert(db, Campaign, campaigns, ("id",))

    campaign_ids = {c["id"] for c in campaigns}
    adsets = [{
        "id": s["id"], "campaign_id": s["campaign_id"], "name": s.get("name", s["id"])[:500],
        "status": s.get("effective_status", ""), "optimization_goal": s.get("optimization_goal", ""),
        "audience": describe_audience(s.get("targeting")),
    } for s in client.adsets(account_id) if s.get("campaign_id") in campaign_ids]
    upsert(db, AdSet, adsets, ("id",))

    ads, per_ad = [], {}
    for item in client.ads(account_id):
        created = item.get("created_time", "")[:10]
        ads.append({
            "id": item["id"], "account_id": account_id, "campaign_id": item.get("campaign_id", ""),
            "adset_id": item.get("adset_id", ""), "name": item.get("name", item["id"])[:500],
            "status": item.get("effective_status", ""),
            "launched_on": date.fromisoformat(created) if created else None,
        })
        per_ad[item["id"]] = creative_assets(item.get("creative"))
    upsert(db, Ad, ads, ("id",))

    wanted = {a["external_id"]: a for assets in per_ad.values() for a in assets}
    upsert(db, Asset, [{
        "platform": "meta", "external_id": a["external_id"], "kind": a["kind"],
        "headline": a["headline"], "body": a["body"], "cta": a["cta"][:80],
    } for a in wanted.values()], ("platform", "external_id"), update=("kind", "headline", "body", "cta"))

    stored = {a.external_id: a for a in db.scalars(
        select(Asset).where(Asset.platform == "meta", Asset.external_id.in_(list(wanted))))}

    # Replace API links for these ads; keep links to uploaded and folder files.
    uploaded = select(Asset.id).where(Asset.source.in_(("upload", "folder")))
    has_upload = set(db.scalars(select(AdAsset.ad_id).where(AdAsset.asset_id.in_(uploaded))))
    refresh = [ad_id for ad_id in per_ad if ad_id not in has_upload]
    if refresh:
        db.execute(delete(AdAsset).where(AdAsset.ad_id.in_(refresh)))
        links = {(ad_id, stored[a["external_id"]].id) for ad_id in refresh for a in per_ad[ad_id]}
        upsert(db, AdAsset, [{"ad_id": a, "asset_id": b} for a, b in sorted(links)], ("ad_id", "asset_id"))
    db.commit()

    media_errors = _download_media(db, client, account_id, wanted, stored)
    return {"campaigns": len(campaigns), "adsets": len(adsets), "ads": len(ads),
            "assets": len(wanted), "media_missing": media_errors}


def _download_media(db: Session, client: MetaClient, account_id: str, wanted: dict, stored: dict) -> int:
    """Fetch files for assets that lack one. A failure here never fails the sync."""
    missing = [e for e, a in stored.items() if not a.file_path or a.preview_only]
    image_hashes = [e for e in missing if wanted[e]["kind"] == "image"]
    try:
        urls = client.image_urls(account_id, image_hashes) if image_hashes else {}
    except MetaError as exc:
        log.warning("Image lookup failed: %s", exc)
        urls = {}

    failures = 0
    for external_id in missing:
        asset, info = stored[external_id], wanted[external_id]
        url, preview = urls.get(external_id, ""), False
        if info["kind"] == "video":
            try:
                url = client.video(external_id).get("source", "")
            except MetaError as exc:
                log.warning("Video %s unavailable: %s", external_id, exc)
        if not url and info["thumbnail_url"]:
            if asset.file_path:  # already have the preview
                failures += 1
                continue
            url, preview = info["thumbnail_url"], True
        if not url:
            failures += 1
            continue
        try:
            path = client.download(url, storage.stem_for("meta", external_id))
        except (MetaError, OSError) as exc:
            log.warning("Download failed for %s: %s", external_id, exc)
            failures += 1
            continue
        asset.file_path, asset.preview_only = storage.relative(path), preview
        failures += preview
        db.commit()
    return failures


def _sync_insights(db: Session, client: MetaClient, account_id: str, since: date, until: date,
                   run: SyncRun) -> int:
    known = set(db.scalars(select(Ad.id).where(Ad.account_id == account_id)))
    total, start = 0, since
    while start <= until:
        end = min(start + timedelta(days=CHUNK_DAYS - 1), until)
        parsed = [parse_insight(r) for r in client.daily_ad_insights(account_id, start, end)]
        # Deleted ads still report spend. Keep them so account totals match Ads Manager.
        orphans = sorted({p["ad_id"] for p in parsed} - known)
        upsert(db, Ad, [{
            "id": ad_id, "account_id": account_id, "campaign_id": "", "adset_id": "",
            "name": f"Deleted or archived ad {ad_id}", "status": "UNKNOWN", "launched_on": None,
        } for ad_id in orphans], ("id",), update=())
        known.update(orphans)
        upsert(db, DailyInsight, parsed, ("ad_id", "day"))
        run.heartbeat_at = utcnow()
        db.commit()
        total += len(parsed)
        start = end + timedelta(days=1)
    return total


def _sync_reach(db: Session, client: MetaClient, account_id: str, until: date) -> None:
    for days in (7, 30, 90):
        since = until - timedelta(days=days - 1)
        upsert(db, PeriodReach, [{
            "account_id": account_id, "since": since, "until": until,
            "reach": client.account_reach(account_id, since, until),
        }], ("account_id", "since", "until"))
    db.commit()


# --- runs --------------------------------------------------------------------

def sync_range(db: Session, kind: str, today: date | None = None) -> tuple[date, date]:
    today = today or date.today()
    if kind == "backfill":
        days = min(max(int(config_store.get(db, "backfill_days")), 1), MAX_BACKFILL_DAYS)
    else:
        days = REFRESH_DAYS
    # Include today so a manual sync shows fresh spend; reports use complete days only.
    return today - timedelta(days=days - 1), today


def create_run(db: Session, kind: str) -> SyncRun:
    """Claim the single sync slot. Runs that stopped sending heartbeats are marked failed."""
    with _start_lock:
        db.execute(update(SyncRun).where(
            SyncRun.status == "running", SyncRun.heartbeat_at < utcnow() - STALE_AFTER
        ).values(status="failed", message="Interrupted before finishing.", finished_at=utcnow()))
        db.commit()
        if db.scalar(select(SyncRun.id).where(SyncRun.status == "running").limit(1)):
            raise SyncBusy("A sync is already running.")
        # A first sync with no data should load history, not just the refresh window.
        has_history = db.scalar(select(SyncRun.id).where(
            SyncRun.status.in_(("success", "partial"))).limit(1))
        if not has_history:
            kind = "backfill"
        since, until = sync_range(db, kind)
        run = SyncRun(kind=kind, since=since, until=until)
        db.add(run)
        db.commit()
        return run


def execute_run(run_id: int, client_factory=make_client) -> None:
    with SessionLocal() as db:
        run = db.get(SyncRun, run_id)
        counts: dict[str, dict] = {}
        errors: list[str] = []
        try:
            accounts = list(db.scalars(select(AdAccount).where(
                AdAccount.selected.is_(True), AdAccount.platform == "meta", AdAccount.is_sample.is_(False))))
            with client_factory(db) as client:
                if not accounts:
                    import_accounts(db, client.ad_accounts())
                    accounts = list(db.scalars(select(AdAccount).where(
                        AdAccount.selected.is_(True), AdAccount.is_sample.is_(False))))
                if not accounts:
                    raise MetaError("Select at least one ad account on the Config page.")
                sample_data.remove(db)  # real and sample numbers must never mix
                for account in accounts:
                    account_id, name = account.id, account.name
                    try:
                        result = _sync_structure(db, client, account_id)
                        result["insight_rows"] = _sync_insights(
                            db, client, account_id, run.since, run.until, run)
                        _sync_reach(db, client, account_id, run.until - timedelta(days=1))
                        counts[account_id] = result
                    except MetaError as exc:
                        db.rollback()
                        errors.append(f"{name}: {exc}")
            if counts:
                folders.link(db)  # new ads may carry a folder's code
                insights.refresh_alerts(db)
            if counts:
                _save_reports(db, run, client_factory)
            run.status = "success" if not errors else ("partial" if counts else "failed")
        except MetaError as exc:
            db.rollback()
            errors.append(str(exc))
            run.status = "failed"
        except Exception as exc:  # record it; the run must not stay "running"
            db.rollback()
            log.exception("Sync failed")
            errors.append(f"Unexpected error: {type(exc).__name__}. See the server log.")
            run.status = "failed"
        run.message = "\n".join(errors)
        run.counts = counts
        run.finished_at = utcnow()
        db.commit()


def _save_reports(db: Session, run: SyncRun, client_factory) -> None:
    """Keep Meta's full reports for the Dashboard and the bot. A failure never fails the sync."""
    from . import meta_data  # it imports this module

    def beat() -> None:
        run.heartbeat_at = utcnow()
        db.commit()

    try:
        failed = meta_data.collect(db, client_factory, beat)
        if failed:
            log.warning("%s Meta report(s) could not be saved", failed)
    except Exception:
        db.rollback()
        log.exception("Saving Meta reports failed")


def start_in_background(db: Session, kind: str = "manual") -> SyncRun:
    run = create_run(db, kind)
    threading.Thread(target=execute_run, args=(run.id,), daemon=True, name=f"sync-{run.id}").start()
    return run


def latest_runs(db: Session, limit: int = 5) -> list[dict]:
    def iso(value: datetime | None) -> str | None:
        return value.isoformat() + "Z" if value else None

    return [{
        "id": r.id, "kind": r.kind, "status": r.status, "message": r.message,
        "since": r.since.isoformat(), "until": r.until.isoformat(), "counts": r.counts,
        "started_at": iso(r.started_at), "finished_at": iso(r.finished_at),
    } for r in db.scalars(select(SyncRun).order_by(SyncRun.id.desc()).limit(limit))]
