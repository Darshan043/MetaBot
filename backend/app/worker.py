"""Background jobs. Run one copy:  python -m app.worker

Two jobs run side by side: transcribing videos (slow on a CPU) and the sync/report schedule.
Both re-read settings from the database, so Config changes apply without a restart.
"""

import asyncio
import logging
import os
from datetime import datetime, timedelta
from pathlib import Path

from apscheduler.schedulers.blocking import BlockingScheduler
from sqlalchemy import select

from .agent.loop import BotRunner
from .db import SessionLocal
from .models import SyncRun, utcnow
from .services import analysis, config_store, folders, reports, sync, twelvelabs_video

log = logging.getLogger("metabot.worker")
_LOCK_HANDLE = None


def acquire_worker_lock(path: Path | None = None) -> bool:
    """One live worker. The lock is released when this process exits."""
    global _LOCK_HANDLE
    target = path or Path(__file__).resolve().parents[1] / ".worker.lock"
    if not target.exists() or target.stat().st_size == 0:
        try:
            with open(target, "xb") as created:
                created.write(b"\0")
        except FileExistsError:
            pass
    handle = open(target, "r+b")
    try:
        if os.name == "nt":
            import msvcrt
            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        handle.close()
        return False
    handle.seek(0)
    handle.write(str(os.getpid()).encode().ljust(32))
    handle.flush()
    _LOCK_HANDLE = handle
    return True


def foreign_worker_pids(processes=None) -> list[int]:
    """Other live `python -m app.worker` processes. This process and its launcher are ignored."""
    rows = _worker_processes() if processes is None else processes
    me, parent = os.getpid(), os.getppid()
    found = []
    for pid, command in rows:
        if pid in {me, parent} or not command:
            continue
        if "-m app.worker" in " ".join(str(command).split()):
            found.append(int(pid))
    return found


def _worker_processes() -> list[tuple[int, str]]:
    if os.name != "nt":
        return []
    import subprocess
    script = (
        "Get-CimInstance Win32_Process -Filter \"Name = 'python.exe'\" | "
        "ForEach-Object { '{0}`t{1}' -f $_.ProcessId, $_.CommandLine }"
    )
    try:
        completed = subprocess.run(
            ["powershell", "-NoProfile", "-Command", script],
            capture_output=True, text=True, timeout=15, check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return []
    rows = []
    for line in completed.stdout.splitlines():
        pid, _, command = line.partition("\t")
        if pid.strip().isdigit():
            rows.append((int(pid.strip()), command))
    return rows


def sync_due(db, now: datetime) -> bool:
    if not config_store.get(db, "sync_enabled") or not config_store.get(db, "meta_access_token"):
        return False
    if now.hour < int(config_store.get(db, "sync_hour")):
        return False
    local_midnight = now.replace(hour=0, minute=0, second=0, microsecond=0)
    midnight_utc = utcnow() - (now - local_midnight)
    statuses = list(db.scalars(select(SyncRun.status).where(
        SyncRun.kind.in_(("daily", "backfill")), SyncRun.started_at >= midnight_utc - timedelta(seconds=5))))
    # One good scheduled sync per day, with at most three attempts.
    return not any(s in ("success", "partial", "running") for s in statuses) and len(statuses) < 3


def creatives_tick() -> None:
    """Scan, resume a stale TwelveLabs step, then read one creative."""
    with SessionLocal() as db:
        folders.scan(db)
        released = twelvelabs_video.release_stale(db)
    if released:
        log.info("Released %s stale TwelveLabs stage(s)", released)
    try:
        stage_id = twelvelabs_video.advance()
    except Exception as exc:
        log.warning("TwelveLabs stage could not be advanced: %s", type(exc).__name__)
    else:
        if stage_id is not None:
            log.info("Advanced TwelveLabs stage %s", stage_id)
    for asset_id in analysis.reconcile_waiting():
        log.info("Visual evidence is ready for creative %s", asset_id)
    for asset_id in analysis.release_due_retries():
        log.info("Retry is due for creative %s", asset_id)
    asset_id = analysis.process_next()
    if asset_id is not None:
        log.info("Analysed creative %s", asset_id)


async def write_report(item: reports.Due) -> None:
    with SessionLocal() as db:
        chat_id = reports.create(db, item)
    await BotRunner().run_turn(chat_id, item.command)


def schedule_tick() -> None:
    now = datetime.now()
    run = None
    with SessionLocal() as db:
        if sync_due(db, now):
            try:
                run = sync.create_run(db, "daily")
            except sync.SyncBusy:
                pass
    if run:
        log.info("Starting scheduled sync %s", run.id)
        sync.execute_run(run.id)

    with SessionLocal() as db:
        wanted = reports.due(db, now)
    for item in wanted:
        log.info("Writing %s", item.title)
        asyncio.run(write_report(item))


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    if foreign_worker_pids():
        log.error("Another worker process is already running. This copy will exit.")
        return
    if not acquire_worker_lock():
        log.error("Another worker is already running. This copy will exit.")
        return
    with SessionLocal() as db:
        analysis.reset_interrupted(db)
        twelvelabs_video.release_interrupted(db)
    analysis.reconcile_waiting()
    asyncio.run(BotRunner().fail_interrupted("report"))
    scheduler = BlockingScheduler()
    start = datetime.now().astimezone()
    scheduler.add_job(creatives_tick, "interval", minutes=1, next_run_time=start,
                      max_instances=1, coalesce=True)
    scheduler.add_job(schedule_tick, "interval", minutes=5, next_run_time=start,
                      max_instances=1, coalesce=True)
    log.info("Worker started")
    try:
        scheduler.start()
    except (KeyboardInterrupt, SystemExit):
        log.info("Worker stopped")


if __name__ == "__main__":
    main()
