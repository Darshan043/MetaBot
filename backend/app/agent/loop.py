"""One background turn per chat, relayed to any open browser.

Commands run directly; every other message goes to the app's own answer engine.
"""

import asyncio
import logging
import re
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass, field

from sqlalchemy import select

from ..db import SessionLocal
from ..models import ChatMessage, ChatSession, utcnow
from ..services import ad_report, answers, creative_answers, folders, reports, sample_data, sync, video_chat

log = logging.getLogger(__name__)

TURN_TIMEOUT = 600

_REPORT = re.compile(r"^\s*(?:(?:ad\s+)?report|analy[sz]e)(?:\s+(?:for|on|of))?\s+(.+?)\s*$", re.IGNORECASE)
_ASSET_MENTION = re.compile(r"\basset(?:\s+[A-Za-z]+){0,4}\s+\d{2,6}\b", re.IGNORECASE)
_VIDEO_DETAIL = re.compile(
    r"\b(transcript|observation|weakness|speech|timestamp|improvement|analysis|hook)\b",
    re.IGNORECASE,
)


def _report_reference(text: str) -> str | None:
    """A short ad or folder command. A detailed video question is not a folder search."""
    match = _REPORT.match(" ".join(text.split()))
    if match is None or _detailed_video_request(text):
        return None
    return match.group(1).strip()


def _detailed_video_request(text: str) -> bool:
    if _ASSET_MENTION.search(text):
        return True
    return bool(_VIDEO_DETAIL.search(text) and (re.search(r"[.?!]", text) or len(text.split()) > 12))


_PERIOD = re.compile(r"^\s*(daily|weekly|monthly)\s+report\s*$", re.IGNORECASE)
_SCAN = re.compile(r"^\s*scan(?:\s+(?:the\s+)?folders?)?\s*$", re.IGNORECASE)
_SYNC = re.compile(r"^\s*sync(?:\s+(?:now|data|meta))?\s*$", re.IGNORECASE)


@dataclass
class Turn:
    listeners: set = field(default_factory=set)
    partial: dict = field(default_factory=dict)
    activity: str = ""
    task: asyncio.Task | None = None
    stopped: bool = False
    failed: bool = False

    def publish(self, event: dict) -> None:
        for queue in self.listeners:
            queue.put_nowait(event)


class BotRunner:
    def __init__(self, session_factory=SessionLocal, chat_complete=None):
        self._sessions = session_factory
        self._chat_complete = chat_complete
        self.turns: dict[int, Turn] = {}

    async def _db(self, fn: Callable):
        """Run blocking database work off the event loop."""
        def work():
            with self._sessions() as db:
                result = fn(db)
                db.commit()
                return result
        return await asyncio.to_thread(work)

    # --- public ----------------------------------------------------------------

    def is_running(self, chat_id: int) -> bool:
        return chat_id in self.turns

    def start(self, chat_id: int, text: str) -> Turn:
        if self.is_running(chat_id):
            raise RuntimeError("This chat is already answering.")
        turn = self.turns[chat_id] = Turn()
        turn.task = asyncio.create_task(self._run(chat_id, turn, text))
        return turn

    async def run_turn(self, chat_id: int, text: str) -> bool:
        turn = self.start(chat_id, text)
        await turn.task
        return not turn.failed

    async def fail_interrupted(self, kind: str) -> None:
        """Called at startup: turns cut off by a restart cannot continue."""
        def mark(db):
            for chat in db.scalars(select(ChatSession).where(
                    ChatSession.status == "running", ChatSession.kind == kind)):
                chat.status = "error"
                db.add(ChatMessage(chat_id=chat.id, role="notice",
                                   content="The app restarted before finishing. Please send it again."))
        await self._db(mark)

    async def interrupt(self, chat_id: int) -> bool:
        turn = self.turns.get(chat_id)
        if not turn or not turn.task:
            return False
        turn.stopped = True
        turn.task.cancel()
        return True

    async def shutdown(self) -> None:
        tasks = [t.task for t in self.turns.values() if t.task]
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)

    async def subscribe(self, chat_id: int, heartbeat: float = 15) -> AsyncIterator[dict]:
        turn = self.turns.get(chat_id)
        if turn is None:
            yield {"type": "done"}
            return
        queue: asyncio.Queue = asyncio.Queue()
        # Snapshot and register without awaiting in between, so no text is lost or repeated.
        for key, text in turn.partial.items():
            queue.put_nowait({"type": "delta", "id": key, "text": text})
        if turn.activity:
            queue.put_nowait({"type": "activity", "name": turn.activity})
        turn.listeners.add(queue)
        try:
            while True:
                try:
                    event = await asyncio.wait_for(queue.get(), heartbeat)
                except asyncio.TimeoutError:
                    yield {"type": "ping"}
                    continue
                yield event
                if event["type"] == "done":
                    return
        finally:
            turn.listeners.discard(queue)

    # --- turn --------------------------------------------------------------------

    async def _run(self, chat_id: int, turn: Turn, text: str) -> None:
        shutting_down = False
        try:
            await asyncio.wait_for(self._turn(chat_id, turn, text), TURN_TIMEOUT)
        except asyncio.CancelledError:
            if not turn.stopped:
                shutting_down = True  # leave "running"; marked at next start
                raise
            await self._save(chat_id, turn, "notice", "Stopped.")
        except asyncio.TimeoutError:
            turn.failed = True
            await self._save(chat_id, turn, "notice", "The answer took too long and was stopped.")
        except (ad_report.ReportError, sync.SyncBusy, folders.FolderError) as exc:
            turn.failed = True
            await self._save(chat_id, turn, "notice", str(exc))
        except Exception as exc:
            turn.failed = True
            log.exception("Turn failed")
            await self._save(chat_id, turn, "notice",
                             f"Something went wrong ({type(exc).__name__}). See the server log.")
        finally:
            if not shutting_down:
                def finish(db):
                    chat = db.get(ChatSession, chat_id)
                    if chat:
                        chat.status = "error" if turn.failed else "idle"
                        chat.unread = True
                        chat.updated_at = utcnow()
                try:
                    await self._db(finish)
                finally:
                    self.turns.pop(chat_id, None)
                    turn.publish({"type": "done"})

    async def _turn(self, chat_id: int, turn: Turn, text: str) -> None:
        if match := _PERIOD.match(text):
            await self._period_report(chat_id, turn, match.group(1).lower())
        elif (reference := _report_reference(text)) is not None:
            await self._ad_report(chat_id, turn, reference)
        elif _SCAN.match(text):
            await self._scan(chat_id, turn)
        elif _SYNC.match(text):
            await self._db(lambda db: sync.start_in_background(db).id)
            await self._save(chat_id, turn, "assistant",
                             "Started pulling fresh data from Meta. It can take several minutes; the result "
                             "appears on the Config page.")
        else:
            await self._answer(chat_id, turn, text)

    # --- reports -----------------------------------------------------------------

    async def _ad_report(self, chat_id: int, turn: Turn, reference: str) -> None:
        self._activity(turn, "build_report")

        def build(db):
            data = ad_report.facts(db, reference)
            body = ad_report.render(data)
            if sample_data.present(db):
                body = "> Invented sample data.\n\n" + body
            cards = [{"asset_id": c["asset_id"], "label": data["label"], "format": c["format"]}
                     for c in data["creative"] if c["has_file"]]
            return body, cards, answers.ad_advice(data)

        body, cards, advice = await self._db(build)
        if cards:
            await self._save(chat_id, turn, "tool", "build_report", {"creatives": cards})
        await self._save(chat_id, turn, "assistant", body + (f"\n\n{advice}" if advice else ""))

    async def _period_report(self, chat_id: int, turn: Turn, kind: str) -> None:
        self._activity(turn, "build_report")

        def build(db):
            since, until = reports.period_for(kind, reports.today())
            body, _ = ad_report.period(db, kind, since, until)
            advice = answers.period_advice(db, since, until)
            if sample_data.present(db):
                body = "> Invented sample data.\n\n" + body
            return body + (f"\n\n{advice}" if advice else "")

        await self._save(chat_id, turn, "assistant", await self._db(build))

    async def _scan(self, chat_id: int, turn: Turn) -> None:
        self._activity(turn, "scan_folders")
        result = await self._db(folders.scan)
        lines = [f"Scanned {result['folders']} creative folder(s). {result['linked_ads']} ad(s) are linked.",
                 f"{result['waiting_for_analysis']} file(s) are waiting for analysis (the worker does this)."]
        if result["ignored"]:
            lines.append("Ignored folders (name is not a ref code or ad ID): "
                         + ", ".join(ad_report.clean(n, 60) for n in result["ignored"][:10]))
        await self._save(chat_id, turn, "assistant", "\n\n".join(lines))

    # --- questions -------------------------------------------------------------

    async def _answer(self, chat_id: int, turn: Turn, text: str) -> None:
        self._activity(turn, "answer")
        found = await self._db(lambda db: creative_answers.retrieve(db, text, chat_id))
        if found is not None:
            await self._discuss(chat_id, turn, found)
            return

        def build(db):
            result = answers.answer(db, text, chat_id=chat_id)
            if sample_data.present(db):
                result.body = "> Invented sample data.\n\n" + result.body
            return result

        result = await self._db(build)
        if result.cards:
            await self._save(chat_id, turn, "tool", "build_report", {"creatives": result.cards})
        await self._save(chat_id, turn, "assistant", result.body)

    async def _discuss(self, chat_id: int, turn: Turn, found: creative_answers.Retrieval) -> None:
        """The existing chat model writes the reply. Clarifications do not call a provider."""
        if found.cards:
            await self._save(chat_id, turn, "tool", "build_report", {"creatives": found.cards})
        if found.direct or not found.messages:
            await self._save(chat_id, turn, "assistant", found.direct or "I could not find a saved scan.")
            return
        try:
            if self._chat_complete is not None:
                reply = await asyncio.to_thread(self._chat_complete, found.messages)
            else:
                reply = await asyncio.to_thread(video_chat.complete, self._sessions, found.messages)
        except RuntimeError as exc:
            turn.failed = True
            await self._save(
                chat_id, turn, "notice",
                str(exc) or "The chat model could not answer. The saved scan was not changed.",
            )
            return
        reply = creative_answers.present_reply(reply) if reply else ""
        if reply:
            turn.partial["live"] = reply
            turn.publish({"type": "delta", "id": "live", "text": reply})
        await self._save(chat_id, turn, "assistant", reply or "The model returned an empty answer. The saved scan was not changed.")

    # --- helpers -----------------------------------------------------------------

    def _activity(self, turn: Turn, name: str) -> None:
        turn.activity = name
        turn.publish({"type": "activity", "name": name})

    async def _save(self, chat_id: int, turn: Turn, role: str, content: str, data: dict | None = None) -> None:
        try:
            await self._db(lambda db: db.add(ChatMessage(chat_id=chat_id, role=role, content=content, data=data)))
        except Exception:
            log.exception("Could not save a message for chat %s", chat_id)
        if role != "tool":
            turn.partial.clear()
        turn.activity = ""
        turn.publish({"type": "message", "id": "live"})
