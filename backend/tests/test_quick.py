import asyncio

import pytest

from app.agent.loop import BotRunner
from app.models import ChatMessage, ChatSession
from app.services import quick


@pytest.mark.parametrize("text,kind,days", [
    ("Compare image and video performance", "format", 30),
    ("video vs image last 14 days", "format", 14),
    ("Which creatives have the lowest cost per lead?", "cpl", 30),
    ("Best CTR last week", "ctr", 7),
    ("Is any creative showing fatigue?", "fatigue", 30),
    ("Where should we shift budget?", "budget", 30),
    ("list the Underperforming", "weak", 30),
    ("Show the worst ads last 14 days", "weak", 14),
    ("What should we test next?", "overview", 30),
    ("What is working best in the last 30 days, and why?", "overview", 30),
])
def test_common_questions_are_recognised(text, kind, days):
    intent = quick.match(text)
    assert (intent.kind, intent.days) == (kind, days)


@pytest.mark.parametrize("text", [
    "hello",
    "Why did FZ-0004 get a high CTR?",
    "Compare image and video for the Singapore campaign",
    "What was the CTR in July?",
    "Write me a long and detailed plan about how our video and image ads should evolve over the next "
    "quarter, with reasoning",
])
def test_specific_questions_are_not_fixed_tables(text):
    assert quick.match(text) is None


def ask(db, text):
    chat = ChatSession(status="running", title=text)
    db.add(chat)
    db.flush()
    db.add(ChatMessage(chat_id=chat.id, role="user", content=text))
    db.commit()

    async def go():
        return await BotRunner().run_turn(chat.id, text)

    ok = asyncio.run(go())
    db.expire_all()
    return ok, [m for m in db.query(ChatMessage).filter_by(chat_id=chat.id).order_by(ChatMessage.id)]


@pytest.mark.parametrize("text,expected", [
    ("Compare image and video performance", "Video cost per conversion is"),
    ("Which creatives have the lowest cost per lead?", "Best cost per conversion"),
    ("Best CTR", "Best CTR"),
    ("Is any creative showing fatigue?", "31% of ad budget"),
    ("Where should we shift budget?", "test moving"),
    ("list the Underperforming", "Weakest by click-through rate"),
])
def test_table_answers(sample, text, expected):
    ok, messages = ask(sample, text)
    assert ok and expected in messages[-1].content, messages[-1].content


def test_no_data_is_said_at_once(db):
    ok, messages = ask(db, "Compare image and video performance")
    assert ok and "no ad data" in messages[-1].content
