"""The bot's own answer engine, and the chat turn around it."""

import asyncio
from datetime import date, timedelta

import pytest

from app.agent.loop import BotRunner
from app.models import Ad, AdAccount, Campaign, ChatMessage, ChatSession, DailyInsight, MetaSnapshot, Recommendation
from app.services import answers, meta_data, metrics

TODAY = date(2026, 12, 3)


@pytest.mark.parametrize("text,since,until", [
    ("spend last 7 days", "2026-11-26", "2026-12-02"),
    ("leads yesterday", "2026-12-02", "2026-12-02"),
    ("last month", "2026-11-01", "2026-11-30"),
    ("this month vs last month", "2026-12-01", "2026-12-02"),
    ("this month", "2026-12-01", "2026-12-02"),
    ("how was October", "2026-10-01", "2026-10-31"),
    ("this may help", "2026-11-03", "2026-12-02"),
])
def test_periods(text, since, until):
    period = answers.parse_period(text, TODAY)
    assert (period.since.isoformat(), period.until.isoformat()) == (since, until)


@pytest.mark.parametrize("text,expected", [
    ("how are we doing", "How the ads are doing"),
    ("why did cost per lead change this week", "Cost per conversion"),
    ("compare campaigns", "Campaigns compared"),
    ("which ad sets are the most expensive", "Highest cost per conversion"),
    ("compare accounts", "Accounts compared"),
    ("what is the weather", "I could not tell what to look at"),
    ("leads by age and gender", "No saved Meta report"),
])
def test_questions_are_answered_or_refused(sample, text, expected):
    assert expected in answers.answer(sample, text).body


def test_month_comparisons_use_calendar_months():
    assert str(answers.parse_period("this month vs last month", TODAY).previous) == "2026-11-01 to 2026-11-02"
    assert str(answers.parse_period("last month", TODAY).previous) == "2026-10-01 to 2026-10-31"


def test_a_named_campaign_is_found(sample):
    rows = metrics.load_rows(sample, *metrics.default_range())
    name = rows[0].campaign.name
    kind, _, own = answers.named(rows, f"how is {name} doing")
    assert own and {r.ad.campaign_id for r in own} >= {rows[0].ad.campaign_id}


def test_diagnosis_names_what_moved():
    before = {"impressions": 1000, "cpl": 100, "cpm": 200, "ctr": 2.0, "cvr": 10, "conversions": 10}
    now = {**before, "cpl": 200, "ctr": 1.0}
    text = " ".join(answers.diagnose(now, before))
    assert "rose 100%" in text and "Click-through rate fell 50%" in text


class Client:
    calls = 0

    def __exit__(self, *_exc):
        pass

    def paginate(self, path, **params):
        if not path.endswith("/insights"):
            return iter([])
        Client.calls += 1
        return iter([{"account_name": "Main", "age": "25-34", "gender": "male", "spend": "500", "impressions": "2000",
                      "clicks": "40", "actions": [{"action_type": "lead", "value": "10"}]}])


def test_reports_are_saved_reused_and_answered_from(sample):
    sample.add(AdAccount(id="act_9", platform="meta", name="Main", currency="INR", selected=True))
    sample.commit()
    Client.calls = 0
    for _ in range(2):
        report = meta_data.fetch(sample, "account", 30, "age_gender", client_factory=lambda _db: Client())
    assert Client.calls == 1 and report["fetched_at"] and sample.query(MetaSnapshot).count() == 1
    body = answers.answer(sample, "leads by age and gender").body
    assert "25-34 · male" in body and "₹50.00" in body


def run(db, text):
    chat = ChatSession(status="running", title="Question")
    db.add(chat)
    db.flush()
    db.add(ChatMessage(chat_id=chat.id, role="user", content=text))
    db.commit()
    ok = asyncio.run(BotRunner().run_turn(chat.id, text))
    db.expire_all()
    return ok, [m.content for m in db.query(ChatMessage).filter_by(chat_id=chat.id).order_by(ChatMessage.id)]


def test_reports_carry_notes(sample):
    ok, messages = run(sample, "weekly report")
    assert ok and "Weekly report" in messages[-1] and "What changed and why" in messages[-1]
    ok, messages = run(sample, "report testimonial")
    assert ok and "## Ad report" in messages[-1]


def test_unknown_report_reference(sample):
    ok, messages = run(sample, "report ZZ-9")
    assert not ok and "No ad or creative folder" in messages[-1]


def test_ideas_are_saved_once(sample):
    run(sample, "save idea: Try a new hook")
    run(sample, "save idea: Try a new hook")
    assert sample.query(Recommendation).filter_by(title="Try a new hook").count() == 1


@pytest.mark.parametrize("text,expected", [
    ("Which campaigns are performing best?", "Lowest cost per conversion"),
    ("What campaigns are doing the worst?", "Highest cost per conversion"),
    ("Compare campaign performance", "Campaigns compared"),
    ("Which ads have the highest CTR?", "Highest CTR"),
    ("Which ad has the highest click-through rate?", "Highest CTR"),
    ("Which ads generate the most conversions?", "Highest conversions"),
    ("Which ads have the lowest CPA?", "Lowest cost per conversion"),
    ("Which ads have the lowest cost per acquisition?", "Lowest cost per conversion"),
    ("Why is an ad performing poorly?", "Which ad do you mean"),
    ("How is the campaign doing?", "Which campaign do you mean"),
    ("Why is the Customer testimonial ad performing poorly?", "Compared with the other ads"),
    ("Explain our CTR", "CTR is"),
    ("What is our CPA?", "Cost per conversion is"),
    ("How much did we spend last week?", "Spend is"),
    ("What increased over the last 7 days?", "How the ads are doing"),
    ("Did conversions decrease?", "Conversions is"),
    ("How many image and video ads are available?", "image ad(s) and"),
    ("How many image ads are there?", "image ad(s) and"),
    ("Which format has a higher CTR?", "CTR"),
    ("Compare conversions and CPA by format", "cost per conversion"),
    ("Which creatives are burning out?", "Creative fatigue"),
    ("Where should we move spend?", "Budget ideas"),
    ("Which campaigns are declining?", "Creative fatigue"),
    ("Compare image and video for the Singapore campaign", "can't find a campaign"),
    ("Compare results between March and April", "one period at a time"),
    ("what is the weather", "I could not tell what to look at"),
    ("tell me a joke about cats", "I could not tell what to look at"),
])
def test_question_phrasings(sample, text, expected):
    assert expected in answers.answer(sample, text).body


def _campaigns(db, account_id, currency, rows):
    """rows: (name, spend, impressions, clicks, conversions). One ad-day yesterday, so it is inside the default window."""
    db.add(AdAccount(id=account_id, platform="meta", name=account_id, currency=currency, selected=True))
    db.flush()
    day = date.today() - timedelta(days=1)
    for index, (name, spend, impressions, clicks, conversions) in enumerate(rows):
        campaign_id = f"{account_id}-{index}"
        db.add(Campaign(id=campaign_id, account_id=account_id, name=name))
        db.flush()
        db.add(Ad(id=f"ad-{campaign_id}", account_id=account_id, campaign_id=campaign_id,
                  adset_id=f"set-{campaign_id}", name=name))
        db.flush()
        db.add(DailyInsight(ad_id=f"ad-{campaign_id}", day=day, spend=spend, impressions=impressions,
                            clicks=clicks, link_clicks=clicks, actions={"lead": conversions}))
    db.commit()


def _tables(body):
    """Campaign names in each markdown table, in row order. Prose between tables is ignored."""
    tables = []
    for chunk in body.split("| Campaign |")[1:]:
        names = []
        for line in chunk.splitlines():
            if line.startswith("| ") and not line.startswith("|---"):
                names.append(line.split("|")[1].strip())
            elif names:
                break
        tables.append(names)
    return tables


def _table_names(body):
    tables = _tables(body)
    assert len(tables) == 1
    return tables[0]


def test_top_campaigns_by_conversions_stay_on_conversions(db):
    _campaigns(db, "act_in", "INR", [
        ("Most", 100, 5000, 100, 40), ("Some", 100, 5000, 100, 25),
        ("Few", 100, 5000, 100, 15), ("Least", 100, 5000, 100, 5),
    ])
    body = answers.answer(db, "Top 3 campaigns based on conversions in the last 30 days").body
    assert _table_names(body) == ["Most", "Some", "Few"]
    assert "Highest conversions" in body and "Lowest cost per conversion" not in body
    assert "Least" not in body and "3 qualifying" in body


def test_top_campaigns_by_spend_stay_on_spend(db):
    _campaigns(db, "act_in", "INR", [
        ("Big", 800, 5000, 100, 20), ("Mid", 400, 5000, 100, 20),
        ("Small", 100, 5000, 100, 20), ("Tiny", 20, 5000, 100, 20),
    ])
    body = answers.answer(db, "Top 3 campaigns based on spend").body
    assert _table_names(body) == ["Big", "Mid", "Small"]
    assert "Highest spend" in body and "Tiny" not in body


def test_lowest_cpa_is_ascending_and_excludes_thin_data(db):
    _campaigns(db, "act_in", "INR", [
        ("Cheap", 100, 5000, 100, 20), ("Mid", 300, 5000, 100, 20),
        ("Dear", 600, 5000, 100, 20), ("Thin", 12, 5000, 100, 6),
    ])
    body = answers.answer(db, "3 campaigns with the lowest cost per conversion").body
    assert _table_names(body) == ["Cheap", "Mid", "Dear"]
    assert "Lowest cost per conversion" in body and "Thin" not in body
    assert "Cheapest:" not in body and "Campaigns compared" not in body


def test_highest_ctr_includes_requested_impression_and_click_columns(db):
    _campaigns(db, "act_in", "INR", [
        ("Hot", 100, 2000, 200, 20), ("Warm", 100, 2000, 100, 20),
        ("Cool", 100, 2000, 40, 20), ("Cold", 100, 100, 50, 20),
    ])
    body = answers.answer(db, "Top 3 campaigns with the highest CTR, include impressions, clicks, spend and conversions").body
    assert _table_names(body) == ["Hot", "Warm", "Cool"]
    assert "| Impressions |" in body and "| Clicks |" in body and "| CTR |" in body
    assert "Cold" not in body and "3 qualifying" in body


def test_currencies_are_ranked_separately(db):
    _campaigns(db, "act_in", "INR", [("Alpha", 500, 5000, 100, 20)])
    _campaigns(db, "act_us", "USD", [("Zebra", 50, 5000, 100, 20)])
    body = answers.answer(db, "Top 3 campaigns based on spend").body
    assert _tables(body) == [["Alpha"], ["Zebra"]]


def test_display_columns_do_not_override_conversions_or_its_direction(db):
    _campaigns(db, "act_in", "INR", [
        ("Most", 600, 5000, 100, 40), ("Some", 100, 5000, 100, 25),
        ("Few", 400, 5000, 100, 15), ("Least", 80, 5000, 100, 5),
    ])
    body = answers.answer(
        db,
        "Which are the top 3 campaigns based on conversions in the last 30 days? "
        "Show their campaign names, conversions, spend, CTR and cost per conversion. "
        "Rank them from highest to lowest conversions.",
    ).body
    assert _table_names(body) == ["Most", "Some", "Few"]
    assert "Highest conversions" in body and "Highest cost per conversion" not in body
    assert "Lowest conversions" not in body and "Least" not in body and "3 qualifying" in body
    assert "| Spend |" in body and "| Conversions |" in body and "| CTR |" in body
    assert "| Cost per conversion |" in body


def test_highest_to_lowest_conversions_sorts_descending(db):
    _campaigns(db, "act_in", "INR", [
        ("Most", 100, 5000, 100, 40), ("Some", 100, 5000, 100, 25),
        ("Few", 100, 5000, 100, 15), ("Least", 100, 5000, 100, 5),
    ])
    body = answers.answer(db, "Rank the top 3 campaigns from highest to lowest conversions").body
    assert _table_names(body) == ["Most", "Some", "Few"]
    assert "Highest conversions" in body and "Lowest conversions" not in body


def test_highest_cost_per_conversion_stays_descending(db):
    _campaigns(db, "act_in", "INR", [
        ("Cheap", 100, 5000, 100, 20), ("Mid", 300, 5000, 100, 20), ("Dear", 600, 5000, 100, 20),
    ])
    body = answers.answer(db, "Which campaigns have the highest cost per conversion?").body
    assert _table_names(body) == ["Dear", "Mid", "Cheap"]
    assert "Highest cost per conversion" in body


def test_top_campaigns_by_ctr_stay_on_ctr(db):
    _campaigns(db, "act_in", "INR", [
        ("Hot", 800, 2000, 200, 20), ("Warm", 100, 2000, 100, 20), ("Cool", 400, 2000, 40, 20),
    ])
    body = answers.answer(db, "Top campaigns by CTR").body
    assert _table_names(body) == ["Hot", "Warm", "Cool"]
    assert "Highest CTR" in body and "Lowest cost per conversion" not in body


def test_lowest_spend_keeps_the_existing_descending_order(db):
    _campaigns(db, "act_in", "INR", [
        ("Big", 800, 5000, 100, 20), ("Mid", 400, 5000, 100, 20), ("Small", 100, 5000, 100, 20),
    ])
    body = answers.answer(db, "Which campaigns have the lowest spend?").body
    assert _table_names(body) == ["Big", "Mid", "Small"]
    assert "Highest spend" in body


def test_campaign_question_uses_the_requested_period(sample):
    text = "Show campaign performance over the last 14 days"
    body = answers.answer(sample, text).body
    assert "Campaigns compared" in body and str(answers.parse_period(text)) in body


def test_commands_stay_on_their_own_path(sample):
    from app.agent.loop import _PERIOD, _REPORT, _SCAN, _SYNC

    assert _PERIOD.match("weekly report") and _REPORT.match("report FZ-0001")
    assert _SCAN.match("scan folders") and _SYNC.match("sync")
    ok, messages = run(sample, "scan folders")
    assert ok and "Scanned" in messages[-1]


def test_restart_marks_running_chats(db):
    db.add(ChatSession(status="running"))
    db.commit()
    asyncio.run(BotRunner().fail_interrupted("chat"))
    db.expire_all()
    assert db.query(ChatSession).one().status == "error"
