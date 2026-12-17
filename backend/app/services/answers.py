"""The bot's own answer engine: no language model, no outside service.

A question is read for what it is about (a period, a breakdown, a campaign or ad, a measure) and
answered from the database. Every figure is calculated here and compared with the period before.
Anything not understood gets a list of what can be asked, never a guess.
"""

import re
from dataclasses import dataclass, field
from datetime import date, timedelta

from sqlalchemy import select
from sqlalchemy.orm import Session

from ..models import Asset, Recommendation
from . import config_store, insights, meta_data, metrics, quick, sample_data
from .ad_report import clean, money, number, table, verdict

MAX_ROWS = 12
MIN_LEADS = 5  # fewer than this and a cost per lead is mostly luck


@dataclass
class Answer:
    body: str
    cards: list[dict] = field(default_factory=list)


@dataclass
class Period:
    since: date
    until: date
    before: "Period | None" = None  # set when the comparison is not simply the days just before

    @property
    def days(self) -> int:
        return (self.until - self.since).days + 1

    @property
    def previous(self) -> "Period":
        return self.before or Period(*metrics.previous_range(self.since, self.until))

    def __str__(self) -> str:
        return f"{self.since.isoformat()} to {self.until.isoformat()}"


MONTHS = ("january", "february", "march", "april", "may", "june", "july", "august", "september", "october",
          "november", "december")


def parse_period(text: str, today: date | None = None) -> Period:
    """Complete days only, ending yesterday unless the question says otherwise."""
    today = today or date.today()
    yesterday = today - timedelta(days=1)
    text = text.lower()
    if re.search(r"\btoday\b", text):
        return Period(today, today)
    if re.search(r"\byesterday\b", text):
        return Period(yesterday, yesterday)
    if match := re.search(r"\b(\d{1,3})\s*(day|week|month)s?\b", text):
        days = int(match.group(1)) * {"day": 1, "week": 7, "month": 30}[match.group(2)]
        return Period(yesterday - timedelta(days=min(max(days, 1), 1095) - 1), yesterday)
    if re.search(r"\bthis month\b", text):
        first = yesterday.replace(day=1)  # on the 1st this is the month just ended
        end = first - timedelta(days=1)
        start = end.replace(day=1)
        same_days = Period(start, min(end, start + (yesterday - first)))
        return Period(first, yesterday, same_days)
    if re.search(r"\blast month\b|\bprevious month\b", text):
        until = today.replace(day=1) - timedelta(days=1)
        first = until.replace(day=1)
        end = first - timedelta(days=1)
        return Period(first, until, Period(end.replace(day=1), end))
    for index, name in enumerate(MONTHS, 1):
        # "may" is usually a verb, so it needs "in" or "for" before it.
        pattern = rf"\b(in|for|of)\s+{name}\b" if name == "may" else rf"\b({name}|{name[:3]})\b"
        if re.search(pattern, text):
            year = today.year if index <= today.month else today.year - 1
            first = date(year, index, 1)
            end = date(year + (index == 12), index % 12 + 1, 1) - timedelta(days=1)
            if first <= yesterday:
                return Period(first, min(end, yesterday))
    if re.search(r"\bweek(ly)?\b", text):
        return Period(yesterday - timedelta(days=6), yesterday)
    return Period(yesterday - timedelta(days=29), yesterday)


# --- shared calculations ---------------------------------------------------------

def _change(now: float | None, before: float | None) -> str:
    if now is None or not before:
        return "–"
    value = (now - before) / before * 100
    return "same" if abs(value) < 0.5 else f"{'▲' if value > 0 else '▼'} {abs(value):.0f}%"


def _total(db: Session, rows: list) -> dict | None:
    result = metrics.aggregate(db, rows)
    return result[0] if result else None


def _by_currency(rows: list) -> dict[str, list]:
    found: dict[str, list] = {}
    for row in rows:
        found.setdefault(row.account.currency, []).append(row)
    return dict(sorted(found.items()))


def diagnose(now: dict, before: dict | None) -> list[str]:
    """Why cost per conversion moved, by arithmetic: cost = price of impressions / (CTR x conversion rate)."""
    if not before or not before.get("impressions"):
        return ["There is no earlier period to compare with."]
    if not now.get("cpl") or not before.get("cpl"):
        return [f"Conversions went from {number(before['conversions'])} to {number(now['conversions'])}."]
    change = (now["cpl"] - before["cpl"]) / before["cpl"] * 100
    if abs(change) < 5:
        return ["Cost per conversion is steady (within 5% of the period before)."]
    word = "rose" if change > 0 else "fell"
    lines = [f"Cost per conversion {word} {abs(change):.0f}%."]
    causes = []
    for key, name, higher_costs_more, advice in (
        ("cpm", "the price of 1,000 impressions", True, "check audience size and competition"),
        ("ctr", "click-through rate", False, "test a new hook or visual"),
        ("cvr", "the share of link clicks that convert", False, "check the form or landing page and who is clicking"),
    ):
        if not now.get(key) or not before.get(key):
            continue
        moved = (now[key] - before[key]) / before[key] * 100
        pushes_cost_up = (moved > 0) == higher_costs_more
        if abs(moved) >= 5 and pushes_cost_up == (change > 0):
            tip = f" To act on it: {advice}." if change > 0 else ""
            causes.append((abs(moved), f"- {name.capitalize()} {'rose' if moved > 0 else 'fell'} "
                                       f"{abs(moved):.0f}% ({number(before[key])} to {number(now[key])}).{tip}"))
    if causes:
        lines.append("What moved it, largest first:")
        lines += [text for _, text in sorted(causes, reverse=True)]
    return lines


MEASURES = (
    ("Spend", "spend", "money"), ("Impressions", "impressions", ""), ("Clicks", "clicks", ""),
    ("Link clicks", "link_clicks", ""), ("Conversions", "conversions", ""), ("Cost per conversion", "cpl", "money"),
    ("CTR", "ctr", "%"), ("CPC", "cpc", "money"), ("CPM", "cpm", "money"), ("Conversion rate", "cvr", "%"),
    ("Hook rate", "hook_rate", "%"),
)


def _value(group: dict | None, key: str, kind: str, currency: str) -> str:
    value = (group or {}).get(key)
    return money(value, currency) if kind == "money" else number(value, kind)


def totals(db: Session, period: Period, rows: list, earlier: list, title: str,
           focus: str | None = None) -> Answer:
    parts = [f"## {title}", f"{period}, compared with {period.previous}."]
    before_by = _by_currency(earlier)
    for currency, own in _by_currency(rows).items():
        now, before = _total(db, own), _total(db, before_by.get(currency, []))
        parts.append(table(["Measure", "This period", "Before", "Change"], [
            [label, _value(now, key, kind, currency), _value(before, key, kind, currency),
             _change(now.get(key), (before or {}).get(key))]
            for label, key, kind in MEASURES if now.get(key) is not None]))
        if focus:
            label, kind = next(((label, kind) for label, key, kind in MEASURES if key == focus), (focus, ""))
            if now.get(focus) is None:
                parts.append(f"{label} can't be calculated for this period (not enough underlying numbers).")
            else:
                parts.append(
                    f"{label} is {_value(now, focus, kind, currency)} "
                    f"({_change(now.get(focus), (before or {}).get(focus))} versus {period.previous})."
                )
        parts.append("\n".join(diagnose(now, before)))
    return Answer("\n\n".join(parts))


def _cards(db: Session, groups: list[dict]) -> list[dict]:
    ids = [g["asset_id"] for g in groups if g.get("asset_id") and g.get("has_file")]
    present = set(db.scalars(select(Asset.id).where(Asset.id.in_(ids)))) if ids else set()
    return [{"asset_id": g["asset_id"], "label": g["label"], "format": g.get("format", "")}
            for g in groups if g.get("asset_id") in present][:6]


DIMENSION_NAMES = {"campaign": "Campaign", "adset": "Ad set", "ad": "Ad", "creative": "Creative",
                   "account": "Account"}


def _label(text: str, limit: int = 80) -> str:
    """Ad names often differ only at the end, so long ones lose their middle."""
    text = clean(text, 500)
    return text if len(text) <= limit else f"{text[:limit // 2]}…{text[-limit // 2:]}"


def _ranking_table(name: str, picked: list[dict], currency: str, extra: tuple[str, ...]) -> str:
    specs = []
    if "impressions" in extra:
        specs.append(("Impressions", "impressions", ""))
    if "clicks" in extra:
        specs.append(("Clicks", "clicks", ""))
    specs.extend((
        ("Spend", "spend", "money"), ("Conversions", "conversions", ""),
        ("Cost per conversion", "cpl", "money"), ("CTR", "ctr", "%"),
    ))
    return table([name, *[label for label, _, _ in specs]], [[
        _label(group["label"]), *[_value(group, key, kind, currency) for _, key, kind in specs]]
        for group in picked])


def grouped(db: Session, period: Period, rows: list, earlier: list, dimension: str, metric: str,
            worst: bool, direct: str | None = None, limit: int | None = None,
            columns: tuple[str, ...] = ()) -> Answer:
    """Campaigns, ad sets, ads or accounts side by side, each against its own previous period."""
    name = DIMENSION_NAMES[dimension]
    ranking = direct is not None or limit is not None
    cap = limit if ranking and limit is not None else MAX_ROWS
    parts = ([f"## {direct or f'{name}s ranked'}", f"{period}."] if ranking
             else [f"## {name}s compared", f"{period}, change against {period.previous}."])
    shown: list[dict] = []
    before_by = _by_currency(earlier)
    measure_kind = next((kind for _, key, kind in MEASURES if key == metric), "")
    for currency, own in _by_currency(rows).items():
        groups = metrics.aggregate(db, own, dimension)
        before = {g["key"]: g for g in metrics.aggregate(db, before_by.get(currency, []), dimension)}
        ranked = metric in insights.RANK_METRICS and metric not in ("spend", "conversions")
        usable = [g for g in groups if g.get(metric) is not None and (not ranked or insights.meets_minimum(db, g, metric))]
        lower = metric in insights.LOWER_IS_BETTER
        usable.sort(key=lambda g: g[metric], reverse=(lower == worst))
        if not usable:
            parts.append(f"No {name.lower()} has enough data to be ranked in {currency}.")
            continue
        picked = usable[:cap]
        shown += picked
        if ranking:
            listed = "; ".join(f"{_label(g['label'])} ({_value(g, metric, measure_kind, currency)})" for g in picked)
            parts.append(f"**{currency}: {len(picked)} qualifying.** {listed}.")
            parts.append(_ranking_table(name, picked, currency, columns))
            continue
        parts.append(table([name, "Spend", "Conversions", "Cost per conversion", "CTR", "Cost change"], [[
            _label(g["label"]), money(g["spend"], currency), number(g["conversions"]),
            money(g["cpl"], currency), number(g["ctr"], "%"),
            _change(g["cpl"], before.get(g["key"], {}).get("cpl"))] for g in picked]))
        if len(usable) > MAX_ROWS:
            parts.append(f"_{len(usable) - MAX_ROWS} more not shown._")
        solid = [g for g in groups if g["cpl"] and g["conversions"] >= MIN_LEADS]
        if len(solid) > 1:
            best, poorest = min(solid, key=lambda g: g["cpl"]), max(solid, key=lambda g: g["cpl"])
            parts.append(f"- Cheapest: **{_label(best['label'])}** at {money(best['cpl'], currency)}.\n"
                         f"- Dearest: **{_label(poorest['label'])}** at {money(poorest['cpl'], currency)}.")
        silent = [g for g in groups if not g["conversions"] and g["spend"]]
        if silent:
            parts.append(f"- {len(silent)} spent {money(round(sum(g['spend'] for g in silent), 2), currency)} "
                         "with no conversions.")
    return Answer("\n\n".join(parts), _cards(db, shown) if dimension == "creative" else [])


# --- Meta's saved breakdowns -------------------------------------------------

BREAKDOWNS = {
    "age_gender": ("Age and gender", ("age", "gender")),
    "placement": ("Platform and placement", ("publisher_platform", "platform_position")),
    "device": ("Device", ("impression_device",)),
    "region": ("Region", ("region",)),
}


def _saved_rows(db: Session, level: str, breakdown: str, days: int) -> tuple[list[dict], int, str]:
    """Rows saved from Meta for the saved period closest to the one asked for."""
    accounts = meta_data.accounts_for(db)
    for length in sorted((7, 14, 30, 90), key=lambda d: abs(d - days)):
        found = [s for s in (meta_data.latest(db, a.id, level, breakdown, length) for a in accounts) if s]
        if found:
            return [r for s in found for r in s.data["rows"]], length, min(s.until for s in found).isoformat()
    return [], 0, ""


def _conversions(db: Session, row: dict) -> float:
    return sum(float(row.get(f"actions:{kind}", 0)) for kind in config_store.get(db, "conversion_action_types"))


def breakdown(db: Session, name: str, period: Period) -> Answer:
    title, fields = BREAKDOWNS[name]
    rows, days, until = _saved_rows(db, "account", name, period.days)
    if not rows:
        return Answer(f"## {title}\n\nNo saved Meta report for this yet. Press **Sync now** on the Config page, "
                      "or open the Dashboard's Audience tab, then ask again.")
    parts = [f"## {title}", f"Saved from Meta: {days} days to {until}."]
    kinds = config_store.get(db, "conversion_action_types")
    for currency in sorted({r["currency"] for r in rows}):
        own = [r for r in rows if r["currency"] == currency]
        reported = any(f"actions:{kind}" in r for r in own for kind in kinds)
        groups: dict[str, dict] = {}
        for row in own:
            label = " · ".join(str(row.get(f, "unknown")).replace("_", " ") for f in fields)
            g = groups.setdefault(label, {"label": label, "spend": 0.0, "impressions": 0, "clicks": 0, "conv": 0.0})
            for key in ("spend", "impressions", "clicks"):
                g[key] += float(row.get(key, 0))
            g["conv"] += _conversions(db, row)
        for g in groups.values():
            g["ctr"] = round(g["clicks"] / g["impressions"] * 100, 2) if g["impressions"] else None
            g["cpl"] = round(g["spend"] / g["conv"], 2) if reported and g["conv"] else None
        ordered = sorted(groups.values(), key=lambda g: g["spend"], reverse=True)
        parts.append(table([title, "Spend", "Impressions", "CTR", "Conversions", "Cost per conversion"], [[
            clean(g["label"], 60), money(round(g["spend"], 2), currency), number(int(g["impressions"])),
            number(g["ctr"], "%"), number(round(g["conv"])) if reported else "–", money(g["cpl"], currency)]
            for g in ordered[:MAX_ROWS]]))
        if not reported:
            parts.append("_Meta reports no conversions for this breakdown, so cost cannot be compared._")
            continue
        solid = [g for g in ordered if g["cpl"] and g["conv"] >= MIN_LEADS]
        if len(solid) > 1:
            best, poorest = min(solid, key=lambda g: g["cpl"]), max(solid, key=lambda g: g["cpl"])
            parts.append(f"- Cheapest: **{best['label']}** at {money(best['cpl'], currency)} "
                         f"({best['conv']:.0f} conversions).\n- Dearest: **{poorest['label']}** at "
                         f"{money(poorest['cpl'], currency)} ({poorest['conv']:.0f} conversions).\n"
                         f"- Worth testing: move part of the budget towards {best['label']} and re-check.")
        wasted = sum(g["spend"] for g in ordered if not g["conv"])
        if wasted:
            parts.append(f"- Groups with no conversions spent {money(round(wasted, 2), currency)}.")
    return Answer("\n\n".join(parts))


# Instant-form leads never visit a landing page, so both are measured against link clicks.
SHARE_OF = {"Landing page views": "Link clicks", "Leads": "Link clicks"}
FUNNEL = (("Impressions", "impressions"), ("Clicks", "clicks"), ("Link clicks", "inline_link_clicks"),
          ("Landing page views", "actions:landing_page_view"), ("Leads", "actions:lead"))
RETENTION = (("Video plays", "video_play_actions"), ("Watched 25%", "video_p25_watched_actions"),
             ("Watched 50%", "video_p50_watched_actions"), ("Watched 75%", "video_p75_watched_actions"),
             ("Watched 95%", "video_p95_watched_actions"), ("Watched 100%", "video_p100_watched_actions"))


def funnel(db: Session, period: Period, video_only: bool) -> Answer:
    rows, days, until = _saved_rows(db, "account", "none", period.days)
    if not rows:
        return Answer("No saved Meta report yet. Press **Sync now** on the Config page, then ask again.")
    parts = ["## Video watching" if video_only else "## From impression to lead", f"Saved from Meta: {days} days to {until}."]
    for row in rows:
        steps = RETENTION if video_only else FUNNEL
        found = [(label, float(row[key])) for label, key in steps if key in row]
        if len(found) < 2:
            continue
        first, counts = found[0][1], dict(found)
        bases = [counts.get(SHARE_OF.get(label, ""), found[i - 1][1] if i else 0) for i, (label, _) in enumerate(found)]
        parts.append(f"### {clean(row.get('account_name', ''), 80)}")
        parts.append(table(["Step", "Count", "Of the first step", "Of the step it follows"], [[
            label, number(int(value)), number(round(value / first * 100, 2), "%") if first else "–",
            number(round(value / bases[i] * 100, 2), "%") if bases[i] else "–"]
            for i, (label, value) in enumerate(found)]))
    return Answer("\n\n".join(parts))


# --- named things ------------------------------------------------------------

_COMMON = set("""the and for with from this that what which show give list tell about how are was were did does
    last past days day week weeks month months today yesterday compare comparison versus than ads campaign campaigns
    adset adsets account accounts creative creatives video videos image images lead leads cost spend spent per ctr cpc
    cpm best worst top bottom performance performing report results result data meta all any our your its has have why
    not now more less lowest highest cheapest expensive me my is it of in on to by vs conversion conversions reach
    impressions clicks click frequency budget fatigue age gender region device placement platform doing""".split())


def _words(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9]+", text.lower()) if len(w) >= 4 and w not in _COMMON and not w.isdigit()}


def named(rows: list, question: str) -> tuple[str, str, list] | None:
    """The account, campaign, ad set or ad the question names, if one stands out."""
    asked = _words(question)
    if not asked:
        return None
    candidates: dict[tuple[str, str], tuple[str, set]] = {}
    for row in rows:
        for kind, key, name in (
            ("account", row.account.id, row.account.name),
            ("campaign", row.ad.campaign_id, row.campaign.name if row.campaign else ""),
            ("adset", row.ad.adset_id, row.adset.name if row.adset else ""),
            ("ad", row.ad.id, " ".join([row.ad.name, *(a.headline for a in row.assets)])),
        ):
            if name and (kind, key) not in candidates:
                label = row.ad.name if kind == "ad" else name
                candidates[kind, key] = (label, _words(name))
    scores = {k: len(asked & words) for k, (_, words) in candidates.items()}
    best = max(scores.values(), default=0)
    if not best:
        return None
    order = ("account", "campaign", "adset", "ad")
    # The widest thing that matches best: "Leadgen October" means the campaign, not each of its ads.
    kind = next(o for o in order if any(k[0] == o and s == best for k, s in scores.items()))
    keys = {k[1] for k, s in scores.items() if k[0] == kind and s == best}
    labels = sorted({candidates[kind, key][0] for key in keys})
    pick = {"account": lambda r: r.account.id, "campaign": lambda r: r.ad.campaign_id,
            "adset": lambda r: r.ad.adset_id, "ad": lambda r: r.ad.id}[kind]
    title = labels[0] if len(labels) == 1 else f"{len(labels)} {DIMENSION_NAMES[kind].lower()}s matching your words"
    return kind, title, [r for r in rows if pick(r) in keys]


# --- reading the question ----------------------------------------------------

HELP = """I could not tell what to look at, so I have not guessed. You can ask me things like:

- **Totals:** "how are we doing", "spend last 7 days", "leads this month vs last month"
- **Why:** "why did cost per lead change this week"
- **Compare:** "compare campaigns", "worst ads last 14 days", "compare accounts"
- **By name:** "how is the CCTV Attendance campaign doing"
- **Audience:** "leads by age and gender", "Instagram vs Facebook", "which device", "which region"
- **Video and funnel:** "video retention", "show the funnel"
- **Creatives:** "image vs video", "fatigue", "where should we shift budget"
- **Analyzed video:** "what is this video about", "strengths of this advertisement", "what happens at 00:00:25"
- **Commands:** `report <ref code or ad name>`, `weekly report`, `sync`, `scan folders`
- **Keep an idea:** `save idea: Test a new hook on Reels`"""

_BREAKDOWN_WORDS = (
    ("age_gender", r"\b(age|ages|gender|men|women|male|female|demographics?|audiences?)\b"),
    ("placement", r"\b(placements?|platforms?|instagram|facebook|reels?|stories|story|feed)\b"),
    ("device", r"\b(devices?|iphone|ipad|android|mobile|desktop)\b"),
    ("region", r"\b(regions?|states?|cit(y|ies)|locations?|where .* (leads?|from)|tamil|maharashtra|kerala|karnataka)\b"),
)
_METRIC_WORDS = (
    ("cpl", r"\b(cpl|cpa|cost per (lead|conversion|result|acquisition|action)|cheap(est)?|expensive)\b"),
    ("ctr", r"\b(ctr|click[- ]?through(?: rate)?)\b"), ("cpc", r"\bcpc|cost per click\b"), ("cpm", r"\bcpm\b"),
    ("hook_rate", r"\bhook\b"), ("conversions", r"\b(leads?|conversions?)\b"),
    ("impressions", r"\bimpressions?\b"), ("spend", r"\b(spend|spent)\b"),
)
_EXPLAIN = re.compile(r"\b(explain|what(?:'s| is| are)|how much|tell me)\b", re.I)
_CHANGE = re.compile(
    r"\b(increas\w+|decreas\w+|went up|went down|what changed|up or down|improv\w+|drop(?:ped)?(?![- ]?off))\b",
    re.I)
_RANKING_WORD = re.compile(
    r"\b(best|worst|top|bottom|highest|lowest|most|least|weakest|fewest|under[- ]?perform\w*|poor(?:ly)?)\b", re.I)
_POINTED = re.compile(
    r"\b(?:for|about|called|named)\s+(?:the\s+)?(.+?)\s+(campaign|ad ?set|ad)\b", re.I)
_MONTH_WORD = re.compile(
    r"\b(january|february|march|april|may|june|july|august|september|october|november|december|"
    r"jan|feb|mar|apr|jun|jul|aug|sep|sept|oct|nov|dec)\b", re.I)
_WORST = re.compile(r"\b(worst|weakest|under[- ]?perform\w*|poor(ly)?|bottom|dearest|most expensive)\b", re.I)
_COMPARE = re.compile(r"\b(compare|comparison|vs\.?|versus|chang\w+|trend|improv\w+|drop\w*|increas\w+|decreas\w+|why)\b", re.I)
_OVERALL = re.compile(r"\b(how (are|is|did)|performance|summary|overview|working|test next|total|spend|spent|leads?|"
                      r"conversions?|cpl|cost|ctr|cpc|cpm|impressions|clicks|results?|doing|why|compare)\b", re.I)


_RANKING_METRIC = (
    "based on", "rank(?:ed|ing)? by", "sort(?:ed|ing)? by",
    "highest to lowest", "lowest to highest",
    "highest", "lowest", "most", "least", "fewest", "by",
)


def _metric_at_start(fragment: str) -> str | None:
    """The metric a ranking phrase names. Later words, such as columns to display, do not count."""
    fragment = re.sub(r"^(?:the|their|our|a|an)\s+", "", fragment.strip())
    return next((metric for metric, pattern in _METRIC_WORDS if re.match(pattern, fragment)), None)


def _primary_ranking_metric(low: str) -> str | None:
    for intro in _RANKING_METRIC:
        match = re.search(rf"\b(?:{intro})\s+(.+)", low)
        found = _metric_at_start(match.group(1)) if match else None
        if found:
            return found
    return None


def _explicit_metric(low: str) -> str | None:
    """A ranking phrase names the metric. Otherwise the first metric word in the question does."""
    return _primary_ranking_metric(low) or next(
        (metric for metric, pattern in _METRIC_WORDS if re.search(pattern, low)), None)


def _stated_order(low: str) -> str | None:
    """'Highest to lowest' is one descending order, not a request for both extremes."""
    if re.search(r"\bhighest to lowest\b", low):
        return "desc"
    if re.search(r"\blowest to highest\b", low):
        return "asc"
    return None


def _period_note(low: str) -> str | None:
    """A range of two months is not one of the periods the calculations support."""
    if len(_MONTH_WORD.findall(low)) >= 2 and re.search(r"\b(between|from)\b", low) and re.search(r"\b(and|to)\b", low):
        return ("I look at one period at a time: yesterday, last 7 days, last 14 days, or a single month. "
                "Which one should I use?")
    return None


def _pointed_name(low: str) -> str | None:
    match = _POINTED.search(low)
    if not match:
        return None
    name = match.group(1).strip()
    if name in {"each", "every", "all", "this", "that", "my", "our", "a", "an", "any"}:
        return None
    return name


def _missing_name(name: str) -> str:
    return (f'I can\'t find a campaign, ad set, or ad matching "{name}". '
            "Use the name as it appears in Meta, or ask which campaigns or ads to compare.")


def _unnamed_pointer(low: str) -> str | None:
    """A singular campaign or ad was mentioned, and the question is not a list or ranking."""
    if re.search(r"\b(which|list|all|compare|best|worst|top|highest|lowest|most|least)\b", low):
        return None
    if re.search(r"\b(campaigns|ads|ad ?sets)\b", low):
        return None
    if re.search(r"\b(this|that|my|our|an) ad\b|\bthe ad\b", low):
        return ("Which ad do you mean? Use its name, or ask which ads have the highest CTR "
                "or the lowest cost per conversion.")
    if re.search(r"\b(this|that|my|our) campaign\b|\bthe campaign\b", low):
        return "Which campaign do you mean? Use its name, or ask which campaigns are performing best."
    if re.search(r"\b(this|that|my|our) ad ?set\b|\bthe ad ?set\b", low):
        return "Which ad set do you mean? Use its name, or ask which ad sets are the most expensive."
    return None


def _direct_label(low: str, metric: str, worst: bool) -> str | None:
    if not _RANKING_WORD.search(low):
        return None
    names = {"cpl": "cost per conversion", "ctr": "CTR", "cpc": "CPC", "cpm": "CPM", "cvr": "conversion rate",
             "conversions": "conversions", "spend": "spend", "impressions": "impressions", "hook_rate": "hook rate"}
    name = names.get(metric, metric)
    if worst:
        return f"Highest {name}" if metric in insights.LOWER_IS_BETTER else f"Lowest {name}"
    return f"Lowest {name}" if metric in insights.LOWER_IS_BETTER else f"Highest {name}"


def _rank_limit(low: str) -> int | None:
    """A requested result count. A number of days, weeks or months is a period, not a count."""
    match = re.search(r"\b(?:top|best|first|bottom|show|list)\s+(\d{1,2})\b"
                      r"|\b(\d{1,2})\s+(?:campaigns?|ads?|ad ?sets?|creatives?|accounts?)\b", low)
    if not match:
        return None
    raw = next(group for group in match.groups() if group)
    if re.search(rf"\b{raw}\s*(?:day|week|month)s?\b", low):
        return None
    count = int(raw)
    return count if 1 <= count <= 50 else None


def _requested_columns(low: str) -> tuple[str, ...]:
    columns = []
    if re.search(r"\bimpressions?\b", low):
        columns.append("impressions")
    if re.search(r"\bclicks?\b", low):
        columns.append("clicks")
    return tuple(columns)


def _special_kind(low: str) -> str | None:
    """Fatigue and budget phrasings that the short matcher skips once a campaign is named."""
    if re.search(r"\b(burn(?:t|ed|ing)? out|wearing out|worn out|fatigu\w*|declining)\b", low):
        return "fatigue"
    if re.search(r"\b(reallocat\w*|shift(?:ing)?(?: the)? spend|move(?: the)? spend)\b", low):
        return "budget"
    return None


def _wants_format(low: str) -> bool:
    if re.search(r"\b(retention|watch\w*|completion|drop[- ]?off|funnel)\b", low):
        return False
    images, videos = re.search(r"\bimages?\b", low), re.search(r"\bvideos?\b", low)
    if images and videos:
        return True
    if re.search(r"\bformats?\b", low):
        return True
    return bool(re.search(r"\bhow many\b", low) and (images or videos))


def _format_answer(db: Session, period: Period, rows: list) -> Answer:
    parts = quick._formats(db, rows)
    if not parts:
        return Answer(f"No image or video delivery from {period}, so formats can't be compared.")
    return Answer("\n\n".join([f"## Image and video performance", str(period), *parts]))


def _save_idea(db: Session, text: str) -> Answer:
    title = text.strip()[:300]
    if db.scalar(select(Recommendation.id).where(Recommendation.title == title, Recommendation.status == "open")):
        return Answer("That idea is already on the Dashboard.")
    db.add(Recommendation(title=title, detail="Saved from the chat.", category="test",
                          is_sample=sample_data.present(db)))
    return Answer("Saved. It is listed under **Things to try** on the Dashboard.")


def _from_quick(db: Session, intent: quick.Intent, since: date | None = None, until: date | None = None) -> Answer:
    body, cards, _ = quick.answer(db, intent, since, until)
    return Answer(body, _cards(db, [{**c, "has_file": True} for c in cards]))


def answer(db: Session, question: str, today: date | None = None, chat_id: int | None = None) -> Answer:
    text = " ".join(question.split())[:500]
    low = text.lower()
    if idea := re.match(r"save (?:idea|recommendation)\s*:\s*(.+)", text, re.I):
        return _save_idea(db, idea.group(1))
    if re.fullmatch(r"(hi|hello|hey|help|what can you do\??)[!. ]*", low):
        return Answer(HELP.replace("I could not tell what to look at, so I have not guessed. ", ""))
    if note := _period_note(low):
        return Answer(note)

    period = parse_period(low, today)
    rows = metrics.load_rows(db, period.since, period.until)
    previous = period.previous
    earlier = metrics.load_rows(db, previous.since, previous.until)
    if not rows:
        return Answer(f"There is no ad data from {period}. Connect Meta on the **Config** page, then type `sync`.")

    intent = quick.match(text)
    if intent and intent.kind in ("fatigue", "budget", "format"):
        return _from_quick(db, intent)
    # The short matcher steps aside when the question names a campaign. These still mean fatigue or budget.
    if intent is None and (kind := _special_kind(low)):
        pointed = _pointed_name(low)
        if pointed and named(rows, text) is None:
            return Answer(_missing_name(pointed))
        return _from_quick(db, quick.Intent(kind, period.days), period.since, period.until)

    explicit = _explicit_metric(low)
    metric = explicit or "spend"
    worst = bool(_WORST.search(low))
    # "From highest to lowest conversions" states descending conversions. The word "highest"
    # inside it is not a request for the highest cost per conversion.
    stated = _stated_order(low)
    if stated == "desc":
        worst = metric in insights.LOWER_IS_BETTER
    elif stated == "asc":
        worst = metric not in insights.LOWER_IS_BETTER
    elif metric in insights.LOWER_IS_BETTER and re.search(r"\b(highest|most)\b", low):
        worst = True
    elif metric not in insights.LOWER_IS_BETTER and metric != "spend" and re.search(r"\b(lowest|least|fewest)\b", low):
        worst = True
    for name, pattern in _BREAKDOWN_WORDS:
        if re.search(pattern, low) and not re.search(r"\b(ad ?sets?|campaigns?)\b", low):
            return breakdown(db, name, period)
    if re.search(r"\b(retention|watch\w*|completion|drop[- ]?off)\b", low):
        return funnel(db, period, video_only=True)
    if re.search(r"\bfunnel|landing page\b", low):
        return funnel(db, period, video_only=False)

    found = named(rows, text)
    if _wants_format(low):
        pointed = _pointed_name(low)
        if found is None and pointed:
            return Answer(_missing_name(pointed))
        return _format_answer(db, period, found[2] if found else rows)
    if found is None and (pointer := _unnamed_pointer(low)):
        return Answer(pointer)
    if found:
        kind, title, own = found
        keys = {r.ad.id for r in own}
        before = [r for r in earlier if r.ad.id in keys]
        result = totals(db, period, own, before, clean(title, 120), focus=explicit)
        if kind == "ad" and re.search(r"\b(why|poor(?:ly)?|under[- ]?perform\w*)\b", low):
            own_total, other_total = _total(db, own), _total(db, [r for r in rows if r.ad.id not in keys])
            if own_total:
                label, reason = verdict(db, own_total, other_total)
                result = Answer(result.body + f"\n\n**Compared with the other ads:** {label}. {reason}", result.cards)
        if kind != "ad" and len(keys) > 1:
            detail = grouped(db, period, own, before, "ad", "spend", False)
            result = Answer(result.body + "\n\n" + detail.body, result.cards)
        return result

    plural = (("campaign", r"\bcampaigns?\b"), ("adset", r"\bad ?sets?\b"), ("account", r"\baccounts?\b"),
              ("ad", r"\bads?\b"), ("creative", r"\bcreatives?\b"))
    dimension = next((d for d, p in plural if re.search(p, low)), None)
    if dimension and (dimension != "ad" or worst or re.search(r"\b(compare|best|top|which|list|rank|highest|lowest)\b", low)):
        # "Best" with no named metric still means lowest cost per conversion. An explicit metric wins.
        if explicit is None and (worst or re.search(r"\b(best|top)\b", low)):
            metric = "cpl"
        if intent and intent.kind == "weak" and dimension in ("ad", "creative") and metric == "cpl":
            return _from_quick(db, quick.Intent("weak", period.days))
        if intent and intent.kind in ("cpl", "ctr") and dimension == "creative":
            return _from_quick(db, intent)
        return grouped(db, period, rows, earlier, dimension, metric, worst,
                       _direct_label(low, metric, worst), _rank_limit(low), _requested_columns(low))

    if intent and intent.kind in ("weak", "cpl", "ctr") and not _COMPARE.search(low) and not _EXPLAIN.search(low):
        return _from_quick(db, intent)

    if intent or explicit or _OVERALL.search(low) or _CHANGE.search(low):
        result = totals(db, period, rows, earlier, "How the ads are doing", focus=explicit)
        by_campaign = grouped(db, period, rows, earlier, "campaign", "spend", False)
        return Answer(result.body + "\n\n" + by_campaign.body)

    return Answer(HELP)


# --- notes added under reports -----------------------------------------------

def period_advice(db: Session, since: date, until: date) -> str:
    period = Period(since, until)
    rows = metrics.load_rows(db, since, until)
    earlier = _by_currency(metrics.load_rows(db, period.previous.since, period.previous.until))
    parts = []
    for currency, own in _by_currency(rows).items():
        lines = diagnose(_total(db, own), _total(db, earlier.get(currency, [])))
        parts.append(f"**{currency}**\n\n" + "\n".join(lines))
    return "### What changed and why\n\n" + "\n\n".join(parts) if parts else ""


def ad_advice(data: dict) -> str:
    """Rules of thumb from one ad's figures against the other ads. Ideas to test, not facts."""
    ideas = []
    for entry in data["currencies"]:
        own, others = entry["total"], entry["other_ads"] or {}

        def behind(key: str) -> bool:
            return bool(own.get(key) is not None and others.get(key) and own[key] < others[key] * 0.8)

        if behind("hook_rate"):
            ideas.append("Fewer people stay past 3 seconds than on other ads: try a stronger opening.")
        if behind("ctr"):
            ideas.append("Fewer people click: try a clearer offer, headline or call to action.")
        elif behind("cvr"):
            ideas.append("People click but do not convert: check that the form or landing page matches the ad.")
        recent, before = entry["last_7_days"], entry["previous_7_days"]
        if recent and before and recent.get("ctr") is not None and before.get("ctr"):
            if recent["ctr"] < before["ctr"] * 0.8:
                ideas.append("CTR fell in the last 7 days: prepare a fresh version before it wears out.")
        if entry["verdict"] == "Winner":
            ideas.append("It beats the other ads: test a small budget increase and a variation of its hook.")
    if not ideas:
        return ""
    return "### Ideas to test\n\n" + "\n".join(f"- {i}" for i in dict.fromkeys(ideas))
