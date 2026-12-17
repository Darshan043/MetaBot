"""Fixed tables for the most common questions, calculated by code."""

import re
from dataclasses import dataclass
from datetime import date

from sqlalchemy.orm import Session

from . import ad_report, insights, metrics

MAX_LENGTH = 100  # longer questions are read more carefully by answers.py
DEFAULT_DAYS = 30


@dataclass
class Intent:
    kind: str  # format | cpl | ctr | fatigue | budget | weak | overview
    days: int = DEFAULT_DAYS


_PATTERNS = (
    ("format", r"\b(images?\b.*\bvideos?|videos?\b.*\bimages?|by format|formats?)\b"),
    ("fatigue", r"\b(fatigue|fatigued|declining)\b"),
    ("budget", r"\bbudget\b"),
    ("cpl", r"\b(cpl|cost per (lead|conversion|result))\b"),
    ("ctr", r"\b(ctr|click[- ]?through)\b"),
    ("weak", r"\b(under[- ]?perform\w*|worst|weakest|(poor(ly)?|low)[- ]perform\w*|bottom (ads|creatives))\b"),
    ("overview", r"\b(what(?:'s| is) (not )?working|test next|performance summary|how are (we|the ads) doing|"
                 r"top (performing )?(ads|creatives)|best (ads|creatives))\b"),
)
# Words that narrow a question to something these fixed tables cannot answer.
_SPECIFIC = re.compile(r"\b(campaign|ad ?set|audience|country|yesterday|today|since|between|jan|feb|mar|apr|may|"
                       r"june?|july?|aug|sep|oct|nov|dec)\w*\b|[A-Za-z]+[-_]\d{3,}", re.IGNORECASE)


def match(text: str) -> Intent | None:
    question = " ".join(text.split())
    if len(question) > MAX_LENGTH or _SPECIFIC.search(question):
        return None
    for kind, pattern in _PATTERNS:
        if re.search(pattern, question, re.IGNORECASE):
            days = re.search(r"\b(?:last|past)\s+(\d{1,3})\s+days?\b", question, re.IGNORECASE)
            if re.search(r"\b(last|past|this)\s+week\b", question, re.IGNORECASE):
                return Intent(kind, 7)
            return Intent(kind, max(1, int(days.group(1))) if days else DEFAULT_DAYS)
    return None


def _creative_rows(groups: list[dict], currency: str) -> str:
    return ad_report.table(["Creative", "Spend", "CTR", "Conversions", "Cost per conversion"], [[
        ad_report.clean(g["label"], 70), ad_report.money(g["spend"], currency), ad_report.number(g["ctr"], "%"),
        ad_report.number(g["conversions"]), ad_report.money(g["cpl"], currency)] for g in groups])


def _formats(db: Session, rows: list) -> list[str]:
    parts = []
    for currency in sorted({r.account.currency for r in rows}):
        groups = metrics.aggregate(db, [r for r in rows if r.account.currency == currency], "format")
        parts.append(ad_report.table(
            ["Format", "Ads", "Spend", "CTR", "Conversions", "Cost per conversion", "Hook rate"],
            [[g["label"], str(g["ad_count"]), ad_report.money(g["spend"], currency), ad_report.number(g["ctr"], "%"),
              ad_report.number(g["conversions"]), ad_report.money(g["cpl"], currency),
              ad_report.number(g["hook_rate"], "%")] for g in groups]))
        by_name = {g["key"]: g for g in groups}
        image, video = by_name.get("image"), by_name.get("video")
        parts.append(
            f"{image['ad_count'] if image else 0} image ad(s) and {video['ad_count'] if video else 0} "
            "video ad(s) delivered in this period."
        )
        if not image or not video:
            parts.append("Both an image and a video creative are needed to compare formats.")
            continue
        for metric, name, lower_is_better in (("ctr", "CTR", False), ("cpl", "cost per conversion", True)):
            if not (insights.meets_minimum(db, image, metric) and insights.meets_minimum(db, video, metric)
                    and image[metric] and video[metric]):
                parts.append(f"- Not enough data to compare {name}.")
                continue
            difference = (video[metric] - image[metric]) / image[metric] * 100
            better = "video" if (difference < 0) == lower_is_better else "image"
            word = "higher" if difference > 0 else "lower"
            parts.append(f"- Video {name} is {abs(difference):.0f}% {word} than image ({better} is ahead).")
        if "unknown" in by_name or "mixed" in by_name:
            parts.append("_Some ads have no linked creative or several formats; they are listed separately._")
    return parts


def _ranking(db: Session, rows: list, metric: str) -> tuple[list[str], list[dict]]:
    parts, shown = [], []
    groups = metrics.aggregate(db, rows, "creative")
    result = insights.rank(db, groups, metric, 5)
    name = "cost per conversion" if metric == "cpl" else "CTR"
    for ranking in result["rankings"]:
        parts.append(f"**Best {name}**\n\n" + _creative_rows(ranking["top"], ranking["currency"]))
        if ranking["bottom"]:
            parts.append(f"**Weakest {name}**\n\n" + _creative_rows(ranking["bottom"], ranking["currency"]))
        shown += ranking["top"][:3]
    minimum = result["minimums"]
    needs = f"{minimum['impressions']:,} impressions"
    if minimum["conversions"]:
        needs += f" and {minimum['conversions']} conversions"
    if not result["rankings"]:
        parts.append(f"No creative has enough data yet (needs {needs}).")
    elif result["excluded_low_data"]:
        parts.append(f"_{result['excluded_low_data']} left out for having fewer than {needs}._")
    return parts, shown


def _weak(db: Session, rows: list) -> tuple[list[str], list[dict]]:
    """Only the creatives at the bottom, by click-through rate and by cost per conversion."""
    parts, shown = [], {}
    groups = metrics.aggregate(db, rows, "creative")
    for metric, name in (("ctr", "click-through rate"), ("cpl", "cost per conversion")):
        # The weaker half, at most five, so a short list still names its weakest.
        result = insights.rank(db, groups, metric, max(1, len(groups)))
        found = [{**r, "bottom": r["top"][::-1][:min(5, len(r["top"]) // 2)]} for r in result["rankings"]]
        found = [r for r in found if r["bottom"]]
        for ranking in found:
            heading = f"**Weakest by {name} ({ranking['currency']})**"
            parts.append(heading + "\n\n" + _creative_rows(ranking["bottom"], ranking["currency"]))
            shown.update({g["key"]: g for g in ranking["bottom"][:3]})
        if not found:
            parts.append(f"Not enough creatives with enough data to name the weakest by {name}.")
    return parts, list(shown.values())


def answer(db: Session, intent: Intent, since: date | None = None,
           until: date | None = None) -> tuple[str, list[dict], str]:
    """Return (Markdown answer, creative cards, facts for optional commentary)."""
    if since is None or until is None:
        since, until = metrics.default_range(intent.days)
    rows = metrics.load_rows(db, since, until)
    if not rows:
        return (f"There is no ad data from {since.isoformat()} to {until.isoformat()}, so there is nothing to "
                "analyse yet. Connect Meta on the **Config** page, then type `sync`.", [], "")
    period = f"{since.isoformat()} to {until.isoformat()}"

    if intent.kind == "overview":
        body, facts = ad_report.period(db, f"{intent.days}-day", since, until)
        return body, [], facts

    cards: list[dict] = []
    if intent.kind == "format":
        title, parts = "Image and video performance", _formats(db, rows)
    elif intent.kind in ("cpl", "ctr"):
        title = "Creatives ranked"
        parts, shown = _ranking(db, rows, intent.kind)
        cards = [{"asset_id": g["asset_id"], "label": g["label"], "format": g.get("format", "")}
                 for g in shown if g.get("has_file")]
    elif intent.kind == "weak":
        title = "Underperforming creatives"
        parts, shown = _weak(db, rows)
        cards = [{"asset_id": g["asset_id"], "label": g["label"], "format": g.get("format", "")}
                 for g in shown if g.get("has_file")]
    elif intent.kind == "fatigue":
        found = insights.detect_fatigue(db, until)
        title, period = "Creative fatigue", f"week to {until.isoformat()}"
        parts = [f"- **{ad_report.clean(f['label'], 70)}**: CTR down {f['ctr_drop_pct']}% "
                 f"({f['ctr_baseline']}% to {f['ctr_recent']}%) while daily frequency rose "
                 f"{f['frequency_baseline']} to {f['frequency_recent']}. Test a new hook or visual."
                 for f in found[:8]] or ["No creative meets the fatigue rule."]
    else:
        result = insights.budget_suggestions(db, since, until)
        title = "Budget ideas"
        parts = [f"- {ad_report.clean(s['campaign'], 60)}: test moving "
                 f"{ad_report.money(s['suggested_test_amount'], s['currency'])} from "
                 f"**{ad_report.clean(s['shift_from']['label'], 50)}** to "
                 f"**{ad_report.clean(s['shift_to']['label'], 50)}** "
                 f"({s['cpl_gap_pct']}% cheaper per conversion)." for s in result["suggestions"][:5]]
        parts = (parts + [f"_{result['caveat']}_"]) if parts else [
            "No campaign has two ad sets with enough conversions and a clear cost difference."]
    return "\n\n".join([f"## {title}", f"{period}. Calculated directly from your data.", *parts]), cards, ""
