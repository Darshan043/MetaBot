"""Reports whose numbers, tables and verdicts are all written by code."""

import re
from datetime import date, timedelta
from typing import Any

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from ..models import Ad, AdAsset, Asset, CreativeAnalysis, CreativeFolder, DailyInsight
from . import hybrid_analysis, insights, metrics

BETTER, WORSE = 0.85, 1.15


class ReportError(RuntimeError):
    pass


def resolve(db: Session, reference: str) -> dict:
    """Find the ads meant by a ref code, an ad ID or part of an ad name."""
    reference = reference.strip().strip("\"'")
    if not reference:
        raise ReportError("Say which ad, for example: report FZ-0001")
    accounts = metrics.active_account_ids(db)
    query = select(Ad).where(Ad.account_id.in_(accounts))

    folder = db.get(CreativeFolder, reference.upper()) or db.get(CreativeFolder, reference)
    if folder:
        ads = list(db.scalars(query.where(Ad.id.in_(
            select(AdAsset.ad_id).join(Asset, Asset.id == AdAsset.asset_id)
            .where(Asset.ref_code == folder.code)))))
        assets = list(db.scalars(select(Asset).where(Asset.ref_code == folder.code, Asset.source == "folder")
                                 .order_by(Asset.id)))
        return {"label": folder.code, "ads": ads, "assets": assets}

    ads = list(db.scalars(query.where(Ad.id == reference)))
    if not ads:
        ads = list(db.scalars(query.where(func.lower(Ad.name).contains(reference.lower(), autoescape=True))))
    if not ads:
        raise ReportError(f"No ad or creative folder matches \"{reference}\".")
    links = db.execute(select(AdAsset.ad_id, Asset).join(Asset, Asset.id == AdAsset.asset_id)
                       .where(AdAsset.ad_id.in_([a.id for a in ads]))).all()
    assets = {asset.id: asset for _, asset in links}
    creatives = {metrics.primary_asset([a for ad_id, a in links if ad_id == ad.id]) for ad in ads}
    if len(ads) > 1 and (None in creatives or len(creatives) > 1):
        names = "; ".join(a.name for a in ads[:6])
        raise ReportError(f"\"{reference}\" matches {len(ads)} ads with different creatives: {names}. "
                          "Use a longer name, the ad ID or the ref code.")
    return {"label": ads[0].name if len(ads) == 1 else reference, "ads": ads, "assets": list(assets.values())}


# --- facts -------------------------------------------------------------------

def _total(db: Session, rows: list) -> dict | None:
    result = metrics.aggregate(db, rows)
    return result[0] if result else None


def verdict(db: Session, own: dict | None, others: dict | None) -> tuple[str, str]:
    """Return (verdict, reason). Compared with the other ads in the same account and period."""
    if not own or not insights.meets_minimum(db, own, "ctr"):
        return "Not enough data", "The ad has not reached the minimum impressions set on the Config page."
    if not others or not insights.meets_minimum(db, others, "ctr"):
        return "No comparison yet", "There are not enough other ads in this period to compare with."
    if insights.meets_minimum(db, own, "cpl") and own["cpl"] and others["cpl"]:
        ratio, name = own["cpl"] / others["cpl"], "cost per conversion"
        change = (1 - ratio) * 100
        phrase = f"{name} is {abs(change):.0f}% {'lower' if change > 0 else 'higher'} than other ads"
    elif own["ctr"] is not None and others["ctr"]:
        ratio = others["ctr"] / own["ctr"] if own["ctr"] else 99
        change = (own["ctr"] - others["ctr"]) / others["ctr"] * 100
        phrase = (f"CTR is {abs(change):.0f}% {'higher' if change > 0 else 'lower'} than other ads "
                  "(too few conversions to judge cost)")
    else:
        return "No comparison yet", "The needed figures are missing."
    label = "Winner" if ratio <= BETTER else "Underperforming" if ratio >= WORSE else "Average"
    return label, phrase


def facts(db: Session, reference: str) -> dict:
    target = resolve(db, reference)
    ad_ids = [a.id for a in target["ads"]]
    first, last = db.execute(select(func.min(DailyInsight.day), func.max(DailyInsight.day))
                             .where(DailyInsight.ad_id.in_(ad_ids))).one()
    result: dict[str, Any] = {
        "label": target["label"],
        "ads": [{"id": a.id, "name": a.name, "status": a.status} for a in target["ads"]],
        "creative": [], "since": None, "until": None, "currencies": [],
    }
    for asset in target["assets"]:
        analysis = db.get(CreativeAnalysis, asset.id)
        result["creative"].append({
            "asset_id": asset.id, "format": asset.kind, "headline": asset.headline, "cta": asset.cta,
            "analysis_status": asset.analysis_status, "analysis": analysis.data if analysis else None,
            "has_file": bool(asset.file_path),
        })
    if first is None:
        return result

    result["since"], result["until"] = first.isoformat(), last.isoformat()
    rows = metrics.load_rows(db, first, last, ad_ids=ad_ids)
    everyone: dict[str, list] = {}
    account_rows = [r for account in {a.account_id for a in target["ads"]}
                    for r in metrics.load_rows(db, first, last, account_id=account)]
    for row in account_rows:
        everyone.setdefault(row.account.currency, []).append(row)

    for currency in sorted({r.account.currency for r in rows}):
        own_rows = [r for r in rows if r.account.currency == currency]
        other_rows = [r for r in everyone.get(currency, []) if r.ad.id not in ad_ids]
        own, others = _total(db, own_rows), _total(db, other_rows)
        # The latest 7 days of this ad's own delivery, against the 7 before.
        latest = max(r.insight.day for r in own_rows)
        recent_from = latest - timedelta(days=6)
        recent = _total(db, [r for r in own_rows if r.insight.day >= recent_from])
        earlier = _total(db, [r for r in own_rows
                              if recent_from - timedelta(days=7) <= r.insight.day < recent_from])
        label, reason = verdict(db, own, others)
        result["currencies"].append({
            "currency": currency, "total": own, "other_ads": others, "verdict": label, "reason": reason,
            "last_7_days": recent, "previous_7_days": earlier, "latest_day": latest.isoformat(),
            "by_ad": metrics.aggregate(db, own_rows, "ad"),
        })
    return result


# --- rendering -----------------------------------------------------------------

def money(value: float | None, currency: str) -> str:
    if value is None:
        return "–"
    return f"{'₹' if currency == 'INR' else currency + ' '}{value:,.2f}"


def number(value: float | None, suffix: str = "") -> str:
    if value is None:
        return "–"
    text = f"{value:,.2f}".rstrip("0").rstrip(".") if isinstance(value, float) else f"{value:,}"
    return text + suffix


def clean(text: str, limit: int = 200) -> str:
    """Short labels inside a Markdown table. A pipe or a newline would break the row."""
    return " ".join(str(text).split()).replace("|", "/")[:limit]


def plain(text: str) -> str:
    """Analysis text with whitespace collapsed. Words and timestamps are not shortened."""
    return " ".join(str(text).split())


def table(header: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    return "\n".join(lines + ["| " + " | ".join(row) + " |" for row in rows])


METRIC_ROWS = (
    ("Spend", "spend", "money"), ("Impressions", "impressions", ""), ("Clicks", "clicks", ""),
    ("CTR", "ctr", "%"), ("CPC", "cpc", "money"), ("CPM", "cpm", "money"),
    ("Conversions", "conversions", ""), ("Cost per conversion", "cpl", "money"),
    ("Hook rate (3s views)", "hook_rate", "%"), ("Hold rate (ThruPlay)", "hold_rate", "%"),
)


def _metric_table(currency: str, columns: list[tuple[str, dict | None]]) -> str:
    rows = []
    for label, key, kind in METRIC_ROWS:
        values = [(group or {}).get(key) for _, group in columns]
        if all(v is None for v in values):
            continue
        rows.append([label, *[money(v, currency) if kind == "money" else number(v, kind) for v in values]])
    return table(["Measure", *[title for title, _ in columns]], rows)


_IMPORTANT_FIELDS = frozenset({
    "hook_description", "hook_effectiveness", "product_or_service", "target_audience",
    "main_message", "visual_analysis", "visual_evidence", "branding_analysis",
    "speech_analysis", "message_consistency", "cta_text", "cta_analysis",
    "on_screen_text", "transcript", "audio_evidence", "strengths", "weaknesses",
    "improvements", "recommendations", "limitations", "combined_interpretation",
    "uncertainty_and_limitations",
})


def _presented_field(key: str, value, *, include_opportunity_reference: bool = True) -> str:
    if isinstance(value, list):
        parts = [hybrid_analysis.present_report_text(key, str(item)) for item in value if str(item).strip()]
        if key == "improvements":
            parts = hybrid_analysis.collapse_references(parts, keep_reference=include_opportunity_reference)
        elif key == "recommendations":
            parts = hybrid_analysis.collapse_references(parts, keep_reference=include_opportunity_reference)
        return "; ".join(part for part in parts if part.strip())
    text = hybrid_analysis.present_report_text(key, _creative_text(value))
    if key in {"improvements", "recommendations"}:
        parts = hybrid_analysis.collapse_references([text], keep_reference=include_opportunity_reference)
        return "; ".join(parts)
    return text


def _creative_text(value) -> str:
    """The stored analysis, in full. The chat message has no character cap, and the pane scrolls."""
    if isinstance(value, list):
        return "; ".join(plain(item) for item in value if str(item).strip())
    if not value and value != 0:
        return ""
    return plain(value)


def _audit_lines(audit) -> list[str]:
    """The action audit, in full. Older reports without it stay unchanged."""
    if not isinstance(audit, dict):
        return []
    lines = ["", "### Action-ready audit"]
    brand = _report_brand(audit)
    lines.append(hybrid_analysis.neutral_claim(hybrid_analysis.guard_presented_brand(
        plain(str(audit.get("overall_assessment") or "Insufficient evidence.")), brand,
    )))
    opportunities = audit.get("opportunities") if isinstance(audit.get("opportunities"), list) else []
    opportunity_titles = {
        plain(str(item.get("title") or "")).casefold()
        for item in opportunities if isinstance(item, dict) and item.get("title")
    }
    raw_top = audit.get("top_actions") if isinstance(audit.get("top_actions"), list) else []
    raw_top = [
        item for item in raw_top
        if plain(str(item.get("title") or "") if isinstance(item, dict) else str(item)).casefold()
        not in opportunity_titles
    ]
    top = _top_action_lines(raw_top, brand)
    heading = hybrid_analysis.action_heading(len(top))
    if top:
        lines.append(plain(str(heading)))
    elif opportunities:
        lines.append("No verified priority action. Optional opportunities are listed below.")
    else:
        lines.append(plain(str(heading)))
    if top:
        lines.extend(top)
    lines.extend(["", format_labeled_line(
        "Strongest element",
        hybrid_analysis.neutral_claim(plain(str(audit.get("strongest_element") or ""))),
    )])
    weakness = plain(str(audit.get("biggest_verified_weakness") or "No verified weakness established."))
    if re.fullmatch(r"no verified weakness was established\.?", weakness, re.IGNORECASE):
        weakness = "No verified weakness established."
    lines.extend(["", format_labeled_line("Biggest verified weakness", weakness)])
    limits = audit.get("limitations") if isinstance(audit.get("limitations"), list) else []
    lines.extend(["", format_labeled_line(
        "Limitations",
        "\n".join(plain(str(item)).strip() for item in limits if str(item).strip()),
    )])
    note = audit.get("performance_note") or (
        "Campaign metrics are linked to this creative. This reading does not attribute results to the video."
        if audit.get("performance_data_linked") else
        "Campaign performance data is not reliably linked to this creative reading."
    )
    lines.extend(["", "**Campaign performance**", "", plain(str(note))])
    sections = (
        ("Evidence-backed findings", "findings", "No evidence-backed finding was established."),
        ("Uncertainty — not a verified defect", "uncertainties", "No uncertainty was recorded separately from defects."),
        ("Creative opportunities — suggestions to test", "opportunities", "No suggestion to test was established."),
        ("Business context required", "business_context", "No missing business context was recorded."),
    )
    for title, key, empty in sections:
        rows = audit.get(key)
        if key == "uncertainties" and not isinstance(rows, list):
            continue
        lines.extend(["", f"**{title}**"])
        if not rows:
            lines.append(f"- {empty}")
            continue
        for item in rows:
            if not isinstance(item, dict):
                continue
            priority = plain(str(item.get("priority") or "Low"))
            name = hybrid_analysis.guard_presented_brand(plain(str(item.get("title") or "")).strip(), brand)
            action = hybrid_analysis.guard_presented_brand(plain(str(item.get("action") or "")).strip(), brand)
            if (not name and not action) or hybrid_analysis.placeholder_instruction(f"{name} {action}"):
                continue
            lines.append(f"- Priority: {priority}")
            if name:
                lines.append(f"  Title: {name}")
            for label, field in (
                ("Evidence", "evidence"), ("Observed finding", "observed_finding"),
                ("Why it matters", "why_it_matters"), ("Recommended action", "action"),
                ("Expected benefit", "expected_benefit"), ("Confidence", "confidence"),
                ("Validation", "validation"),
            ):
                value = item.get("action") if field == "action" else item.get(field)
                lines.append(f"  - **{label}:** {hybrid_analysis.guard_presented_brand(plain(str(value or 'Insufficient evidence.')), brand)}")
    return lines


def format_labeled_line(label: str, value: str) -> str:
    """Render a label as a heading above its value in Markdown."""
    body = (value or "").strip() or "None."
    return f"**{label}**\n\n{body}"


def hybrid_action_heading(count: int) -> str:
    return hybrid_analysis.action_heading(count)


def _report_brand(audit: dict) -> str:
    blob = " ".join(str(audit.get(name) or "") for name in ("overall_assessment", "strongest_element"))
    match = re.search(r"\b(FACEVIZ|FaceViz)\b", blob)
    return match.group(1) if match else ""


def _action_count(raw) -> int:
    count = 0
    for item in raw or []:
        if isinstance(item, str):
            if item.strip() and not hybrid_analysis.placeholder_instruction(item):
                count += 1
        elif isinstance(item, dict):
            blob = f"{item.get('title') or ''} {item.get('action') or ''}"
            if blob.strip() and not hybrid_analysis.placeholder_instruction(blob):
                count += 1
    return count


def _top_action_lines(raw, brand: str = "") -> list[str]:
    lines = []
    for item in raw or []:
        if isinstance(item, str):
            title = hybrid_analysis.guard_presented_brand(plain(item).strip(), brand)
            if not title or re.match(r"^(?:Critical|High|Medium|Low)[A-Z]", title) or hybrid_analysis.placeholder_instruction(title):
                continue
            lines.append(f"- {title}")
            continue
        if not isinstance(item, dict):
            continue
        priority = plain(str(item.get("priority") or "")).strip()
        title = hybrid_analysis.guard_presented_brand(plain(str(item.get("title") or "")).strip(), brand)
        action = hybrid_analysis.guard_presented_brand(plain(str(item.get("action") or "")).strip(), brand)
        if (not title and not action) or hybrid_analysis.placeholder_instruction(f"{title} {action}"):
            continue
        block = []
        if priority:
            block.append(f"Priority: {priority}")
        if title:
            block.append(f"Title: {title}")
        lines.append("- " + "\n  ".join(block))
    return lines[:3]


def render(data: dict) -> str:
    parts = [f"## Ad report: {clean(data['label'])}"]
    if not data["ads"]:
        parts.append("**No ad in Meta carries this code yet.** Add the code to the ad name, then sync.")
    else:
        parts.append("\n".join(f"- {clean(a['name'])} ({a['status'].title() or 'Unknown'})"
                               for a in data["ads"][:10]))
    if data["ads"] and not data["currencies"]:
        parts.append("No performance data has been received for this ad yet.")

    for entry in data["currencies"]:
        currency = entry["currency"]
        parts.append(f"### Verdict: {entry['verdict']}\n{entry['reason'].capitalize()}. "
                     f"Data from {data['since']} to {data['until']}.")
        parts.append(_metric_table(currency, [("This ad", entry["total"])]
                                   + ([("Other ads", entry["other_ads"])] if entry["other_ads"] else [])))
        if entry["other_ads"]:
            parts.append("_Spend, impressions, clicks and conversions for \"Other ads\" are their combined totals._")
        if entry["previous_7_days"]:
            parts.append(f"### Last 7 days to {entry['latest_day']}")
            parts.append(_metric_table(currency, [("Last 7 days", entry["last_7_days"]),
                                                  ("Previous 7 days", entry["previous_7_days"])]))
        if len(entry["by_ad"]) > 1:
            parts.append("### By ad")
            parts.append(table(["Ad", "Spend", "CTR", "Conversions", "Cost per conversion"], [[
                clean(g["label"], 80), money(g["spend"], currency), number(g["ctr"], "%"),
                number(g["conversions"]), money(g["cpl"], currency)] for g in entry["by_ad"]]))

    parts.append("### Creative")
    if not data["creative"]:
        parts.append("No image or video is linked. Put it in a folder named with the ad's code.")
    for item in data["creative"]:
        analysis = item["analysis"]
        if not analysis:
            state = {"pending": "waiting for analysis", "waiting": "waiting for visual evidence",
                     "hybrid": "writing the report",
                     "analysing": "being analysed",
                     "failed": "analysis failed"}.get(item["analysis_status"], "not analysed")
            parts.append(f"- {item['format'].title()}: {state}.")
            continue
        lines = [f"**{item['format'].title()}** (read automatically; check it): {plain(analysis.get('summary', ''))}"]
        if analysis.get("preview_only"):
            lines.append("- This is a thumbnail preview, not a full video analysis.")
        emitted: set[str] = set()
        pending: list[str] = []
        for title, key in (("Hook", "hook_description"), ("Hook effectiveness", "hook_effectiveness"),
                           ("Hook type", "hook_type"), ("Style", "style"),
                           ("Pain point", "pain_point"), ("Positioning", "positioning"),
                           ("Product or service", "product_or_service"), ("Audience", "target_audience"),
                           ("Main message", "main_message"), ("Visuals", "visual_analysis"),
                           ("Visual evidence", "visual_evidence"),
                           ("Logo and branding", "branding_analysis"), ("Speech analysis", "speech_analysis"),
                           ("Message consistency", "message_consistency"),
                           ("Call to action", "cta_text"), ("Call to action analysis", "cta_analysis"),
                           ("Recognized on-screen text (OCR as recorded)", "on_screen_text"),
                           ("Recognized on-screen text (OCR as recorded)", "visible_text"),
                           ("Speech", "transcript"), ("Audio evidence", "audio_evidence"),
                           ("Strengths", "strengths"), ("Weaknesses", "weaknesses"),
                           ("Improvements", "improvements"), ("Recommendations", "recommendations"),
                           ("Limitations", "limitations"),
                           ("Combined interpretation", "combined_interpretation"),
                           ("Uncertainty and limitations", "uncertainty_and_limitations")):
            shown = _presented_field(
                key, analysis.get(key),
                include_opportunity_reference=not bool(analysis.get("action_audit")),
            )
            if shown:
                lines.append(f"- {title}: {shown}")
                emitted.add(title)
            elif key == "recommendations" and analysis.get("action_audit"):
                continue
            elif key in _IMPORTANT_FIELDS and title not in emitted and title not in pending:
                pending.append(title)
        for title in pending:
            if title not in emitted:
                lines.append(f"- {title}: Insufficient evidence.")
                emitted.add(title)
        lines.extend(_audit_lines(analysis.get("action_audit")))
        parts.append("\n".join(lines))
    return "\n\n".join(parts)


# --- period report -------------------------------------------------------------

def period(db: Session, kind: str, since: date, until: date) -> tuple[str, str]:
    """Return (Markdown report, short facts) across all selected accounts."""
    rows = metrics.load_rows(db, since, until)
    before_since, before_until = metrics.previous_range(since, until)
    if kind == "monthly":  # compare calendar months
        before_until = since - timedelta(days=1)
        before_since = before_until.replace(day=1)
    before = metrics.load_rows(db, before_since, before_until)
    parts = [f"## {kind.title()} report: {since.isoformat()} to {until.isoformat()}"]
    notes = []
    if not rows:
        return parts[0] + "\n\nNo performance data for this period.", ""

    for currency in sorted({r.account.currency for r in rows}):
        own = [r for r in rows if r.account.currency == currency]
        earlier = _total(db, [r for r in before if r.account.currency == currency])
        total = _total(db, own)
        columns = [("This period", total)] + ([("Previous", earlier)] if earlier else [])
        parts.append(_metric_table(currency, columns))
        notes.append(f"Totals: CTR {total['ctr']}% (previous {(earlier or {}).get('ctr')}), cost per conversion "
                     f"{total['cpl']} (previous {(earlier or {}).get('cpl')}) {currency}.")

        creatives = metrics.aggregate(db, own, "creative")
        parts.append("### Creatives")
        parts.append(table(["Creative", "Spend", "CTR", "Conversions", "Cost per conversion"], [[
            clean(g["label"], 80), money(g["spend"], currency), number(g["ctr"], "%"),
            number(g["conversions"]), money(g["cpl"], currency)] for g in creatives[:12]]))
        for metric, title in (("cpl", "cost per conversion"), ("ctr", "CTR")):
            for ranking in insights.rank(db, creatives, metric, 3)["rankings"]:
                best = ", ".join(f"{clean(g['label'], 60)} ({g[metric]})" for g in ranking["top"])
                worst = ", ".join(f"{clean(g['label'], 60)} ({g[metric]})" for g in ranking["bottom"])
                parts.append(f"- Best {title}: {best}" + (f"\n- Weakest {title}: {worst}" if worst else ""))
                notes.append(f"Best {title}: {best}. Weakest: {worst or 'none'}.")
        formats = metrics.aggregate(db, own, "format")
        if len(formats) > 1:
            parts.append("### Formats")
            parts.append(table(["Format", "Spend", "CTR", "Cost per conversion"], [[
                g["label"], money(g["spend"], currency), number(g["ctr"], "%"),
                money(g["cpl"], currency)] for g in formats]))
            notes.append("Formats: " + "; ".join(f"{g['label']} CTR {g['ctr']}%, cost {g['cpl']}" for g in formats))

    fatigue = insights.detect_fatigue(db, until)
    if fatigue:
        parts.append("### Fatigue\n" + "\n".join(
            f"- {clean(f['label'], 80)}: CTR down {f['ctr_drop_pct']}% with rising frequency" for f in fatigue[:5]))
        notes.append("Fatigue: " + ", ".join(clean(f["label"], 60) for f in fatigue[:3]))
    if kind != "daily":
        budget = insights.budget_suggestions(db, since, until)
        if budget["suggestions"]:
            parts.append("### Budget ideas (test before moving more)\n" + "\n".join(
                f"- {clean(s['campaign'], 60)}: try moving {money(s['suggested_test_amount'], s['currency'])} from "
                f"{clean(s['shift_from']['label'], 50)} to {clean(s['shift_to']['label'], 50)} "
                f"({s['cpl_gap_pct']}% cheaper per conversion)" for s in budget["suggestions"][:4]))
    return "\n\n".join(parts), "\n".join(notes)
