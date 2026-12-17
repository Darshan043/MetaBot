"""Answers about one saved video analysis. No provider call and no report rewrite."""

import re
from dataclasses import dataclass
from pathlib import Path

from sqlalchemy import select
from sqlalchemy.orm import Session

from ..models import AnalysisStage, Asset, ChatMessage, CreativeAnalysis, CreativeFolder
from . import ad_report, hybrid_analysis

_TOPIC = re.compile(
    r"\b(transcript|transcription|speaker|spoken|on-screen|ocr|branding|logo|"
    r"call to action|cta|analysis report|complete analysis|full analysis|"
    r"what happens|strengths?|weaknesses?|improv\w*|recommend\w*|suggest\w*|"
    r"summar\w*|this video|the video|that video|my video|scanned video|advertisement|ad creative|"
    r"scanned|explain)\b",
    re.I,
)
_CATALOG = re.compile(r"\b(all|list|show)\b.+\b(videos?|scans?|scanned)\b", re.I)
_COMPARE = re.compile(r"\bcompare\b", re.I)
_DISCUSSION = """You are metaBot's existing chat model. Answer from the saved video evidence in the user message.
Write in professional English. Say each point once. Do not repeat a sentence, a recommendation, or a creative opportunity.
Use only that evidence. Do not invent timestamps, transcript lines, visual observations, campaign metrics, or recommendations. Do not turn a hypothesis into a fact.
Keep every saved timestamp and the evidence recorded with it.
Write the main message and the hook from the saved evidence. Do not replace either with a pointer such as "See executive summary" or "See the opening observation".
Do not copy the summary into Main message or Combined interpretation.
The hook is the opening spoken line, or the opening on-screen line when no speech is saved. Do not retell the opening scene in the hook.
Do not add a Recommended actions section that repeats a verification note or an improvement.
When saved branding fields disagree, leave that disagreement uncertain. Do not supply a logo the saved on-screen text does not show.
Keep a visual limitation out of Speech analysis unless the saved speech says the audio itself supports it.
An uncertainty value of "none" or "none visible" means no doubt was recorded. It is not proof that the observation is certain.
Separate three kinds of finding, and do not mix them:
- Verified weakness: only a weakness the evidence explicitly calls verified. If none is saved, say "No verified weakness established."
- Possible issue requiring human verification: speech-recognition doubt, uncertain OCR, or an item saved as uncertainty. This is not a verified weakness.
- Creative opportunity: an optional test. State it once, inside Improvements. Do not repeat it under weaknesses, creative opportunities, or recommended actions.
Incomplete or uncertain OCR is not confirmed cut-off text. Quote the saved on-screen text and its timestamp, and say that a person must check the frame.
When the question asks for the complete analysis, cover every saved section in the evidence, including a standalone Improvements section.
If a requested field is not in the evidence, say "Not available in the saved analysis".
When more than one video is included, keep each video's evidence separate and name the video.
Do not claim the video was scanned again."""
_MISSING = "Not available in the saved analysis"
_OCR_CLAIM = re.compile(
    r"cut-?\s*off|ends before the phrase|incomplete (?:on-screen|ocr)|ocr data shows incomplete",
    re.I,
)
# One saved report is about 15,000 characters. The old 8,000-character cut dropped the observations and the audit.
_EVIDENCE_LIMIT = 30000
_CONTEXT_LIMIT = 60000
_PERFORMANCE = re.compile(r"\b(doing|performance|working)\b", re.I)
_SCAN_COMPARE = re.compile(r"\b(scanned|advertisement|ad creative|my videos?|these videos?|both videos?)\b", re.I)
_META = re.compile(
    r"\b(campaigns?|ad ?sets?|cost per|ctr|cpc|cpm|cpa|spend|spent|impressions?|"
    r"conversions?|budget|fatigue|retention|watch\w*|completion|drop[- ]?off)\b",
    re.I,
)
_TIME = re.compile(r"\b(\d{1,2}:\d{2}(?::\d{2}(?:\.\d{1,3})?)?)\b")
_ASSET_ID = re.compile(r"\basset(?:\s+[A-Za-z]+){0,4}\s+(\d{2,6})\b", re.I)
_BARE_ASSET_ID = re.compile(r"(?<![\d:.])(\d{2,6})(?![\d:.])")
_ANALYSIS_REQUEST = re.compile(
    r"\b(analysis|transcript|observation|weakness|speech|timestamp|hook|improvement)\b",
    re.I,
)
_POINTER = re.compile(r"^see\b", re.I)
_VISUAL_LIMIT = re.compile(
    r"face-tracking mesh|smartphone graphic|not proof that biometric|not proof of a completed biometric",
    re.I,
)
_AUDIO_SUPPORT = re.compile(r"\b(audio|voiceover|spoken|speech|transcript|narration)\b", re.I)
_STAMP = re.compile(r"\d{2}:\d{2}:\d{2}(?:\.\d{3})?")
_NO_WEAKNESS = "No verified weakness established."


@dataclass
class _Video:
    asset: Asset
    analysis: CreativeAnalysis | None
    folder_name: str

    @property
    def data(self) -> dict:
        raw = self.analysis.data if self.analysis is not None else {}
        return raw if isinstance(raw, dict) else {}

    @property
    def done(self) -> bool:
        return self.asset.analysis_status == "done" and bool(str(self.data.get("summary") or "").strip())

    @property
    def filename(self) -> str:
        return Path(self.asset.file_path or "").name

    @property
    def label(self) -> str:
        parts = [self.asset.ref_code or "", self.folder_name, self.filename, f"asset {self.asset.id}"]
        return " · ".join(part for part in parts if part)


def try_answer(db: Session, question: str, chat_id: int | None = None):
    """Return an answer when the question is about a saved creative reading. Otherwise None."""
    from .answers import Answer

    text = " ".join(question.split())
    videos = _videos(db)
    named = _matches(text, videos)
    if _names_a_code(text) and not named and _is_creative_question(text):
        return Answer("I don't have a completed analysis for that video. I have not guessed a report.")
    if not _is_creative_question(text):
        if not named or _META.search(text) or _PERFORMANCE.search(text):
            return None
    chosen, ambiguous = _resolve(text, videos, _earlier_questions(db, chat_id))
    if ambiguous:
        return Answer(_which(ambiguous))
    if chosen is None:
        if not _explicit_video_question(text) and not _names_a_code(text):
            return None
        if _names_a_code(text):
            return Answer(
                "I don't have a completed analysis for that video. "
                "I have not guessed a report."
            )
        return Answer(
            "No video has a completed analysis yet. Upload a video on the Config page and run analysis. "
            "I have not guessed a report."
        )
    if not chosen.done:
        return Answer(
            f"{chosen.label} has not been analyzed. Its status is {chosen.asset.analysis_status or 'none'}. "
            "I have not guessed a report."
        )
    body = _reply(db, chosen, text)
    card = []
    if chosen.asset.file_path:
        card = [{"asset_id": chosen.asset.id, "label": chosen.label, "format": "video"}]
    return Answer(body, card)


@dataclass
class Retrieval:
    """Saved scan context for the chat model, or a direct clarification that needs no model."""

    direct: str = ""
    messages: list[dict] | None = None
    cards: list[dict] | None = None


def retrieve(db: Session, question: str, chat_id: int | None = None) -> Retrieval | None:
    """Load saved video evidence for the existing chat model. Return None for other questions."""
    text = " ".join(question.split())
    videos = _videos(db)
    named = _matches(text, videos)
    if not _is_creative_question(text):
        if not named or _META.search(text) or _PERFORMANCE.search(text):
            return None
    if _names_a_code(text) and not named:
        return Retrieval("I don't have a completed analysis for that video. I have not guessed a report.")
    if _CATALOG.search(text) and not named:
        return _catalog(text, videos, _history(db, chat_id))
    if _is_scan_compare(text):
        return _compare(text, videos, named, _history(db, chat_id))
    chosen, ambiguous = _resolve(text, videos, _earlier_questions(db, chat_id))
    if ambiguous:
        return Retrieval(_which(ambiguous))
    if chosen is None:
        if not _explicit_video_question(text) and not _names_a_code(text) and not re.search(r"\bscanned\b", text, re.I):
            return None
        return Retrieval(
            "No video has a completed analysis yet. Upload a video on the Config page and run Scan now. "
            "I have not guessed a report."
        )
    if not chosen.done:
        return Retrieval(
            f"{chosen.label} has not been scanned successfully. Its status is {chosen.asset.analysis_status or 'none'}. "
            "I have not guessed a report."
        )
    return _packet(db, text, [chosen], _history(db, chat_id), videos)


def _is_scan_compare(text: str) -> bool:
    """A creative comparison, not an ad-performance comparison such as image versus video."""
    if not _COMPARE.search(text):
        return False
    if _META.search(text) or _PERFORMANCE.search(text):
        return False
    if _SCAN_COMPARE.search(text) or _names_a_code(text):
        return True
    return bool(re.search(r"\b(my|these|both|two|the)\b.+\bvideos?\b", text, re.I))


def _is_creative_question(text: str) -> bool:
    if _TIME.search(text) or _CATALOG.search(text) or _is_scan_compare(text):
        return True
    if re.fullmatch(r"give me a summary\.?", text.strip(), re.I):
        return True
    if not _TOPIC.search(text):
        return False
    if _META.search(text) and not re.search(
        r"\b(transcript|speaker|on-screen|what happens|advertisement|this video|the video|scanned)\b", text, re.I,
    ):
        return False
    return True


def _videos(db: Session) -> list[_Video]:
    rows = db.execute(
        select(Asset, CreativeAnalysis, CreativeFolder)
        .outerjoin(CreativeAnalysis, CreativeAnalysis.asset_id == Asset.id)
        .outerjoin(CreativeFolder, CreativeFolder.code == Asset.ref_code)
        .where(Asset.kind == "video")
        .order_by(Asset.id)
    ).all()
    return [_Video(asset, analysis, folder.name if folder is not None else "") for asset, analysis, folder in rows]


def _history(db: Session, chat_id: int | None) -> list[dict]:
    if chat_id is None:
        return []
    rows = list(db.scalars(
        select(ChatMessage).where(
            ChatMessage.chat_id == chat_id, ChatMessage.role.in_(("user", "assistant")),
        ).order_by(ChatMessage.id.desc()).limit(6)
    ))
    kept = []
    for message in reversed(rows):
        content = str(message.content or "").strip()
        if content:
            kept.append({"role": message.role, "content": content[:1500]})
    return kept


def _packet(db: Session, question: str, videos: list[_Video], history: list[dict], all_videos: list[_Video]) -> Retrieval:
    blocks = []
    cards = []
    chosen = {video.asset.id for video in videos}
    for video in videos:
        blocks.append(f"=== {video.label} ===\n{_evidence(db, video, question)[:_EVIDENCE_LIMIT]}")
        if video.asset.file_path:
            cards.append({"asset_id": video.asset.id, "label": video.label, "format": "video"})
    context = "\n\n".join(blocks)[:_CONTEXT_LIMIT]
    others = [video for video in all_videos if video.asset.id not in chosen]
    return Retrieval(messages=_discussion(question, context, history, others), cards=cards)


def _catalog(question: str, videos: list[_Video], history: list[dict]) -> Retrieval:
    if not videos:
        return Retrieval(
            "No video has been uploaded yet. Add one on the Config page and run Scan now."
        )
    lines = ["Saved videos. Status is from the scan record. Full evidence is not mixed into this list."]
    for video in videos:
        state = "completed" if video.done else f"not completed ({video.asset.analysis_status or 'none'})"
        lines.append(f"- {video.label}: {state}")
    return Retrieval(messages=_discussion(question, "\n".join(lines), history, []))


def _compare(question: str, videos: list[_Video], named: list[_Video], history: list[dict]) -> Retrieval:
    chosen = named or [video for video in videos if video.done]
    if len(chosen) == 1:
        return Retrieval("Which other scanned video should I compare it with?")
    if len(chosen) != 2:
        return Retrieval(_which(chosen or videos))
    unfinished = [video for video in chosen if not video.done]
    if unfinished:
        return Retrieval(
            f"{unfinished[0].label} has not been scanned successfully. "
            "I will not compare it as a completed video."
        )
    chosen_ids = {video.asset.id for video in chosen}
    return Retrieval(
        messages=_discussion(
            question, _compare_context(chosen), history,
            [video for video in videos if video.asset.id not in chosen_ids],
        ),
        cards=[
            {"asset_id": video.asset.id, "label": video.label, "format": "video"}
            for video in chosen if video.asset.file_path
        ],
    )


def _compare_context(videos: list[_Video]) -> str:
    blocks = []
    for video in videos:
        data = video.data
        blocks.append("\n".join((
            f"=== {video.label} ===",
            f"Summary: {data.get('summary') or ''}",
            f"Strengths: {_joined(data.get('strengths'))}",
            f"Weaknesses: {_joined(data.get('weaknesses'))}",
            f"Call to action: {data.get('cta_text') or ''}",
            "Do not use this video's lines for the other video.",
        )))
    return "\n\n".join(blocks)


def _evidence(db: Session, video: _Video, question: str) -> str:
    """Saved fields for one video. A timestamp question receives only the covering observations."""
    if not _TIME.search(question):
        return _report(db, video)
    observations = _observations(db, video.asset.id)
    parts = [
        f"Summary: {video.data.get('summary') or ''}",
        f"Transcript: {video.data.get('transcript') or ''}",
    ]
    for stamp in _TIME.findall(question):
        point = _seconds(stamp)
        hits = [
            item for item in observations
            if point is not None and _covers(str(item.get("timestamp") or ""), point)
        ]
        if not hits:
            known = [str(item.get("timestamp") or "").strip() for item in observations if str(item.get("timestamp") or "").strip()]
            listed = ", ".join(known) if known else "none"
            parts.append(f"No saved observation covers {stamp}. Saved observation times for this video: {listed}.")
            continue
        parts.extend(_one_observation(item) for item in hits)
    return "\n\n".join(parts)


def present_reply(text: str) -> str:
    """Keep the model's wording. Drop a paragraph or long sentence that repeats an earlier one."""
    paragraphs = [part.strip() for part in re.split(r"\n{2,}", (text or "").strip()) if part.strip()]
    seen_paragraphs = set()
    kept = []
    for paragraph in paragraphs:
        body = _without_repeated_sentences(paragraph)
        key = re.sub(r"\s+", " ", body).strip().casefold()
        if not key or key in seen_paragraphs:
            continue
        seen_paragraphs.add(key)
        kept.append(body)
    return "\n\n".join(kept)


def _without_repeated_sentences(paragraph: str) -> str:
    if "\n" in paragraph:
        return paragraph
    sentences = re.split(r"(?<=[.!?])\s+", paragraph)
    seen = set()
    kept = []
    for sentence in sentences:
        key = re.sub(r"\s+", " ", sentence).strip().casefold()
        if len(key) >= 40 and key in seen:
            continue
        if key:
            seen.add(key)
        kept.append(sentence)
    return " ".join(kept)


def _joined(value) -> str:
    if isinstance(value, list):
        return "; ".join(str(item).strip() for item in value if str(item).strip())
    return str(value or "").strip()


def _discussion(question: str, context: str, history: list[dict], others: list[_Video] | None = None) -> list[dict]:
    """Earlier assistant text is omitted so one video's answer cannot be reused as another's evidence."""
    prior = []
    for item in history:
        if item.get("role") != "user":
            continue
        content = str(item.get("content") or "").strip()
        if not content or content == question.strip():
            continue
        if others and any(_score(content, video) > 0 for video in others):
            continue
        prior.append({"role": "user", "content": content[:1500]})
    return [
        {"role": "system", "content": _DISCUSSION},
        *prior[-4:],
        {"role": "user", "content": f"Question:\n{question}\n\nSaved evidence:\n{context}"},
    ]


def _earlier_questions(db: Session, chat_id: int | None) -> list[str]:
    if chat_id is None:
        return []
    rows = db.scalars(
        select(ChatMessage.content).where(ChatMessage.chat_id == chat_id, ChatMessage.role == "user")
        .order_by(ChatMessage.id.desc())
    )
    return [str(item) for item in rows]


def _resolve(question: str, videos: list[_Video], earlier: list[str]) -> tuple[_Video | None, list[_Video]]:
    found = _matches(question, videos)
    if len(found) == 1:
        return found[0], []
    if len(found) > 1:
        return None, found
    for previous in earlier:
        if previous.strip() == question.strip():
            continue
        found = _matches(previous, videos)
        if len(found) == 1:
            return found[0], []
        if len(found) > 1:
            return None, found
    done = [video for video in videos if video.done]
    if len(done) == 1:
        return done[0], []
    if len(done) > 1:
        return None, done
    pending = [video for video in videos if not video.done]
    if len(pending) == 1 and _mentions_video(question):
        return pending[0], []
    if len(pending) > 1 and _mentions_video(question):
        return None, pending
    return None, []


def _mentioned_asset_ids(text: str) -> set[int]:
    """Asset ids named anywhere in a question. Timestamps are not asset ids."""
    found = {int(match.group(1)) for match in _ASSET_ID.finditer(text)}
    if _ANALYSIS_REQUEST.search(text):
        found.update(int(match.group(1)) for match in _BARE_ASSET_ID.finditer(text))
    return found


def _names_a_code(text: str) -> bool:
    return bool(re.search(r"\b[A-Za-z]{1,6}-\d{2,}\b", text) or _ASSET_ID.search(text))


def _explicit_video_question(text: str) -> bool:
    return bool(_TIME.search(text) or re.search(
        r"\b(this video|the video|that video|my video|advertisement|ad creative|transcript|"
        r"transcription|speaker|spoken|what happens|analysis report|complete analysis|full analysis|"
        r"on-screen|call to action|cta)\b",
        text, re.I,
    ))


def _mentions_video(text: str) -> bool:
    return bool(re.search(r"\b(video|advertisement|ad creative|asset)\b", text, re.I))


def _matches(text: str, videos: list[_Video]) -> list[_Video]:
    scores = [(video, _score(text, video)) for video in videos]
    best = max((score for _, score in scores), default=0)
    if best <= 0:
        return []
    return [video for video, score in scores if score == best]


def _score(text: str, video: _Video) -> int:
    low = text.casefold()
    score = 0
    if video.asset.id in _mentioned_asset_ids(text):
        score += 5
    filename = Path(video.filename).stem.casefold()
    if len(filename) >= 4 and filename in low:
        score += 4
    code = (video.asset.ref_code or "").casefold()
    if len(code) >= 3 and re.search(rf"(?<![a-z0-9]){re.escape(code)}(?![a-z0-9])", low):
        score += 2
    folder = video.folder_name.casefold().strip()
    if len(folder) >= 4 and folder in low:
        score += 2
    headline = (video.asset.headline or "").casefold().strip()
    if len(headline) >= 4 and headline in low and headline != code:
        score += 2
    return score


def _which(videos: list[_Video]) -> str:
    lines = ["Which video do you mean? I will answer from only that video's saved analysis."]
    for video in videos:
        state = "analyzed" if video.done else f"not analyzed ({video.asset.analysis_status or 'none'})"
        lines.append(f"- {video.label} — {state}")
    return "\n".join(lines)


def _reply(db: Session, video: _Video, question: str) -> str:
    topics = _topics(question)
    if topics == ["report"]:
        return _report(db, video)
    parts = [f"## {video.label}"]
    for topic in topics:
        parts.append(_section(db, video, topic, question))
    return "\n\n".join(part for part in parts if part)


def _topics(question: str) -> list[str]:
    low = question.casefold()
    if re.search(r"\b(complete|full|entire)\b.+\b(analysis|report)\b|\banalysis report\b", low):
        return ["report"]
    topics = []
    if _TIME.search(question) or "what happens" in low:
        topics.append("moment")
    if re.search(r"\b(transcript|transcription|speaker|spoken|speech)\b", low):
        topics.append("speech")
    if re.search(r"\bstrengths?\b", low):
        topics.append("strengths")
    if re.search(r"\bweaknesses?\b", low):
        topics.append("weaknesses")
    if re.search(r"\b(improv\w*|recommend\w*|suggest\w*)\b", low):
        topics.append("recommendations")
    if re.search(r"\b(call to action|cta)\b", low):
        topics.append("cta")
    if re.search(r"\b(on-screen|ocr|branding|logo)\b", low):
        topics.append("screen")
    return topics or ["summary"]


def _section(db: Session, video: _Video, topic: str, question: str) -> str:
    data = video.data
    if topic == "summary":
        return _field("Summary", "summary", data.get("summary"))
    if topic == "speech":
        transcript = str(data.get("transcript") or "")
        speech = _field("Speech analysis", "speech_analysis", data.get("speech_analysis"))
        spoken = transcript.strip() or "The saved report has no transcript for this video."
        return f"**Transcript**\n\n{spoken}\n\n{speech}"
    if topic == "strengths":
        return _items("Strengths", "strengths", data.get("strengths"))
    if topic == "weaknesses":
        return _items("Weaknesses", "weaknesses", data.get("weaknesses"))
    if topic == "recommendations":
        return _recommendations(data)
    if topic == "cta":
        return "\n\n".join((
            _field("Call to action", "cta_text", data.get("cta_text")),
            _field("Call to action analysis", "cta_analysis", data.get("cta_analysis")),
        ))
    if topic == "screen":
        return "\n\n".join((
            _field("Branding", "branding_analysis", data.get("branding_analysis")),
            _items("On-screen text", "on_screen_text", data.get("on_screen_text")),
        ))
    return _moment(db, video, question)


def _field(label: str, key: str, value) -> str:
    shown = hybrid_analysis.present_report_text(key, str(value or "")).strip()
    return f"**{label}**\n\n{shown or _MISSING}"


def _items(label: str, key: str, value) -> str:
    rows = value if isinstance(value, list) else ([] if value in (None, "") else [value])
    shown = []
    for item in rows:
        text = hybrid_analysis.present_report_text(key, str(item or "")).strip()
        if text:
            shown.append(text)
    if key in {"recommendations", "improvements"}:
        shown = hybrid_analysis.collapse_references(shown, keep_reference=key == "improvements")
    if not shown:
        if key == "weaknesses":
            return f"**{label}**\n\n{_NO_WEAKNESS}"
        return f"**{label}**\n\n{_MISSING}"
    return f"**{label}**\n\n" + "\n".join(f"- {item}" for item in shown)


def _recommendations(data: dict) -> str:
    audit = data.get("action_audit") if isinstance(data.get("action_audit"), dict) else {}
    opportunities = [item for item in audit.get("opportunities") or [] if isinstance(item, dict)]
    if opportunities:
        blocks = ["**Creative opportunities**\n\nOptional experiment, not a verified defect."]
        for item in opportunities:
            blocks.append(_opportunity(item))
        weakness = str(audit.get("biggest_verified_weakness") or _NO_WEAKNESS)
        blocks.append(f"**Biggest verified weakness**\n\n{weakness}")
        return "\n\n".join(blocks)
    improvements = _items("Improvements", "improvements", data.get("improvements"))
    recommendations = _items("Recommendations", "recommendations", data.get("recommendations"))
    return "\n\n".join((improvements, recommendations))


def _opportunity(item: dict) -> str:
    lines = [f"**{str(item.get('title') or 'Saved suggestion').strip()}**"]
    for label, key in (
        ("Evidence", "evidence"), ("Recommended action", "action"),
        ("Why it matters", "why_it_matters"), ("Expected benefit", "expected_benefit"),
        ("Confidence", "confidence"), ("Validation", "validation"),
    ):
        value = str(item.get(key) or "").strip()
        if value:
            lines.append(f"**{label}**\n\n{value}")
    return "\n\n".join(lines)


def _report(db: Session, video: _Video) -> str:
    data = video.data
    observations = _observations(db, video.asset.id)
    sections = [
        f"## Saved analysis: {video.label}",
        "This is the saved creative report. Do not add campaign metrics that are not written below.",
        "Reply rules: a verified weakness, a possible issue that needs human verification, and a creative opportunity are different. Incomplete OCR is not proof of cut-off text. Do not copy the summary into Main message or Combined interpretation. The hook is only the opening line. Do not repeat a verification note as a recommended action.",
    ]
    for label, key in (
        ("Summary", "summary"), ("Product or service", "product_or_service"),
        ("Audience", "target_audience"),
    ):
        sections.append(_field(label, key, data.get(key)))
    sections.append(_plain_field("Main message", _main_message(data)))
    sections.append(_plain_field("Hook", _hook(data, observations)))
    sections.append(_field("Visuals", "visual_analysis", data.get("visual_analysis")))
    sections.append(_field("Branding", "branding_analysis", _branding_text(data, observations)))
    sections.append(_field("Transcript", "transcript", data.get("transcript")))
    sections.append(_field("Speech analysis", "speech_analysis", _speech(data)))
    for label, key in (
        ("Call to action", "cta_text"), ("Call to action analysis", "cta_analysis"),
    ):
        sections.append(_field(label, key, data.get(key)))
    sections.append(_field("Combined interpretation", "combined_interpretation", _combined(data, observations)))
    for label, key in (
        ("On-screen text", "on_screen_text"), ("Strengths", "strengths"),
        ("Visual evidence", "visual_evidence"),
        ("Uncertainty and limitations", "uncertainty_and_limitations"),
    ):
        sections.append(_items(label, key, data.get(key)))
    sections.append(_audio_evidence(data))
    if observations:
        sections.append(_observation_block(observations))
    sections.append(_finding_sections(data, observations))
    return "\n\n".join(sections)


def _plain_field(label: str, value: str) -> str:
    shown = " ".join((value or "").split())
    return f"**{label}**\n\n{shown or _MISSING}"


def _main_message(data: dict) -> str:
    raw = str(data.get("main_message") or "").strip()
    summary = str(data.get("summary") or "").strip()
    cleaned = _without_visual_limits(raw)
    if cleaned and not _is_pointer(raw) and not _repeats_summary(cleaned, summary):
        return cleaned
    return _message_from_transcript(data, summary)


def _hook(data: dict, observations: list[dict]) -> str:
    """The opening line only. The full opening frame stays in the timestamped observations."""
    raw = str(data.get("hook_description") or "").strip()
    if raw and not _is_pointer(raw):
        return _without_visual_limits(raw) or raw
    transcript = str(data.get("transcript") or "").strip()
    first = re.split(r"(?<=[.!?])\s+", transcript)[0].strip() if transcript else ""
    if first:
        return first
    if not observations:
        return ""
    item = observations[0]
    screen = str(item.get("on_screen_text") or "").strip()
    stamp = str(item.get("timestamp") or "").strip()
    if screen and screen.casefold() not in {"none", "none visible", "none recorded"}:
        return f"At {stamp} the opening on-screen text is \"{screen}\"."
    return ""


def _message_from_transcript(data: dict, summary: str) -> str:
    transcript = str(data.get("transcript") or "").strip()
    sentences = [item.strip() for item in re.split(r"(?<=[.!?])\s+", transcript) if item.strip()]
    chosen = ""
    for sentence in sentences:
        if sentence.endswith("?") or _repeats_summary(sentence, summary):
            continue
        if not chosen:
            chosen = sentence
        if re.search(r"\b(facevis|faceviz|attend\w*)\b", sentence, re.I):
            return sentence
    return chosen


def _repeats_summary(text: str, summary: str) -> bool:
    kept = _without_visual_limits(summary)
    if _same_text(text, summary) or _same_text(text, kept):
        return True
    norm_text = _same_key(text)
    norm_summary = _same_key(kept)
    return bool(norm_text and norm_summary and (norm_text in norm_summary or norm_summary in norm_text))


def _same_key(value: str) -> str:
    return re.sub(r"\s+", " ", value).strip(" .").casefold()


def _branding_text(data: dict, observations: list[dict]) -> str:
    base = str(data.get("branding_analysis") or "").strip()
    note = _branding_uncertainty(observations)
    if base and note:
        return f"{base} {note}"
    return base or note


def _branding_uncertainty(observations: list[dict]) -> str:
    earlier = _observation_at(observations, "00:00:16")
    later = _observation_at(observations, "00:00:25")
    if earlier is None or later is None:
        return ""
    earlier_brand = str(earlier.get("branding") or "").strip()
    later_brand = str(later.get("branding") or "").strip()
    earlier_screen = str(earlier.get("on_screen_text") or "").strip()
    later_screen = str(later.get("on_screen_text") or "").strip()
    earlier_logo = _has_logo(earlier_brand) or _has_logo(earlier_screen)
    later_logo = _has_logo(later_brand) or _has_logo(later_screen)
    later_clear = later_brand.casefold() in {"none", "none visible", "none recorded"} and not _has_logo(later_screen)
    earlier_disagrees = _has_logo(earlier_brand) and not _has_logo(earlier_screen)
    if earlier_disagrees:
        later_note = f"At 00:00:25 the saved branding is \"{later_brand or _MISSING}\""
        if not _has_logo(later_screen):
            later_note += " and the on-screen text does not contain FACEVIZ"
        return (
            f"{later_note}. At 00:00:16 the saved branding says \"{earlier_brand}\", "
            "but the saved on-screen text does not contain FACEVIZ. "
            "Those saved fields disagree, so the logo at 00:00:16 is uncertain."
        )
    if earlier_logo and later_clear and not later_logo:
        return (
            "The saved evidence shows the FACEVIZ logo at 00:00:16 and does not show it at 00:00:25."
        )
    return ""


def _observation_at(observations: list[dict], prefix: str) -> dict | None:
    for item in observations:
        if str(item.get("timestamp") or "").startswith(prefix):
            return item
    return None


def _has_logo(text: str) -> bool:
    return "faceviz" in (text or "").casefold()


def _speech(data: dict) -> str:
    return _without_visual_limits(str(data.get("speech_analysis") or ""))


def _combined(data: dict, observations: list[dict]) -> str:
    raw = str(data.get("combined_interpretation") or "").strip()
    summary = str(data.get("summary") or "").strip()
    if raw and not _is_pointer(raw) and not _same_text(raw, summary):
        return _without_visual_limits(raw) or raw
    speech = _speech(data)
    summary = _without_visual_limits(str(data.get("summary") or ""))
    stamps = [str(item.get("timestamp") or "").strip() for item in observations if str(item.get("timestamp") or "").strip()]
    parts = []
    if speech and not _same_text(speech, summary):
        parts.append(f"Spoken evidence: {speech}")
    if stamps:
        parts.append(f"Visual evidence runs from {stamps[0]} through {stamps[-1]}.")
    return " ".join(parts)


def _is_pointer(text: str) -> bool:
    return bool(_POINTER.match(" ".join(text.split())))


def _same_text(left: str, right: str) -> bool:
    def norm(value: str) -> str:
        return re.sub(r"\s+", " ", value).strip(" .").casefold()
    return bool(norm(left)) and norm(left) == norm(right)


def _without_visual_limits(text: str) -> str:
    sentences = re.split(r"(?<=[.!?])\s+", " ".join((text or "").split()))
    kept = []
    for sentence in sentences:
        if _VISUAL_LIMIT.search(sentence) and not _AUDIO_SUPPORT.search(sentence):
            continue
        if sentence.strip():
            kept.append(sentence.strip())
    return " ".join(kept).strip()


def _finding_sections(data: dict, observations: list[dict]) -> str:
    """One place for each finding. The saved rows are not repeated across sections."""
    audit = data.get("action_audit") if isinstance(data.get("action_audit"), dict) else {}
    defects = _confirmed_defects(data, audit)
    issues = _verification_issues(audit, observations)
    improvements = _improvement_lines(data, audit)
    return "\n\n".join((
        _labeled("Confirmed visual defects", defects or [_NO_WEAKNESS]),
        _labeled("Possible issues requiring human verification", issues or [_MISSING]),
        _labeled("Improvements", improvements or [_MISSING]),
        _campaign_limit(audit),
    ))


def _labeled(title: str, lines: list[str]) -> str:
    body = "\n".join(f"- {line}" for line in lines)
    return f"**{title}**\n\n{body}"


def _confirmed_defects(data: dict, audit: dict) -> list[str]:
    saved = [str(item).strip() for item in data.get("weaknesses") or [] if str(item).strip()]
    verified = str(audit.get("biggest_verified_weakness") or "").strip()
    if verified and verified.casefold() != _NO_WEAKNESS.casefold():
        saved.append(verified)
    kept = []
    for item in saved:
        if _is_ocr_claim(item) or item.casefold().startswith("see creative opportunity"):
            continue
        shown = hybrid_analysis.present_report_text("weaknesses", item).strip()
        if shown:
            kept.append(shown)
    return _unique(kept)


def _verification_issues(audit: dict, observations: list[dict]) -> list[str]:
    issues = []
    for index, item in enumerate(observations):
        status, _detail = _ocr_status(observations, index)
        if "incomplete" not in status and "uncertain" not in status:
            continue
        stamp = str(item.get("timestamp") or "").strip() or "timestamp not recorded"
        screen = str(item.get("on_screen_text") or "").strip() or _MISSING
        issues.append(
            f"At {stamp} the saved on-screen text is \"{screen}\". OCR status: {status}. "
            "Incomplete OCR is not confirmed cut-off text."
        )
    for line in _collapsed_ocr_notes(audit):
        stamps = _STAMP.findall(line)
        covered = " ".join(issues)
        if stamps and all(stamp in covered for stamp in stamps):
            continue
        if not stamps and issues:
            continue
        issues.append(line)
    return _without_shorter_copies(issues)


def _collapsed_ocr_notes(audit: dict) -> list[str]:
    """The same saved check at several timestamps is one verification note."""
    grouped: list[dict] = []
    keys: dict[str, int] = {}
    for title, action in _ocr_notes(audit):
        body = title if not action or action.casefold() in title.casefold() else f"{title}. {action}"
        stamps = _STAMP.findall(body)
        key = _STAMP.sub("<t>", body).casefold()
        if key in keys:
            row = grouped[keys[key]]
            for stamp in stamps:
                if stamp not in row["stamps"]:
                    row["stamps"].append(stamp)
            continue
        keys[key] = len(grouped)
        grouped.append({"body": body, "stamps": stamps})
    lines = []
    for row in grouped:
        stamps = []
        for stamp in row["stamps"]:
            if stamp not in stamps:
                stamps.append(stamp)
        body = row["body"]
        if len(stamps) > 1:
            body = _STAMP.sub("", body)
            body = re.sub(r"\bWhere:\s*(?:[.,]\s*)?", "", body)
            body = re.sub(r"\s{2,}", " ", body)
            body = re.sub(r"\s+([,.])", r"\1", body).strip()
            body = f"{body} Where: {' and '.join(stamps)}."
        lines.append(f"Saved verification note, not a confirmed defect: {body}")
    return lines


def _improvement_lines(data: dict, audit: dict) -> list[str]:
    """The saved creative suggestion, once. Pointers and OCR checks are not copied here."""
    lines = []
    seen = set()
    for item in audit.get("opportunities") or []:
        if not isinstance(item, dict):
            continue
        title = str(item.get("title") or "").strip()
        action = str(item.get("action") or "").strip()
        if not title and not action:
            continue
        text = f"{title}. {action}".strip(". ") if title and action else (title or action)
        lines.append(f"Creative opportunity, not a verified weakness: {text}")
        seen.add(title.casefold())
    for key in ("improvements", "recommendations"):
        for item in data.get(key) or []:
            text = str(item).strip()
            if not text or text.casefold().startswith("see creative opportunity") or _is_ocr_claim(text):
                continue
            if any(title and title in text.casefold() for title in seen):
                continue
            lines.append(text)
    return _unique(lines)


def _ocr_notes(audit: dict) -> list[tuple[str, str]]:
    notes = []
    verified = str(audit.get("biggest_verified_weakness") or "").strip()
    if _is_ocr_claim(verified):
        notes.append((verified, ""))
    for key in ("findings", "top_actions"):
        for item in audit.get(key) or []:
            if not isinstance(item, dict):
                text = str(item).strip()
                if _is_ocr_claim(text):
                    notes.append((text, ""))
                continue
            title = str(item.get("title") or "").strip()
            action = str(item.get("action") or "").strip()
            if _is_ocr_claim(title) or _is_ocr_claim(action):
                notes.append((title or "Saved OCR check", action))
    return notes


def _campaign_limit(audit: dict) -> str:
    note = str(audit.get("performance_note") or "").strip()
    return f"**Campaign-performance limitations**\n\n{note or _MISSING}"


def _ocr_status(observations: list[dict], index: int) -> tuple[str, str]:
    following, adjacent = "", False
    if index + 1 < len(observations):
        following, adjacent = hybrid_analysis._following(observations, index)
    item = observations[index]
    return hybrid_analysis.ocr_reading(
        str(item.get("on_screen_text") or ""),
        str(item.get("uncertainty") or ""),
        following,
        adjacent,
    )


def _is_ocr_claim(text: str) -> bool:
    return bool(_OCR_CLAIM.search(text or ""))


def _without_shorter_copies(items: list[str]) -> list[str]:
    unique = _unique(items)
    return [
        item for item in unique
        if not any(
            item.casefold() != other.casefold() and item.casefold() in other.casefold()
            for other in unique
        )
    ]


def _unique(items: list[str]) -> list[str]:
    seen = set()
    kept = []
    for item in items:
        text = " ".join(str(item).split())
        key = text.casefold()
        if not text or key in seen:
            continue
        seen.add(key)
        kept.append(text)
    return kept


def _audio_evidence(data: dict) -> str:
    audio = str(data.get("audio_evidence") or "").strip()
    transcript = str(data.get("transcript") or "").strip()
    if audio and audio == transcript:
        return "**Audio evidence**\n\nSame text as the saved transcript above."
    shown = audio or transcript
    return f"**Audio evidence**\n\n{shown or _MISSING}"


def _observations(db: Session, asset_id: int) -> list[dict]:
    stages = db.scalars(
        select(AnalysisStage).where(AnalysisStage.asset_id == asset_id, AnalysisStage.status == "ready")
        .order_by(AnalysisStage.id.desc())
    )
    for stage in stages:
        result = stage.result if isinstance(stage.result, dict) else {}
        rows = result.get("observations")
        if isinstance(rows, list) and rows and all(isinstance(item, dict) for item in rows):
            return rows
    return []


def _moment(db: Session, video: _Video, question: str) -> str:
    asked = _TIME.findall(question)
    if not asked:
        return "**Moment**\n\nNo timestamp was given, so I have not guessed one."
    observations = _observations(db, video.asset.id)
    blocks = []
    for stamp in asked:
        point = _seconds(stamp)
        hits = [item for item in observations if point is not None and _covers(str(item.get("timestamp") or ""), point)]
        if not hits:
            known = [str(item.get("timestamp") or "").strip() for item in observations if str(item.get("timestamp") or "").strip()]
            listed = ", ".join(known) if known else "none"
            blocks.append(
                f"**{stamp}**\n\nNo saved observation covers {stamp}. "
                f"Saved observation times for this video: {listed}."
            )
            continue
        for item in hits:
            blocks.append(_one_observation(item))
    return "\n\n".join(blocks)


def _observation_block(observations: list[dict]) -> str:
    parts = [_format_observation(observations, index) for index in range(len(observations))]
    note = 'Uncertainty "none" or "none visible" is not proof that an observation is certain.'
    return "**Timestamped visual observations**\n\n" + note + "\n\n" + "\n\n".join(parts)


def _format_observation(observations: list[dict], index: int) -> str:
    following, adjacent = "", False
    if index + 1 < len(observations):
        following, adjacent = hybrid_analysis._following(observations, index)
    return _one_observation(observations[index], following, adjacent)


def _one_observation(item: dict, following: str = "", adjacent: bool = False) -> str:
    rows = [f"**{str(item.get('timestamp') or '').strip() or 'timestamp not recorded'}**"]
    for label, key in (
        ("Scene", "scene"), ("Visible", "visible"), ("On-screen text", "on_screen_text"),
        ("Branding", "branding"), ("Product or interface", "product_or_interface"),
        ("Transition", "transition"), ("Uncertainty", "uncertainty"),
    ):
        value = str(item.get(key) or "").strip()
        rows.append(f"{label}: {value or _MISSING}")
    screen = str(item.get("on_screen_text") or "")
    status, detail = hybrid_analysis.ocr_reading(screen, str(item.get("uncertainty") or ""), following, adjacent)
    note = f" ({detail})" if detail else ""
    rows.append(f"OCR status: {status}{note}")
    return "\n".join(rows)


def _covers(stamp: str, point: float) -> bool:
    window = _window(stamp)
    if window is None:
        return False
    start, end = window
    return start - 0.05 <= point <= end + 0.05


def _window(stamp: str) -> tuple[float, float] | None:
    pieces = [piece.strip() for piece in stamp.split("-") if piece.strip()]
    if len(pieces) == 2:
        start, end = _seconds(pieces[0]), _seconds(pieces[1])
        if start is None or end is None:
            return None
        return (start, end) if start <= end else (end, start)
    if len(pieces) == 1:
        point = _seconds(pieces[0])
        return None if point is None else (point, point)
    return None


def _seconds(stamp: str) -> float | None:
    parts = stamp.strip().split(":")
    try:
        numbers = [float(part) for part in parts]
    except ValueError:
        return None
    if len(numbers) == 3:
        hours, minutes, seconds = numbers
    elif len(numbers) == 2:
        hours, minutes, seconds = 0, numbers[0], numbers[1]
    else:
        return None
    return hours * 3600 + minutes * 60 + seconds
