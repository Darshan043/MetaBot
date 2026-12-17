"""Folders, matching, analysis and per-ad reports."""

import subprocess
import time
from datetime import date, datetime, timedelta

import imageio_ffmpeg
import pytest
from PIL import Image

from app.models import Ad, AdAccount, AdAsset, Asset, CreativeAnalysis, CreativeFolder, DailyInsight
from app.services import ad_report, analysis, answers, config_store, folders, metrics, reports, storage, video

LATER = 100  # seconds ahead, so freshly written files count as settled
YESTERDAY = date.today() - timedelta(days=1)


def scan(db):
    return folders.scan(db, now=time.time() + LATER)


def add_folder(code="FZ-0001", files=("ad.png",), notes=""):
    path = folders.root() / code
    path.mkdir(parents=True, exist_ok=True)
    for index, name in enumerate(files):
        Image.new("RGB", (40, 40), (index * 40, 90, 150)).save(path / name)
    if notes:
        (path / "notes.txt").write_text(notes, encoding="utf-8")
    return path


def add_ads(db, *names, spend=1000, impressions=5000, clicks=100, leads=20):
    if not db.get(AdAccount, "act_1"):
        db.add(AdAccount(id="act_1", platform="meta", name="Real", currency="INR", selected=True))
        db.flush()
    ids = []
    for name in names:
        ad_id = f"12025236370616{db.query(Ad).count():04d}"
        db.add(Ad(id=ad_id, account_id="act_1", campaign_id="c", adset_id="s", name=name, status="ACTIVE"))
        db.flush()
        db.add(DailyInsight(ad_id=ad_id, day=YESTERDAY, spend=spend, impressions=impressions, clicks=clicks,
                            link_clicks=clicks, actions={"lead": leads}))
        ids.append(ad_id)
    db.commit()
    return ids


@pytest.mark.parametrize("name,expected", [
    ("FZ_NOV_2026_FB_EN_LG_CCTV_FZ-0004", True), ("fz-0004 retargeting", True), ("FZ-0004", True),
    ("ad_FZ-00042", False), ("XFZ-0004", False), ("FZ_0004", False),
])
def test_code_matching(name, expected):
    assert folders.matches("FZ-0004", "123", name) is expected


def test_folder_names():
    assert folders.is_code("FZ-0001", "FZ-") and folders.is_code("120252363706160276", "FZ-")
    assert not folders.is_code("new folder", "FZ-") and not folders.is_code("FZ-abc", "FZ-")


def test_scan_imports_links_and_follows_changes(db):
    [linked, other] = add_ads(db, "CCTV ad FZ-0001", "Unrelated ad")
    path = add_folder(notes="# comment\nAudience: site managers")
    (folders.root() / "random").mkdir()
    result = scan(db)
    assert result["linked_ads"] == 1 and result["ignored"] == ["random"] and result["waiting_for_analysis"] == 1
    asset = db.query(Asset).one()
    assert asset.ref_code == "FZ-0001" and storage.resolve(asset.file_path)
    assert db.get(CreativeFolder, "FZ-0001").notes == "Audience: site managers"
    assert [(a.ad_id, a.asset_id) for a in db.query(AdAsset)] == [(linked, asset.id)]

    scan(db)
    assert db.query(Asset).count() == 1  # unchanged files are not imported twice

    Image.new("RGB", (50, 50), "red").save(path / "ad.png")
    scan(db)
    db.expire_all()
    replaced = db.query(Asset).one()
    assert replaced.external_id != asset.external_id and replaced.analysis_status == "pending"

    db.get(Ad, linked).name = "renamed without code"
    db.commit()
    assert scan(db)["linked_ads"] == 0 and db.query(AdAsset).count() == 0


def test_files_still_being_copied_wait(db):
    add_folder()
    folders.scan(db)  # real time: the file was written just now
    assert db.get(CreativeFolder, "FZ-0001").status == "copying" and db.query(Asset).count() == 0
    scan(db)
    assert db.get(CreativeFolder, "FZ-0001").status == "ready"


def test_ad_id_folder_wins_over_code(db):
    [ad_id] = add_ads(db, "Old ad FZ-0001")
    add_folder("FZ-0001")
    add_folder(ad_id, files=("other.png",))
    scan(db)
    [link] = db.query(AdAsset)
    assert db.get(Asset, link.asset_id).ref_code == ad_id


def test_several_files_count_as_one_creative(db):
    add_ads(db, "Carousel FZ-0001")
    add_folder(files=("a.png", "b.png"))
    scan(db)
    [group] = metrics.aggregate(db, metrics.load_rows(db, YESTERDAY, YESTERDAY), "creative")
    assert group["ref_code"] == "FZ-0001" and group["label"] == "FZ-0001" and group["spend"] == 1000


def test_new_codes_never_repeat_used_ones(db):
    add_ads(db, "Posted earlier FZ-0007")
    assert folders.create_next(db).code == "FZ-0008"
    assert folders.create_next(db).code == "FZ-0009"
    assert (folders.root() / "FZ-0009" / "notes.txt").is_file()


# --- reading creatives ----------------------------------------------------------

def speech(_wav, _name):
    return {"language": "en", "text": "Book a demo", "segments": [{"start": 1.2, "text": "Book a demo"}]}


def test_images_are_marked_not_read(db):
    add_folder()
    scan(db)
    asset_id = analysis.process_next()
    assert analysis.process_next() is None
    db.expire_all()
    assert db.get(Asset, asset_id).analysis_status == "none" and db.get(CreativeAnalysis, asset_id) is None


def test_earlier_readings_survive_reading_again(db):
    add_folder()
    scan(db)
    asset = db.query(Asset).one()
    db.add(CreativeAnalysis(asset_id=asset.id, model="old", data={"summary": "Kept."}))
    db.commit()
    analysis.request(db, asset)
    analysis.process_next()
    db.expire_all()
    assert db.get(Asset, asset.id).analysis_status == "done"
    assert db.get(CreativeAnalysis, asset.id).data["summary"] == "Kept."


def make_video(path, seconds=6, audio=True):
    command = [imageio_ffmpeg.get_ffmpeg_exe(), "-hide_banner", "-y", "-f", "lavfi",
               "-i", f"testsrc=duration={seconds}:size=320x240:rate=10"]
    if audio:
        command += ["-f", "lavfi", "-i", f"sine=frequency=440:duration={seconds}", "-shortest"]
    subprocess.run([*command, "-pix_fmt", "yuv420p", str(path)], check=True, capture_output=True)
    return path


def test_frame_times_favour_the_opening():
    times = video.frame_times(30)
    assert times[:4] == [0, 1, 2, 3] and len(times) == 8 and times[-1] <= 29.8
    assert video.frame_times(1.5) == [0, 1, 1.3] and video.frame_times(0.1) == [0]


@pytest.mark.parametrize("audio", [True, False])
def test_video_speech_is_transcribed(tmp_path, audio):
    path = make_video(tmp_path / "clip.mp4", audio=audio)
    result = analysis.analyse_video(path, transcribe=speech)
    assert result["transcript"] == ("Book a demo" if audio else "")
    assert bool(result["transcript_note"]) is not audio
    if audio:
        assert result["transcript_segments"] == [{"start": 1.2, "text": "Book a demo"}]
        assert "not independently verified" in result["transcript_uncertainty"]
        assert "confidence" not in result["transcript_uncertainty"].casefold()
    else:
        assert "transcript_segments" not in result
        assert "transcript_uncertainty" not in result


def test_broken_video_is_rejected(tmp_path):
    (tmp_path / "x.mp4").write_bytes(b"not a video")
    with pytest.raises(video.VideoError):
        video.probe(tmp_path / "x.mp4")


def test_faster_whisper_opens_a_real_wav(tmp_path):
    """faster-whisper 1.2.1 opens audio through PyAV. PyAV 19 rejects that call."""
    from faster_whisper.audio import decode_audio

    clip = make_video(tmp_path / "tone.mp4", seconds=1, audio=True)
    wav = video.extract_audio(clip, tmp_path)
    samples = decode_audio(str(wav))
    assert len(samples) > 0


# --- reports ---------------------------------------------------------------------

def test_ad_report_numbers_and_verdict(db):
    add_ads(db, "Winner FZ-0001", spend=2186.2, leads=20)
    add_ads(db, "Other ad", spend=4000, leads=20)
    add_folder()
    scan(db)
    asset = db.query(Asset).filter(Asset.ref_code == "FZ-0001").one()
    db.add(CreativeAnalysis(asset_id=asset.id, model="m", data={"summary": "A question.", "hook_type": "question"}))
    db.commit()
    data = ad_report.facts(db, "fz-0001")
    [entry] = data["currencies"]
    assert entry["total"]["cpl"] == 109.31 and entry["other_ads"]["cpl"] == 200
    assert entry["verdict"] == "Winner"
    text = ad_report.render(data)
    assert "₹109.31" in text and "Hook type: question" in text and "Verdict: Winner" in text
    assert "Ideas to test" in answers.ad_advice(data)


def test_ad_report_says_when_data_is_thin_or_missing(db):
    add_ads(db, "Tiny FZ-0001", impressions=10, leads=0)
    add_folder()
    add_folder("FZ-0002")
    scan(db)
    assert ad_report.facts(db, "FZ-0001")["currencies"][0]["verdict"] == "Not enough data"
    unposted = ad_report.render(ad_report.facts(db, "FZ-0002"))
    assert "No ad in Meta carries this code yet" in unposted and "waiting for analysis" in unposted


def test_ambiguous_name_is_refused(db):
    add_ads(db, "July Facility A", "July Facility B")
    with pytest.raises(ad_report.ReportError, match="matches 2 ads"):
        ad_report.facts(db, "July Facility")
    with pytest.raises(ad_report.ReportError):
        ad_report.facts(db, "100%")


def test_a_blank_audience_is_shown_as_insufficient_and_a_negative_finding_stays():
    text = ad_report.render({
        "label": "FZ-0001", "ads": [], "currencies": [],
        "creative": [{
            "format": "video", "analysis_status": "done",
            "analysis": {
                "summary": "A summary.",
                "target_audience": "",
                "branding_analysis": "No logo is recorded.",
            },
        }],
    })
    assert "- Audience: Insufficient evidence." in text
    assert "- Logo and branding: No logo is recorded." in text
    assert "- Logo and branding: Insufficient evidence." not in text


def test_folder_report_keeps_long_analysis_text():
    recommendation = (
        "Use a dynamic map animation to show the virtual boundaries being created around a work site, "
        "making the geofencing concept easier to understand."
    )
    weakness = (
        "The middle is mostly text and static icons, lacking a dynamic visual representation "
        "of how the product works for a viewer on site."
    )
    transcript = (
        "When an employee wants the attendance, does that mean they were there? "
        "When you're managing hundreds of employees across sites, face-first geofencing checks the location. "
    ) * 3
    transcript = transcript.strip()
    main = ("FaceViz checks that employees are physically present at authorized work sites. " * 8).strip()
    visual = "00:06-00:08 | visible: A woman holds a clipboard. | on-screen text: Completion based on Trust not Evidence"
    assert len(recommendation) > 120 and len(transcript) > 400 and len(main) > 400 and len(weakness) > 120
    text = ad_report.render({
        "label": "FZ-0001", "ads": [], "currencies": [],
        "creative": [{
            "format": "video", "analysis_status": "done",
            "analysis": {
                "summary": "A complete summary that stays whole.",
                "main_message": main,
                "transcript": transcript,
                "audio_evidence": transcript,
                "visual_evidence": [visual],
                "strengths": ["Clear problem-solution structure that stays intact."],
                "weaknesses": [weakness],
                "improvements": ["Show the geofencing feature in action to make the abstract concept more concrete."],
                "recommendations": [recommendation],
                "limitations": ["The observations are sampled and do not provide a complete frame-by-frame record."],
            },
        }],
    })
    assert "### Creative" in text and "**Video**" in text
    assert f"- Recommendations: {recommendation}" in text
    assert f"- Speech: {transcript}" in text
    assert f"- Audio evidence: {transcript}" in text
    assert f"- Main message: {main.replace('FaceViz', 'FACEVIZ')}" in text
    assert f"- Weaknesses: {weakness}" in text
    assert "geofencing concept" in text and "hundreds of employees" in text
    assert f"- Visual evidence: {visual}" in text
    assert "- Strengths: " in text and "- Improvements: " in text and "- Limitations: " in text


def test_hybrid_report_presentation_keeps_opportunity_and_asr_note_once():
    from app.services.hybrid_analysis import _CANONICAL_OPPORTUNITY

    opportunity = {
        "title": _CANONICAL_OPPORTUNITY,
        "category": "Creative opportunity",
        "priority": "Low",
        "evidence": '00:22-00:28: the words "biometric validation" appear in the video.',
        "observed_finding": "The pictures do not show a completed biometric result.",
        "why_it_matters": "Viewers can distinguish the claim from a completed result.",
        "action": "Optional creative opportunity, not a verified weakness. What to change: add a short on-screen label. Where: 00:22-00:28. Why it could help: distinguish the capability from a result. How to test: compare the two cuts with viewers. This does not guarantee a performance change.",
        "expected_benefit": "Hypothesis: the edit may clarify the claim.",
        "confidence": "Low",
        "validation": "Ask viewers what the screen shows.",
    }
    asr = (
        'Possible ASR brand-name transcription variation — human verification required. '
        'Displayed brand spelling at 00:22-00:28: "FACEVIZ". Whisper transcribed "FaceVis". '
        'This is not evidence of incorrect pronunciation.'
    )
    audit = {
        "overall_assessment": "Insufficient evidence.",
        "top_actions": [{"priority": "Low", "title": _CANONICAL_OPPORTUNITY, "action": opportunity["action"]}],
        "strongest_element": "Insufficient evidence.",
        "biggest_verified_weakness": "No verified weakness established.",
        "limitations": ["These observations are sampled."],
        "performance_data_linked": False,
        "performance_note": "Campaign performance data is not reliably linked to this creative reading.",
        "findings": [],
        "uncertainties": [{
            "title": "Check the brand-name transcription", "category": "Uncertainty, not a verified defect",
            "priority": "Low", "evidence": '00:22-00:28: displayed "FACEVIZ"; Whisper "FaceVis".',
            "observed_finding": asr, "why_it_matters": "Verify the audio before editing.",
            "action": "Play the audio and compare it with the logo at 00:22-00:28.",
            "expected_benefit": "Hypothesis: a person can verify the transcription.", "confidence": "Low",
            "validation": "Listen and compare the logo spelling.",
        }],
        "opportunities": [opportunity],
        "business_context": [],
    }
    text = ad_report.render({
        "label": "FZ-0001", "ads": [], "currencies": [],
        "creative": [{"format": "video", "analysis_status": "done", "analysis": {
            "summary": "The video presents FACEVIZ as an advertised capability.",
            "improvements": [f"See creative opportunity: {_CANONICAL_OPPORTUNITY}."],
            "recommendations": [f"See creative opportunity: {_CANONICAL_OPPORTUNITY}."],
            "message_consistency": asr,
            "on_screen_text": ["00:22-00:28 | FACEVIZ BOOK A DEMO | ocr: as recorded"],
            "branding_analysis": "The FACEVIZ logo is the displayed spelling at 00:22-00:28.",
            "action_audit": audit,
        }}],
    })

    assert text.count(_CANONICAL_OPPORTUNITY) == 1
    assert text.count("Possible ASR brand-name transcription variation") == 1
    assert 'Displayed brand spelling' not in next(line for line in text.splitlines() if line.startswith("- Message consistency:"))
    assert "Recognized on-screen text (OCR as recorded): 00:22-00:28 | FACEVIZ BOOK A DEMO | ocr: as recorded" in text
    assert "Logo and branding: The FACEVIZ logo is the displayed spelling at 00:22-00:28." in text
    assert "**Strongest element**\n\nInsufficient evidence." in text
    assert "No verified priority action. Optional opportunities are listed below." in text
    assert "  - **Evidence:**" in text and "  - **Validation:**" in text


def test_table_text_cannot_break_the_report(db):
    add_ads(db, "Bad | name\n## injected FZ-0001")
    add_folder()
    scan(db)
    assert "\n## injected" not in ad_report.render(ad_report.facts(db, "FZ-0001"))


def test_automatic_ad_report_waits_for_analysis_and_data(db):
    add_ads(db, "Live FZ-0001")
    add_folder()
    scan(db)
    now = datetime.now().replace(hour=23)
    assert reports.due(db, now) == []  # creative not read yet
    analysis.process_next()
    [item] = reports.due(db, now)
    assert item.command == "report FZ-0001"
    reports.create(db, item)
    assert reports.due(db, now) == []  # not again for a week
    config_store.put(db, "auto_report", False)
    db.commit()
    assert reports.due(db, now) == []
