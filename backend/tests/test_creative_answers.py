"""Video questions retrieve one saved scan and let the chat model write the reply."""

import asyncio
import copy

from app.agent.loop import BotRunner
from app.models import AnalysisStage, ApiUsage, Asset, ChatMessage, ChatSession, CreativeAnalysis
from app.services import answers, creative_answers

SUMMARY_A = "The saved report says attendance is checked at the gate."
SUMMARY_B = "The saved report says payroll status is shown on a phone."
TRANSCRIPT_A = "FaceVis checks who was on site. Book a demo."
OTHER = "This sentence belongs only to the second video."


def _video(db, asset_id, code, summary, transcript, status="done", observations=None):
    asset = Asset(
        id=asset_id, platform="meta", external_id=f"chat-{asset_id}", kind="video", source="folder",
        ref_code=code, analysis_status=status, file_path=f"folders/{code}.mp4", headline=code,
    )
    db.add(asset)
    db.flush()
    if summary:
        db.add(CreativeAnalysis(
            asset_id=asset_id, model="qwen/qwen3.8-27b",
            data={
                "summary": summary,
                "transcript": transcript,
                "audio_evidence": transcript,
                "speech_analysis": "The speech explains the saved attendance problem.",
                "strengths": ["Clear problem and offer."],
                "weaknesses": ["No verified weakness established."],
                "cta_text": "book a demo",
                "product_or_service": "The video presents FACEVIZ as its advertised brand.",
                "main_message": summary,
                "branding_analysis": "The FACEVIZ logo is the displayed spelling at 00:00:22.000-00:00:28.000.",
                "on_screen_text": ["FACEVIZ BOOK A DEMO"],
                "action_audit": {
                    "biggest_verified_weakness": "No verified weakness established.",
                    "performance_data_linked": False,
                    "performance_note": "Campaign performance data is not reliably linked to this creative reading.",
                    "opportunities": [{
                        "title": "Label the advertised capability at the product frame",
                        "action": "What to change: add a short label. Where: 00:00:22.000-00:00:28.000. How to validate: ask a viewer.",
                    }],
                },
            },
        ))
    if observations is not None:
        db.add(AnalysisStage(
            asset_id=asset_id, file_sha256="a" * 64, stage="twelvelabs", status="ready",
            model="pegasus", content_key=f"visual-{asset_id}",
            result={"observations": observations, "limitations": "Sampled."},
        ))
    db.commit()
    return asset


def _observations():
    return [
        {
            "timestamp": "00:00:16.000-00:00:18.000",
            "scene": "A status screen.",
            "visible": "A payment status graphic.",
            "on_screen_text": "PAYMENT STATUS COMPLETED",
            "branding": "none visible",
            "product_or_interface": "none visible",
            "transition": "cut",
            "uncertainty": "none",
        },
        {
            "timestamp": "00:00:22.000-00:00:28.000",
            "scene": "A worker with a phone.",
            "visible": "A smartphone with a face-tracking mesh.",
            "on_screen_text": "FACEVIZ Faceviz Verifies Real Presence",
            "branding": "FACEVIZ logo",
            "product_or_interface": "Smartphone",
            "transition": "cut",
            "uncertainty": "none",
        },
    ]


def _prompt(found) -> str:
    return found.messages[-1]["content"]


def test_saved_scan_is_retrieved_for_the_model_without_a_provider(db):
    _video(db, 11, "FZ-0001", SUMMARY_A, TRANSCRIPT_A, observations=_observations())
    _video(db, 12, "FZ-0002", SUMMARY_B, OTHER)
    before = copy.deepcopy(db.get(CreativeAnalysis, 11).data)
    found = creative_answers.retrieve(db, "Give me a summary of FZ-0001")
    prompt = _prompt(found)
    assert SUMMARY_A in prompt and TRANSCRIPT_A in prompt and "FaceVis" in prompt
    assert SUMMARY_B not in prompt and OTHER not in prompt
    assert found.direct == ""
    assert db.get(CreativeAnalysis, 11).data == before
    assert db.query(ApiUsage).count() == 0


def test_timestamp_context_keeps_only_the_covering_observation(db):
    _video(db, 11, "FZ-0001", SUMMARY_A, TRANSCRIPT_A, observations=_observations())
    covered = _prompt(creative_answers.retrieve(db, "What happens at 00:00:25 in FZ-0001?"))
    assert "face-tracking mesh" in covered
    assert "Branding: FACEVIZ logo" in covered
    assert "On-screen text: FACEVIZ Faceviz Verifies Real Presence" in covered
    assert "PAYMENT STATUS COMPLETED" not in covered
    missed = _prompt(creative_answers.retrieve(db, "What happens at 00:00:05 in FZ-0001?"))
    assert "No saved observation covers 00:00:05" in missed
    assert "face-tracking mesh" not in missed
    payment = _prompt(creative_answers.retrieve(db, "What happens at 00:00:17 in FZ-0001?"))
    assert "On-screen text: PAYMENT STATUS COMPLETED" in payment
    assert "Branding: none visible" in payment
    assert "Branding: FACEVIZ" not in payment


def test_two_videos_ask_which_one_and_a_named_video_stays_separate(db):
    _video(db, 11, "FZ-0001", SUMMARY_A, TRANSCRIPT_A)
    _video(db, 12, "FZ-0002", SUMMARY_B, OTHER)
    mixed = creative_answers.retrieve(db, "What is this video about?")
    assert mixed.direct.startswith("Which video")
    assert mixed.messages is None
    assert SUMMARY_A not in mixed.direct and OTHER not in mixed.direct
    named = _prompt(creative_answers.retrieve(db, "What is FZ-0002 about?"))
    assert SUMMARY_B in named and SUMMARY_A not in named and TRANSCRIPT_A not in named


def test_a_shared_folder_code_is_not_mixed_and_one_completed_scan_is_used(db):
    _video(db, 11, "FZ-0001", SUMMARY_A, TRANSCRIPT_A)
    failed = _video(db, 12, "FZ-0001", "", "", status="failed")
    db.add(CreativeAnalysis(
        asset_id=failed.id, model="whisper", data={"transcript": OTHER, "summary": ""},
    ))
    db.commit()
    shared = creative_answers.retrieve(db, "Give me the complete analysis of FZ-0001")
    assert shared.messages is None and shared.direct.startswith("Which video")
    assert SUMMARY_A not in shared.direct and OTHER not in shared.direct
    about = _prompt(creative_answers.retrieve(db, "What is this video about?"))
    assert SUMMARY_A in about and TRANSCRIPT_A in about and OTHER not in about
    named = _prompt(creative_answers.retrieve(db, "Give me the complete analysis of FZ-0001 asset 11"))
    assert SUMMARY_A in named and TRANSCRIPT_A in named and OTHER not in named


def test_another_videos_earlier_answer_is_not_sent_to_the_model(db):
    _video(db, 11, "FZ-0001", SUMMARY_A, TRANSCRIPT_A)
    _video(db, 12, "FZ-0002", SUMMARY_B, OTHER)
    chat = ChatSession(title="Separate")
    db.add(chat)
    db.flush()
    db.add(ChatMessage(chat_id=chat.id, role="user", content="What is FZ-0002 about?"))
    db.add(ChatMessage(chat_id=chat.id, role="assistant", content=OTHER))
    db.commit()
    prompt = _prompt(creative_answers.retrieve(db, "What does the speaker say in FZ-0001?", chat.id))
    assert TRANSCRIPT_A in prompt and SUMMARY_A in prompt
    assert OTHER not in prompt and SUMMARY_B not in prompt and "FZ-0002" not in prompt


def test_unfinished_and_unknown_videos_are_not_invented(db):
    _video(db, 11, "FZ-0001", SUMMARY_A, TRANSCRIPT_A)
    _video(db, 13, "FZ-0009", "", "", status="pending")
    pending = creative_answers.retrieve(db, "Give me a summary of FZ-0009")
    assert pending.direct and "not been scanned successfully" in pending.direct
    assert SUMMARY_A not in pending.direct
    unknown = creative_answers.retrieve(db, "Give me a summary of FZ-9999")
    assert "don't have a completed analysis" in unknown.direct
    assert SUMMARY_A not in unknown.direct


def test_compare_and_catalog_do_not_merge_unlabeled_evidence(db):
    _video(db, 11, "FZ-0001", SUMMARY_A, TRANSCRIPT_A)
    _video(db, 12, "FZ-0002", SUMMARY_B, OTHER)
    compared = _prompt(creative_answers.retrieve(db, "Compare my two scanned videos"))
    assert SUMMARY_A in compared and SUMMARY_B in compared
    assert compared.index("=== FZ-0001") < compared.index(SUMMARY_A)
    assert "Do not use this video's lines for the other video." in compared
    listed = _prompt(creative_answers.retrieve(db, "Show me all the videos I have scanned"))
    assert "FZ-0001" in listed and "FZ-0002" in listed
    assert TRANSCRIPT_A not in listed and OTHER not in listed


def test_chat_model_writes_the_reply_and_meta_questions_stay_separate(sample):
    _video(sample, 11, "FZ-0001", SUMMARY_A, TRANSCRIPT_A, observations=_observations())
    _video(sample, 12, "FZ-0002", SUMMARY_B, OTHER)
    assert "How the ads are doing" in answers.answer(sample, "how are we doing").body
    calls = []

    def complete(messages):
        calls.append(messages)
        return "From the saved scan, the advertisement is about the gate check."

    chat = ChatSession(status="running", title="Video")
    sample.add(chat)
    sample.flush()
    sample.add(ChatMessage(chat_id=chat.id, role="user", content="Explain the scanned video FZ-0001"))
    sample.commit()
    ok = asyncio.run(BotRunner(chat_complete=complete).run_turn(
        chat.id, "Explain the scanned video FZ-0001",
    ))
    sample.expire_all()
    reply = sample.query(ChatMessage).filter_by(chat_id=chat.id, role="assistant").one().content
    assert ok
    assert reply == "From the saved scan, the advertisement is about the gate check."
    assert TRANSCRIPT_A in calls[0][-1]["content"] and OTHER not in calls[0][-1]["content"]
    assert sample.query(ApiUsage).count() == 0

    ambiguous = ChatSession(status="running", title="Which")
    sample.add(ambiguous)
    sample.flush()
    sample.commit()
    before = len(calls)
    ok = asyncio.run(BotRunner(chat_complete=complete).run_turn(ambiguous.id, "What is this video about?"))
    sample.expire_all()
    asked = sample.query(ChatMessage).filter_by(chat_id=ambiguous.id, role="assistant").one().content
    assert ok and asked.startswith("Which video") and len(calls) == before

    meta = ChatSession(status="running", title="Ads")
    sample.add(meta)
    sample.commit()
    ok = asyncio.run(BotRunner(chat_complete=complete).run_turn(meta.id, "how are we doing"))
    sample.expire_all()
    ads = sample.query(ChatMessage).filter_by(chat_id=meta.id, role="assistant").one().content
    assert ok and "How the ads are doing" in ads and len(calls) == before
    assert sample.get(CreativeAnalysis, 11).data["summary"] == SUMMARY_A
    assert sample.query(ApiUsage).count() == 0

    def fail(messages):
        raise RuntimeError("Groq could not answer from the saved scan.")

    broken = ChatSession(status="running", title="Unavailable")
    sample.add(broken)
    sample.commit()
    ok = asyncio.run(BotRunner(chat_complete=fail).run_turn(broken.id, "Explain the scanned video FZ-0001"))
    sample.expire_all()
    notice = sample.query(ChatMessage).filter_by(chat_id=broken.id, role="notice").one().content
    assert not ok and notice == "Groq could not answer from the saved scan."
    assert sample.get(CreativeAnalysis, 11).data["summary"] == SUMMARY_A
    assert sample.query(ApiUsage).count() == 0


def test_complete_report_keeps_every_saved_section(db):
    _video(db, 11, "FZ-0001", SUMMARY_A, TRANSCRIPT_A, observations=[
        {
            "timestamp": f"00:00:{second:02d}.000",
            "scene": f"Scene {second}",
            "visible": f"Visible moment {second}",
            "on_screen_text": f"TEXT {second}",
            "branding": "none visible",
            "product_or_interface": "none visible",
            "transition": "cut",
            "uncertainty": "none",
        }
        for second in (0, 6, 16, 25, 30, 40)
    ])
    _video(db, 12, "FZ-0002", SUMMARY_B, OTHER)
    saved = db.get(CreativeAnalysis, 11)
    data = dict(saved.data)
    data["visual_analysis"] = "V" * 9000
    data["recommendations"] = []
    data["uncertainty_and_limitations"] = ["Saved limitation: lighting was not measured."]
    audit = dict(data["action_audit"])
    audit["performance_note"] = "Campaign performance data is not reliably linked to this creative reading."
    audit["limitations"] = ["No campaign result is linked."]
    data["action_audit"] = audit
    saved.data = data
    db.commit()
    before = copy.deepcopy(db.get(CreativeAnalysis, 11).data)
    question = (
        "Give me the complete analysis report for asset 11, including transcript, speech analysis, "
        "all visual timestamps, strengths, weaknesses and recommendations."
    )
    found = creative_answers.retrieve(db, question)
    prompt = _prompt(found)
    assert found.direct == ""
    assert "asset 11" in prompt and "asset 12" not in prompt
    assert TRANSCRIPT_A in prompt and OTHER not in prompt and SUMMARY_B not in prompt
    assert SUMMARY_A in prompt and "Visible moment 40" in prompt and "TEXT 40" in prompt
    for second in (0, 6, 16, 25, 30, 40):
        assert f"00:00:{second:02d}.000" in prompt
    assert "Saved limitation: lighting was not measured." in prompt
    assert "Campaign performance data is not reliably linked" in prompt
    assert "Not available in the saved analysis" in prompt
    assert db.get(CreativeAnalysis, 11).data == before
    assert db.query(ApiUsage).count() == 0

    def complete(messages):
        assert "Visible moment 40" in messages[-1]["content"]
        assert OTHER not in messages[-1]["content"]
        return "Complete saved analysis for asset 11."

    chat = ChatSession(status="running", title="Complete")
    db.add(chat)
    db.commit()
    ok = asyncio.run(BotRunner(chat_complete=complete).run_turn(chat.id, question))
    db.expire_all()
    reply = db.query(ChatMessage).filter_by(chat_id=chat.id, role="assistant").one().content
    assert ok and reply == "Complete saved analysis for asset 11."
    assert db.query(ApiUsage).count() == 0


def test_present_reply_drops_a_repeated_sentence_and_keeps_the_timestamp():
    text = (
        "The saved transcript says FaceVis checks who was on site. "
        "The saved transcript says FaceVis checks who was on site. "
        "At 00:00:16 the on-screen text is PAYMENT STATUS COMPLETED."
    )
    reply = creative_answers.present_reply(text)
    assert reply.count("FaceVis checks who was on site") == 1
    assert "00:00:16" in reply and "PAYMENT STATUS COMPLETED" in reply


def test_chat_prompt_separates_findings_and_a_repeated_reply_is_stored_once(db):
    _video(db, 11, "FZ-0001", SUMMARY_A, TRANSCRIPT_A, observations=_observations())
    _video(db, 12, "FZ-0002", SUMMARY_B, OTHER)
    question = "Give me the complete analysis report for asset 11."
    found = creative_answers.retrieve(db, question)
    rules = found.messages[0]["content"]
    prompt = _prompt(found)
    assert "Verified weakness" in rules and "human verification" in rules
    assert "not confirmed cut-off text" in rules
    assert "Not available in the saved analysis" in rules
    assert prompt.count(TRANSCRIPT_A) == 1
    assert "Same text as the saved transcript above." in prompt
    assert "OCR status:" in prompt and OTHER not in prompt
    assert db.query(ApiUsage).count() == 0

    repeated = (
        "At 00:00:25 the saved observation shows a face-tracking mesh.\n\n"
        "Add a short label at 00:00:25. This is an optional creative opportunity, not a verified weakness.\n\n"
        "Add a short label at 00:00:25. This is an optional creative opportunity, not a verified weakness."
    )

    def complete(messages):
        assert "Verified weakness" in messages[0]["content"]
        return repeated

    chat = ChatSession(status="running", title="Quality")
    db.add(chat)
    db.commit()
    ok = asyncio.run(BotRunner(chat_complete=complete).run_turn(chat.id, question))
    db.expire_all()
    reply = db.query(ChatMessage).filter_by(chat_id=chat.id, role="assistant").one().content
    assert ok
    assert reply.count("optional creative opportunity") == 1
    assert "00:00:25" in reply and "face-tracking mesh" in reply
    assert db.get(CreativeAnalysis, 11).data["transcript"] == TRANSCRIPT_A
    assert db.query(ApiUsage).count() == 0


def test_incomplete_ocr_is_not_a_confirmed_defect_and_the_suggestion_is_stated_once(db):
    _video(db, 11, "FZ-0001", SUMMARY_A, TRANSCRIPT_A, observations=[
        {
            "timestamp": f"00:00:{second:02d}.000",
            "scene": "A site view.",
            "visible": "A worker at the gate." if second != 25 else "A face-tracking mesh.",
            "on_screen_text": "BOOK A DEMO FOR" if second in {6, 16} else "FACEVIZ",
            "branding": "none visible",
            "product_or_interface": "none visible",
            "transition": "cut",
            "uncertainty": "none",
        }
        for second in (0, 6, 16, 25, 30, 40)
    ])
    saved = db.get(CreativeAnalysis, 11)
    data = dict(saved.data)
    data["speech_analysis"] = "The speech explains the saved attendance problem."
    data["weaknesses"] = [
        "OCR data shows incomplete on-screen text phrases at multiple timestamps.",
        "The visual transition from the site to the office is abrupt.",
        "The on-screen text at 00:00:06.000 ends before the phrase is complete.",
    ]
    data["improvements"] = ["See creative opportunity: Label the advertised capability at the product frame."]
    data["recommendations"] = []
    action = "What to change: add a short on-screen label at 00:00:25.000."
    data["action_audit"] = {
        "biggest_verified_weakness": "Check a cut-off on-screen line",
        "performance_note": "Campaign performance data is not reliably linked to this creative reading.",
        "limitations": ["These observations are sampled."],
        "opportunities": [{
            "title": "Label the advertised capability at the product frame",
            "action": action,
        }],
        "findings": [
            {"title": "Check a cut-off on-screen line", "action": "What to change: read the frame before treating the line as cut off. Where: 00:00:06.000."},
            {"title": "Check a cut-off on-screen line", "action": "What to change: read the frame before treating the line as cut off. Where: 00:00:16.000."},
        ],
        "top_actions": [
            {"title": "Check a cut-off on-screen line", "action": "What to change: read the frame before treating the line as cut off. Where: 00:00:06.000."},
            {"title": "Label the advertised capability at the product frame", "action": action},
        ],
    }
    saved.data = data
    db.commit()
    before = copy.deepcopy(db.get(CreativeAnalysis, 11).data)
    question = "Give me the complete analysis report for asset 11, including transcript, speech analysis, all visual timestamps, strengths, weaknesses and recommendations."
    found = creative_answers.retrieve(db, question)
    prompt = _prompt(found)
    defects = prompt.split("**Confirmed visual defects**", 1)[1].split("**Possible issues requiring human verification**", 1)[0]
    issues = prompt.split("**Possible issues requiring human verification**", 1)[1].split("**Improvements**", 1)[0]
    improvements = prompt.split("**Improvements**", 1)[1].split("**Campaign-performance limitations**", 1)[0]
    assert "abrupt" in defects and "cut-off" not in defects.casefold() and "ends before the phrase" not in defects.casefold()
    assert "00:00:06.000" in issues and "00:00:16.000" in issues
    assert "not confirmed cut-off text" in issues
    assert prompt.count("Check a cut-off on-screen line") == 0
    assert issues.count("read the frame before treating the line as cut off") == 0
    assert improvements.count("add a short on-screen label at 00:00:25.000") == 1
    assert "add a short on-screen label at 00:00:25.000" not in defects
    assert "add a short on-screen label at 00:00:25.000" not in issues
    assert prompt.count("Label the advertised capability at the product frame") == 1
    assert "See creative opportunity" not in prompt
    for second in (0, 6, 16, 25, 30, 40):
        assert f"00:00:{second:02d}.000" in prompt
    assert TRANSCRIPT_A in prompt and "speech explains the saved attendance problem" in prompt
    assert "Campaign performance data is not reliably linked" in prompt
    assert db.get(CreativeAnalysis, 11).data == before
    assert db.query(ApiUsage).count() == 0

    def complete(messages):
        evidence = messages[-1]["content"]
        assert evidence.count("add a short on-screen label at 00:00:25.000") == 1
        return "Client report for asset 11."

    chat = ChatSession(status="running", title="Classified")
    db.add(chat)
    db.commit()
    ok = asyncio.run(BotRunner(chat_complete=complete).run_turn(chat.id, question))
    db.expire_all()
    reply = db.query(ChatMessage).filter_by(chat_id=chat.id, role="assistant").one().content
    assert ok and reply == "Client report for asset 11."
    assert db.query(ApiUsage).count() == 0


def test_a_detailed_asset_question_is_not_a_folder_search(db):
    _video(db, 274, "FZ-0001", SUMMARY_A, TRANSCRIPT_A, observations=_observations())
    _video(db, 275, "FZ-0001", SUMMARY_B, OTHER, status="failed")
    question = (
        "Analyze asset 274 completely. Separate confirmed visual defects, possible issues requiring "
        "human verification, and creative opportunities. Include the transcript, speech analysis, "
        "all six timestamped observations, strengths, weaknesses, improvements, recommended actions, "
        "uncertainty, limitations, and campaign-performance limitations. Avoid repeated points and unsupported claims."
    )
    calls = []

    def complete(messages):
        calls.append(messages[-1]["content"])
        return "Saved analysis for asset 274."

    chat = ChatSession(status="running", title="Detailed")
    db.add(chat)
    db.commit()
    ok = asyncio.run(BotRunner(chat_complete=complete).run_turn(chat.id, question))
    db.expire_all()
    reply = db.query(ChatMessage).filter_by(chat_id=chat.id, role="assistant").one().content
    assert ok and reply == "Saved analysis for asset 274."
    assert "No ad or creative folder" not in reply
    assert "asset 274" in calls[0] and "asset 275" not in calls[0]
    later = "Please include the transcript and the hook. The record to discuss is 274."
    found = creative_answers.retrieve(db, later)
    assert "asset 274" in _prompt(found) and "asset 275" not in _prompt(found)

    both = "Analyze asset 11 and asset 12. Include the transcript and the weaknesses."
    _video(db, 11, "FZ-0002", SUMMARY_A, TRANSCRIPT_A)
    _video(db, 12, "FZ-0003", SUMMARY_B, OTHER)

    def unused(messages):
        raise AssertionError("an ambiguous asset question used the model")

    choice = ChatSession(status="running", title="Choice")
    db.add(choice)
    db.commit()
    ok = asyncio.run(BotRunner(chat_complete=unused).run_turn(choice.id, both))
    db.expire_all()
    asked = db.query(ChatMessage).filter_by(chat_id=choice.id, role="assistant").one().content
    assert ok and asked.startswith("Which video") and "asset 11" in asked and "asset 12" in asked

    def rejected(messages):
        raise AssertionError("a short report command used the video model")

    report = ChatSession(status="running", title="Folder")
    db.add(report)
    db.commit()
    ok = asyncio.run(BotRunner(chat_complete=rejected).run_turn(report.id, "report FZ-0001"))
    db.expire_all()
    notice = db.query(ChatMessage).filter_by(chat_id=report.id, role="notice").one().content
    assert not ok and "No ad or creative folder" in notice
    assert db.query(ApiUsage).count() == 0


def test_placeholder_sections_use_saved_evidence_without_repeating_the_summary(db):
    summary = (
        "The ad presents FACEVIZ as a CCTV-based attendance platform for construction sites. "
        "A face-tracking mesh or smartphone graphic is not proof that biometric verification is functioning."
    )
    spoken = (
        "Your construction site has CCTV cameras, so why is workforce attendance still a manual process? "
        "With FaceViz, cameras record attendance automatically."
    )
    _video(db, 11, "FZ-0001", summary, spoken, observations=[
        {
            "timestamp": "00:00:00.000",
            "scene": "Workers at the site gate.",
            "visible": "Workers and a gate.",
            "on_screen_text": "CAUTION: WORK IN PROGRESS",
            "branding": "none visible",
            "product_or_interface": "none visible",
            "transition": "cut",
            "uncertainty": "none visible",
        },
        {
            "timestamp": "00:00:06.000",
            "scene": "A later site view.",
            "visible": "The recorded view.",
            "on_screen_text": "BOOK A DEMO FOR",
            "branding": "none visible",
            "product_or_interface": "none visible",
            "transition": "cut",
            "uncertainty": "none visible",
        },
        {
            "timestamp": "00:00:16.000",
            "scene": "Cameras at the gate.",
            "visible": "A camera pole.",
            "on_screen_text": "CCTV SURVEILLANCE, SAFETY FIRST, only adds to the workload with",
            "branding": "FACEVIZ logo appears",
            "product_or_interface": "none visible",
            "transition": "cut",
            "uncertainty": "none visible",
        },
        {
            "timestamp": "00:00:25.000",
            "scene": "A face scan at the gate.",
            "visible": "A worker at the gate.",
            "on_screen_text": "Face Scanning, REGISTERED",
            "branding": "none visible",
            "product_or_interface": "none visible",
            "transition": "cut",
            "uncertainty": "none visible",
        },
        {
            "timestamp": "00:00:30.000",
            "scene": "An office review.",
            "visible": "A person at a desk.",
            "on_screen_text": "ATTENDANCE",
            "branding": "none visible",
            "product_or_interface": "none visible",
            "transition": "cut",
            "uncertainty": "none visible",
        },
        {
            "timestamp": "00:00:40.000",
            "scene": "The end screen.",
            "visible": "A logo and a button.",
            "on_screen_text": "FACEVIZ",
            "branding": "FACEVIZ",
            "product_or_interface": "none visible",
            "transition": "cut",
            "uncertainty": "none visible",
        },
    ])
    saved = db.get(CreativeAnalysis, 11)
    data = dict(saved.data)
    data["transcript"] = spoken
    data["audio_evidence"] = spoken
    data["main_message"] = "See executive summary."
    data["hook_description"] = "See the opening observation in timestamped Visual evidence."
    data["combined_interpretation"] = summary
    data["speech_analysis"] = (
        "The voiceover contrasts manual attendance with the automated attendance claim. "
        "A face-tracking mesh or smartphone graphic is not proof that biometric verification is functioning."
    )
    data["weaknesses"] = ["The visual transition from the site to the office is abrupt."]
    data["action_audit"]["findings"] = [
        {"title": "Check a cut-off on-screen line", "action": "What to change: read the frame before treating the line as cut off. Where: 00:00:06.000."},
        {"title": "Check a cut-off on-screen line", "action": "What to change: read the frame before treating the line as cut off. Where: 00:00:16.000."},
    ]
    data["action_audit"]["top_actions"] = [
        {"title": "Check a cut-off on-screen line", "action": "What to change: read the frame before treating the line as cut off. Where: 00:00:06.000."},
        {"title": "Label the advertised capability at the product frame", "action": "What to change: add a short label at 00:00:25.000."},
    ]
    saved.data = data
    db.commit()
    before = copy.deepcopy(db.get(CreativeAnalysis, 11).data)
    question = "Give me the complete analysis report for asset 11, including the hook and speech analysis."
    found = creative_answers.retrieve(db, question)
    prompt = _prompt(found)
    message = prompt.split("**Main message**", 1)[1].split("**Hook**", 1)[0]
    hook = prompt.split("**Hook**", 1)[1].split("**Visuals**", 1)[0]
    branding = prompt.split("**Branding**", 1)[1].split("**Transcript**", 1)[0]
    speech = prompt.split("**Speech analysis**", 1)[1].split("**Call to action**", 1)[0]
    combined = prompt.split("**Combined interpretation**", 1)[1].split("**On-screen text**", 1)[0]
    issues = prompt.split("**Possible issues requiring human verification**", 1)[1].split("**Improvements**", 1)[0]
    assert "cameras record attendance automatically" in message
    assert "attendance platform" not in message and "See executive" not in message
    assert "not proof" not in message.casefold()
    assert hook.strip().endswith("still a manual process?")
    assert "Workers at the site gate." not in hook
    assert "See the opening observation" not in hook
    assert "Workers at the site gate." in prompt
    assert "FACEVIZ logo appears" in prompt and "Branding: none visible" in prompt
    assert "00:00:16" in branding and "00:00:25" in branding and "uncertain" in branding.casefold()
    assert "voiceover contrasts manual attendance" in speech
    assert "not proof" not in speech.casefold()
    assert "attendance platform" not in combined
    assert prompt.count("Check a cut-off on-screen line") == 0
    assert issues.count("not confirmed cut-off text") == 2
    assert prompt.count("Label the advertised capability at the product frame") == 1
    assert prompt.count('not proof that an observation is certain') == 1
    assert "not proof that the observation is certain" in found.messages[0]["content"]
    for second in (0, 6, 16, 25, 30, 40):
        assert f"00:00:{second:02d}.000" in prompt
    assert "**Confirmed visual defects**" in prompt
    assert "**Possible issues requiring human verification**" in prompt
    assert "**Improvements**" in prompt
    assert prompt.count("Label the advertised capability at the product frame") == 1
    assert db.get(CreativeAnalysis, 11).data == before
    assert db.query(ApiUsage).count() == 0
