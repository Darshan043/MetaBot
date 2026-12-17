from datetime import date, timedelta

import httpx
import pytest

from app.connectors.meta import MetaClient, MetaError
from app.models import Ad, AdAccount, AdAsset, Asset, DailyInsight, SyncRun
from app.services import config_store, metrics, sample_data, sync

TOKEN = "SECRET-TOKEN"


def client_for(handler, secret=""):
    return MetaClient(TOKEN, secret, http=httpx.Client(transport=httpx.MockTransport(handler)),
                      sleep=lambda _s: None)


def test_pagination_keeps_cursor_and_token_stays_in_header():
    seen = []

    def handler(request):
        seen.append(request)
        if "after" not in request.url.params:
            return httpx.Response(200, json={"data": [{"n": 1}], "paging": {
                "next": "https://graph.facebook.com/v26.0/x?after=abc"}})
        return httpx.Response(200, json={"data": [{"n": 2}]})

    with client_for(handler, secret="a" * 32) as client:
        assert [i["n"] for i in client.paginate("x")] == [1, 2]
    assert seen[1].url.params["after"] == "abc" and "appsecret_proof" in seen[1].url.params
    assert all(TOKEN not in str(r.url) and r.headers["authorization"] == f"Bearer {TOKEN}" for r in seen)


def test_truncated_app_secret_is_ignored():
    def handler(request):
        assert "appsecret_proof" not in request.url.params
        return httpx.Response(200, json={"id": "1"})

    with client_for(handler, secret="3a" * 10) as client:
        client.me()


def test_rate_limit_is_retried_and_bad_token_is_not():
    calls = []

    def limited(_request):
        calls.append(1)
        if len(calls) < 3:
            return httpx.Response(400, json={"error": {"code": 17, "message": "limit"}})
        return httpx.Response(200, json={"id": "1"})

    with client_for(limited) as client:
        assert client.me() == {"id": "1"} and len(calls) == 3

    def invalid(_request):
        calls.append(1)
        return httpx.Response(400, json={"error": {
            "code": 190, "message": "bad access_token=SECRET-TOKEN"}})

    calls.clear()
    with client_for(invalid) as client, pytest.raises(MetaError) as error:
        client.me()
    assert len(calls) == 1 and error.value.code == 190 and TOKEN not in str(error.value)


def test_page_token_is_explained():
    def handler(_request):
        return httpx.Response(400, json={"error": {
            "code": 100, "message": "(#100) Tried accessing nonexisting field (adaccounts)"}})

    with client_for(handler) as client, pytest.raises(MetaError, match="Page access token"):
        client.ad_accounts()


@pytest.mark.parametrize("creative,expected", [
    ({"id": "1", "image_hash": "h"}, [("image", "h")]),
    ({"id": "1", "object_story_spec": {"video_data": {"video_id": "v"}}}, [("video", "v")]),
    ({"id": "1", "object_story_spec": {"link_data": {"child_attachments": [
        {"image_hash": "a"}, {"video_id": "b"}]}}}, [("image", "a"), ("video", "b")]),
    ({"id": "1", "asset_feed_spec": {"images": [{"hash": "a"}], "videos": [{"video_id": "v"}]}},
     [("video", "v"), ("image", "a")]),
    ({"id": "9"}, [("unknown", "creative-9")]),
    (None, []),
])
def test_creative_shapes(creative, expected):
    assert [(a["kind"], a["external_id"]) for a in sync.creative_assets(creative)] == expected


class FakeMeta:
    def __init__(self, fail_insights=False):
        self.fail_insights = fail_insights

    def __enter__(self):
        return self

    def __exit__(self, *_):
        pass

    def ad_accounts(self):
        return [{"id": "act_1", "name": "Real", "currency": "INR"}]

    def campaigns(self, _a):
        return [{"id": "c1", "name": "Campaign", "objective": "OUTCOME_LEADS"}]

    def adsets(self, _a):
        return [{"id": "s1", "campaign_id": "c1", "name": "Set",
                 "targeting": {"geo_locations": {"countries": ["IN"]}, "age_min": 25, "age_max": 40}}]

    def ads(self, _a):
        return [{"id": "ad1", "name": "Ad", "campaign_id": "c1", "adset_id": "s1",
                 "created_time": "2026-01-02T00:00:00+0000",
                 "creative": {"id": "cr1", "image_hash": "h1", "title": "Hello"}}]

    def daily_ad_insights(self, _a, since, until):
        if self.fail_insights:
            raise MetaError("Meta error 100: nope")
        if until != date.today():
            return []
        day = (date.today() - timedelta(days=1)).isoformat()
        return [{"ad_id": ad, "date_start": day, "spend": "10.5", "impressions": "100",
                 "actions": [{"action_type": "lead", "value": "2"}, {"action_type": "video_view", "value": "7"}],
                 "video_thruplay_watched_actions": [{"action_type": "video_view", "value": "3"}]}
                for ad in ("ad1", "deleted_ad")]

    def account_reach(self, *_):
        return 80

    def image_urls(self, _a, _hashes):
        return {"h1": "https://cdn.example/h1.png"}

    def video(self, _id):
        return {}

    def download(self, _url, stem):
        path = stem.with_suffix(".png")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"\x89PNG")
        return path


def run_sync(db, fake):
    config_store.put(db, "backfill_days", 14)
    db.commit()
    run = sync.create_run(db, "manual")
    sync.execute_run(run.id, client_factory=lambda _db: fake)
    db.expire_all()
    return db.get(SyncRun, run.id)


def test_full_sync_replaces_sample_and_is_repeatable(db):
    sample_data.load(db)
    run = run_sync(db, FakeMeta())
    assert run.status == "success", run.message
    assert run.kind == "backfill"  # first sync loads history
    assert not sample_data.present(db)
    assert db.get(Ad, "deleted_ad") is not None  # spend of deleted ads is kept
    assert db.get(DailyInsight, ("ad1", date.today() - timedelta(days=1))).thruplays == 3
    asset = db.query(Asset).one()
    assert asset.file_path.endswith("h1.png") and asset.headline == "Hello"
    [total] = metrics.aggregate(db, metrics.load_rows(db, date.today() - timedelta(days=7), date.today()))
    assert (total["spend"], total["conversions"]) == (21.0, 4)

    again = run_sync(db, FakeMeta())
    assert again.status == "success" and again.kind == "manual"
    assert db.query(DailyInsight).count() == 2 and db.query(AdAsset).count() == 1


def test_sync_links_folder_files_and_keeps_them(db):
    from app.services import folders

    path = folders.root() / "FZ-0001"
    path.mkdir(parents=True)
    (path / "a.png").write_bytes(b"\x89PNG folder file")
    folders.scan(db, now=__import__("time").time() + 100)

    class Coded(FakeMeta):
        def ads(self, account):
            return [{**super().ads(account)[0], "name": "Ad FZ-0001"}]

    for _ in range(2):
        assert run_sync(db, Coded()).status == "success"
        [link] = db.query(AdAsset)
        assert db.get(Asset, link.asset_id).source == "folder"


def test_failed_account_marks_run_failed(db):
    run = run_sync(db, FakeMeta(fail_insights=True))
    assert run.status == "failed" and "nope" in run.message and run.finished_at


def test_only_one_sync_at_a_time(db):
    sync.create_run(db, "manual")
    with pytest.raises(sync.SyncBusy):
        sync.create_run(db, "manual")


def test_sample_refused_when_real_accounts_exist(db):
    db.add(AdAccount(id="act_1", platform="meta", name="Real"))
    db.commit()
    with pytest.raises(sample_data.RealDataPresent):
        sample_data.load(db)
