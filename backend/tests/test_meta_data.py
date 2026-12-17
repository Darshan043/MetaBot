from app.connectors.meta import MetaError
from app.models import AdAccount
from app.services import meta_data


class FakeClient:
    def __init__(self, refuse_extra=False):
        self.refuse_extra = refuse_extra

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        pass

    def paginate(self, path, **params):
        if path.endswith("/insights"):
            if self.refuse_extra and "unique_clicks" in params["fields"]:
                raise MetaError("not allowed", code=100)
            return iter([{"ad_id": "1", "ad_name": "A", "spend": "12.50",
                          "actions": [{"action_type": "lead", "value": "3"}],
                          "video_p25_watched_actions": [{"action_type": "video_view", "value": "9"}]}])
        return iter([{"id": "1", "effective_status": "ACTIVE", "daily_budget": "50000"}])


def account(db):
    db.add(AdAccount(id="act_1", platform="meta", name="Main", currency="INR", selected=True))
    db.commit()


def test_every_column_is_flattened_with_settings(db):
    account(db)
    report = meta_data.fetch(db, "ad", 30, "none", client_factory=lambda _db: FakeClient())
    row = report["rows"][0]
    assert row["spend"] == 12.5 and row["actions:lead"] == 3 and row["video_p25_watched_actions"] == 9
    assert row["effective_status"] == "ACTIVE" and row["daily_budget"] == 500 and row["ad_id"] == "1"
    assert "actions:lead" in report["columns"] and not report["notes"]


def test_falls_back_to_basic_columns(db):
    account(db)
    report = meta_data.fetch(db, "ad", 0, "region", client_factory=lambda _db: FakeClient(refuse_extra=True))
    assert report["rows"] and "basic columns" in report["notes"][0]
