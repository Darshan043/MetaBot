"""Read-only Meta Marketing API client. Only GET requests are ever made."""

import hashlib
import hmac
import json
import re
import time
from collections.abc import Iterator
from datetime import date
from pathlib import Path
from typing import Any

import httpx

RATE_LIMIT_CODES = {4, 17, 32, 613, *range(80000, 80015)}
MAX_ATTEMPTS = 5
MAX_MEDIA_BYTES = 200 * 1024 * 1024

INSIGHT_FIELDS = (
    "ad_id,date_start,spend,impressions,reach,clicks,inline_link_clicks,actions,action_values,"
    "video_thruplay_watched_actions,video_p25_watched_actions,video_p50_watched_actions,"
    "video_p75_watched_actions,video_p100_watched_actions"
)
CREATIVE_FIELDS = (
    "id,object_type,image_hash,image_url,video_id,thumbnail_url,title,body,call_to_action_type,"
    "object_story_spec,asset_feed_spec"
)


class MetaError(RuntimeError):
    def __init__(self, message: str, code: int | None = None, transient: bool = False):
        super().__init__(message)
        self.code = code
        self.transient = transient


def _scrub(message: str) -> str:
    """Never let a token end up in a log or an API response."""
    return re.sub(r"(access_token|appsecret_proof)=[^&\s]+", r"\1=***", message)


class MetaClient:
    def __init__(self, token: str, app_secret: str = "", version: str = "v26.0",
                 http: httpx.Client | None = None, sleep=time.sleep):
        if not token:
            raise MetaError("No Meta access token is configured. Add it on the Config page.")
        self.base = f"https://graph.facebook.com/{version}"
        self._headers = {"Authorization": f"Bearer {token}"}
        self._params: dict[str, str] = {}
        # A real app secret is 32 hex characters. A truncated one would make every call fail.
        if re.fullmatch(r"[0-9a-fA-F]{32}", app_secret or ""):
            self._params["appsecret_proof"] = hmac.new(
                app_secret.encode(), token.encode(), hashlib.sha256
            ).hexdigest()
        self.http = http or httpx.Client(timeout=90)
        self._sleep = sleep

    def close(self) -> None:
        self.http.close()

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        self.close()

    def _request(self, url: str, params: dict | None) -> dict:
        for attempt in range(1, MAX_ATTEMPTS + 1):
            try:
                response = self.http.get(url, params=params, headers=self._headers)
                payload = response.json()
            except (httpx.HTTPError, ValueError) as exc:
                error = MetaError(f"Could not reach Meta: {_scrub(str(exc))}", transient=True)
            else:
                if response.status_code < 400 and "error" not in payload:
                    return payload
                detail = payload.get("error", {})
                code = detail.get("code")
                error = MetaError(
                    _scrub(f"Meta error {code}: {detail.get('message', response.status_code)}"),
                    code=code,
                    transient=bool(detail.get("is_transient")) or code in RATE_LIMIT_CODES
                    or response.status_code >= 500,
                )
            if not error.transient or attempt == MAX_ATTEMPTS:
                raise error
            self._sleep(min(120, 5 * 2 ** attempt))
        raise AssertionError("unreachable")

    def get(self, path: str, **params: Any) -> dict:
        query = {k: v if isinstance(v, str) else json.dumps(v) for k, v in params.items()}
        return self._request(f"{self.base}/{path.lstrip('/')}", {**self._params, **query})

    def paginate(self, path: str, **params: Any) -> Iterator[dict]:
        payload = self.get(path, **params)
        while True:
            yield from payload.get("data", [])
            next_url = payload.get("paging", {}).get("next")
            if not next_url:
                return
            # Merge rather than pass params=, which would drop the cursor already in the URL.
            payload = self._request(str(httpx.URL(next_url).copy_merge_params(self._params)), None)

    # --- account and structure -------------------------------------------------

    def me(self) -> dict:
        return self.get("me", fields="id,name")

    def _user_edge(self, path: str, **params: Any) -> list[dict]:
        """Read an edge that exists for users and system users but not for Pages."""
        try:
            return list(self.paginate(path, **params))
        except MetaError as exc:
            if exc.code == 100 and "nonexisting field" in str(exc):
                raise MetaError(
                    "This is a Page access token, which cannot read ad accounts. Generate a System User "
                    "token with the ads_read permission in Meta Business Settings.", code=100) from None
            raise

    def permissions(self) -> list[str]:
        return [p["permission"] for p in self._user_edge("me/permissions") if p.get("status") == "granted"]

    def ad_accounts(self) -> list[dict]:
        return self._user_edge("me/adaccounts", fields="id,name,currency,timezone_name,account_status",
                               limit="200")

    def campaigns(self, account_id: str) -> Iterator[dict]:
        return self.paginate(f"{account_id}/campaigns", fields="id,name,objective,effective_status", limit="200")

    def adsets(self, account_id: str) -> Iterator[dict]:
        return self.paginate(f"{account_id}/adsets",
                             fields="id,campaign_id,name,effective_status,optimization_goal,targeting",
                             limit="200")

    def ads(self, account_id: str) -> Iterator[dict]:
        return self.paginate(
            f"{account_id}/ads",
            fields=f"id,name,campaign_id,adset_id,effective_status,created_time,creative{{{CREATIVE_FIELDS}}}",
            limit="50",
        )

    # --- performance -------------------------------------------------------------

    def daily_ad_insights(self, account_id: str, since: date, until: date) -> Iterator[dict]:
        return self.paginate(
            f"{account_id}/insights",
            level="ad", time_increment="1", fields=INSIGHT_FIELDS,
            time_range={"since": since.isoformat(), "until": until.isoformat()},
            # Match the attribution setting shown in Ads Manager.
            use_unified_attribution_setting="true",
            limit="500",
        )

    def account_reach(self, account_id: str, since: date, until: date) -> int:
        data = self.get(f"{account_id}/insights", fields="reach",
                        time_range={"since": since.isoformat(), "until": until.isoformat()}).get("data", [])
        return int(data[0].get("reach", 0)) if data else 0

    # --- creative media ------------------------------------------------------------

    def image_urls(self, account_id: str, hashes: list[str]) -> dict[str, str]:
        urls: dict[str, str] = {}
        for start in range(0, len(hashes), 50):
            for item in self.paginate(f"{account_id}/adimages", hashes=hashes[start:start + 50],
                                      fields="hash,url"):
                if item.get("url"):
                    urls[item["hash"]] = item["url"]
        return urls

    def video(self, video_id: str) -> dict:
        return self.get(video_id, fields="source,picture")

    def download(self, url: str, destination_stem: Path) -> Path:
        """Download media from a signed CDN URL. No credentials are sent with the request."""
        extensions = {"image/jpeg": ".jpg", "image/png": ".png", "image/gif": ".gif",
                      "image/webp": ".webp", "video/mp4": ".mp4", "video/quicktime": ".mov"}
        if httpx.URL(url).scheme != "https":
            raise MetaError("Refusing to download media over an insecure URL.")
        partial = destination_stem.with_suffix(".part")
        try:
            with self.http.stream("GET", url, follow_redirects=True) as response:
                response.raise_for_status()
                content_type = response.headers.get("content-type", "").split(";")[0].strip()
                if content_type not in extensions:
                    raise MetaError(f"Unsupported media type: {content_type or 'unknown'}")
                destination_stem.parent.mkdir(parents=True, exist_ok=True)
                size = 0
                with partial.open("wb") as handle:
                    for chunk in response.iter_bytes():
                        size += len(chunk)
                        if size > MAX_MEDIA_BYTES:
                            raise MetaError("Media file is larger than 200 MB.")
                        handle.write(chunk)
            final = destination_stem.with_suffix(extensions[content_type])
            partial.replace(final)
            return final
        except httpx.HTTPError as exc:
            raise MetaError(f"Media download failed: {type(exc).__name__}") from exc
        finally:
            partial.unlink(missing_ok=True)
