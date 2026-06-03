import json
import re
import time
import urllib.request
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from modules.pose.live_screen import (
    LiveScreenServer,
    build_live_screen_payload,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
LIVE_SCREEN_CLIENT_PATH = REPO_ROOT / "modules" / "pose" / "live_screen_client.tsx"


def test_live_screen_server_serves_page_and_latest_state():
    payload = build_live_screen_payload(
        1400,
        {"emotion": "happiness", "confidence": 0.44},
        {"weight": 0.5, "ci": 0.2, "time": 0.7, "flow": 0.8},
        {
            "emotion": "happiness",
            "soundscape": {
                "id": "happiness",
                "name": "Happiness",
                "description": "Bright major arpeggios",
            },
            "point": {"weight": 0.5, "ci": 0.2, "time": 0.7, "flow": 0.8},
        },
        status="live",
        calibrated=True,
    )

    server = LiveScreenServer(port=0, open_browser=False)
    server.start()
    try:
        server.publish(payload)

        html = _fetch_text(server.page_url)
        state = json.loads(_fetch_text(server.state_url))

        assert "Echo Live Screen" in html
        assert state["classification"]["emotion"] == "happiness"
        assert state["soundscape"]["soundscape"]["id"] == "happiness"
        assert "previewImage" not in state
    finally:
        server.close()


def test_live_screen_server_showcase_url_preserves_override_flag():
    server = LiveScreenServer(
        port=0,
        open_browser=False,
        showcase_mode=True,
    )
    server.start()
    try:
        assert parse_qs(urlparse(server.page_url).query) == {"showcase": ["1"]}
    finally:
        server.close()


def test_live_screen_server_opens_screen_in_current_tab(monkeypatch):
    opened = {}

    def fake_open(url, new=0):
        opened["url"] = url
        opened["new"] = new
        return True

    monkeypatch.setattr("modules.pose.live_screen._reuse_existing_live_screen_tab", lambda _url: False)
    monkeypatch.setattr("modules.pose.live_screen.webbrowser.open", fake_open)

    server = LiveScreenServer(port=0, open_browser=True)
    try:
        server.start()
        assert opened == {
            "url": server.page_url,
            "new": 0,
        }
    finally:
        server.close()


def test_live_screen_server_reuses_existing_screen_tab_when_available(monkeypatch):
    opened = {"count": 0}

    def fake_open(_url, new=0):
        opened["count"] += 1
        return True

    monkeypatch.setattr("modules.pose.live_screen._reuse_existing_live_screen_tab", lambda _url: True)
    monkeypatch.setattr("modules.pose.live_screen.webbrowser.open", fake_open)

    server = LiveScreenServer(port=0, open_browser=True)
    try:
        server.start()
        assert opened["count"] == 0
    finally:
        server.close()


def test_live_screen_server_can_restart_on_the_same_localhost_port():
    first_server = LiveScreenServer(port=0, open_browser=False, shutdown_grace_seconds=0.0)
    first_server.start()
    port = urlparse(first_server.page_url).port
    first_server.close()

    assert port is not None

    second_server = LiveScreenServer(port=port, open_browser=False, shutdown_grace_seconds=0.0)
    second_server.start()
    try:
        assert urlparse(second_server.page_url).port == port
        state = json.loads(_fetch_text(second_server.state_url))
        assert state["status"] == "ready"
    finally:
        second_server.close()


def test_live_screen_client_falls_back_on_disconnect():
    source = LIVE_SCREEN_CLIENT_PATH.read_text(encoding="utf-8")

    assert 'status: "stopped"' in source
    assert "function createDisconnectedLiveState()" in source
    assert re.search(
        r"catch\s*\{\s*if \(!cancelled\)\s*\{\s*setLiveState\(",
        source,
        re.DOTALL,
    )


def test_live_screen_client_contains_showcase_prompt_mode():
    source = LIVE_SCREEN_CLIENT_PATH.read_text(encoding="utf-8")

    assert 'function parseShowcaseEnabled(searchParams: URLSearchParams)' in source
    assert "function resolveShowcaseFrame(" in source
    assert 'const SHOWCASE_PROMPT_LABEL = "How do you feel now";' in source
    assert "Echo audio companion" not in source
    assert "parseAudioEnabled" not in source


def _fetch_text(url: str, attempts: int = 20) -> str:
    last_error = None
    for _ in range(attempts):
        try:
            with urllib.request.urlopen(url, timeout=1.0) as response:
                return response.read().decode("utf-8")
        except Exception as exc:  # pragma: no cover - only exercised on transient startup races.
            last_error = exc
            time.sleep(0.05)
    raise last_error  # type: ignore[misc]
