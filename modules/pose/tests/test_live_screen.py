import json
import time
import urllib.request

from modules.pose.live_screen import (
    LiveScreenServer,
    build_live_screen_payload,
)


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


def test_live_screen_server_exposes_split_screen_urls():
    server = LiveScreenServer(port=0, open_browser=False, open_audio_companion=True)
    server.start()
    try:
        assert server.page_url.endswith("/echo-screen")
        assert server.display_only_url.endswith("/echo-screen?audio=off")
        assert server.audio_companion_url.endswith("/echo-screen?visual=off")
        assert server.browser_url == server.audio_companion_url
    finally:
        server.close()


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
