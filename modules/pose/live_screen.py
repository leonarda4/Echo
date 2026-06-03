from __future__ import annotations

import copy
import json
import subprocess
import sys
import threading
import webbrowser
from dataclasses import dataclass, field
from datetime import datetime
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Mapping, Optional
from urllib.parse import urlencode, urlparse

LIVE_SCREEN_PAGE_PATH = "/echo-screen"
LIVE_SCREEN_STATE_PATH = "/api/echo-screen-state"
LIVE_SCREEN_DEFAULT_HOST = "127.0.0.1"
LIVE_SCREEN_DEFAULT_PORT = 8765


def create_live_screen_state(
    *,
    timestamp_ms: Optional[int] = None,
    status: str = "starting",
    calibrated: bool = False,
    classification: Optional[Mapping[str, object]] = None,
    effort: Optional[Mapping[str, float]] = None,
    soundscape: Optional[Mapping[str, object]] = None,
) -> dict[str, object]:
    return {
        "updatedAt": datetime.now().astimezone().isoformat(),
        "timestampMs": timestamp_ms,
        "status": status,
        "calibrated": calibrated,
        "classification": copy.deepcopy(classification),
        "effort": copy.deepcopy(effort),
        "soundscape": copy.deepcopy(soundscape),
    }


def build_live_screen_payload(
    timestamp_ms: int,
    emotion: Optional[Mapping[str, object]],
    effort: Optional[Mapping[str, float]],
    soundscape: Optional[Mapping[str, object]],
    *,
    status: str,
    calibrated: bool,
) -> dict[str, object]:
    return create_live_screen_state(
        timestamp_ms=timestamp_ms,
        status=status,
        calibrated=calibrated,
        classification=emotion,
        effort=effort,
        soundscape=soundscape,
    )


@dataclass
class _LiveScreenStateStore:
    _payload: dict[str, object] = field(default_factory=create_live_screen_state)
    _lock: threading.Lock = field(default_factory=threading.Lock)

    def update(self, payload: Mapping[str, object]) -> None:
        with self._lock:
            self._payload = copy.deepcopy(dict(payload))

    def snapshot(self) -> dict[str, object]:
        with self._lock:
            return copy.deepcopy(self._payload)


class _LiveScreenHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True


def _load_live_screen_page() -> bytes:
    return Path(__file__).with_name("live_screen.html").read_bytes()


def _reuse_existing_live_screen_tab(url: str) -> bool:
    if sys.platform != "darwin":
        return False

    script = f"""
set targetUrl to {json.dumps(url)}
set livePath to {json.dumps(LIVE_SCREEN_PAGE_PATH)}

on reuseChromeTab(targetUrl, livePath)
  tell application "Google Chrome"
    if not running then return false
    repeat with w in windows
      set tabIndex to 0
      repeat with t in tabs of w
        set tabIndex to tabIndex + 1
        set tabUrl to URL of t
        if tabUrl is not missing value and tabUrl contains livePath then
          set URL of t to targetUrl
          set active tab index of w to tabIndex
          set index of w to 1
          activate
          return true
        end if
      end repeat
    end repeat
  end tell
  return false
end reuseChromeTab

on reuseSafariTab(targetUrl, livePath)
  tell application "Safari"
    if not running then return false
    repeat with w in windows
      set tabIndex to 0
      repeat with t in tabs of w
        set tabIndex to tabIndex + 1
        set tabUrl to URL of t
        if tabUrl is not missing value and tabUrl contains livePath then
          set current tab of w to t
          set URL of t to targetUrl
          set index of w to 1
          activate
          return true
        end if
      end repeat
    end repeat
  end tell
  return false
end reuseSafariTab

if reuseChromeTab(targetUrl, livePath) then
  return "reused"
end if

if reuseSafariTab(targetUrl, livePath) then
  return "reused"
end if

return "missing"
"""

    try:
        completed = subprocess.run(
            ["osascript", "-"],
            input=script,
            check=False,
            capture_output=True,
            text=True,
            timeout=2.0,
        )
    except Exception:
        return False

    return completed.returncode == 0 and completed.stdout.strip() == "reused"


def _create_request_handler(
    state_store: _LiveScreenStateStore,
    page_bytes: bytes,
):
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802
            path = urlparse(self.path).path
            if path in ("/", LIVE_SCREEN_PAGE_PATH):
                self._send_bytes(page_bytes, content_type="text/html; charset=utf-8")
                return
            if path == LIVE_SCREEN_STATE_PATH:
                payload = json.dumps(state_store.snapshot()).encode("utf-8")
                self._send_bytes(payload, content_type="application/json; charset=utf-8")
                return

            self.send_error(HTTPStatus.NOT_FOUND, "Not Found")

        def log_message(self, format: str, *args) -> None:  # noqa: A003
            return

        def _send_bytes(self, payload: bytes, *, content_type: str) -> None:
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(payload)

    return Handler


@dataclass
class LiveScreenServer:
    host: str = LIVE_SCREEN_DEFAULT_HOST
    port: int = LIVE_SCREEN_DEFAULT_PORT
    open_browser: bool = True
    showcase_mode: bool = False
    publish_interval_ms: int = 100
    shutdown_grace_seconds: float = 0.25
    _state_store: _LiveScreenStateStore = field(default_factory=_LiveScreenStateStore)
    _server: Optional[_LiveScreenHTTPServer] = None
    _thread: Optional[threading.Thread] = None
    _browser_opened: bool = False
    _last_publish_ms: int = -1
    _warned: bool = False

    def start(self) -> None:
        if self._server is not None:
            return

        page_bytes = _load_live_screen_page()
        handler = _create_request_handler(self._state_store, page_bytes)
        self._server = _LiveScreenHTTPServer((self.host, self.port), handler)
        self._thread = threading.Thread(
            target=self._server.serve_forever,
            name="echo-live-screen",
            daemon=True,
        )
        self._thread.start()
        self._state_store.update(create_live_screen_state(status="ready"))
        self.maybe_open_browser()

    def maybe_open_browser(self) -> None:
        if self._browser_opened or not self.open_browser:
            return
        self._browser_opened = True
        try:
            if _reuse_existing_live_screen_tab(self.page_url):
                return
            webbrowser.open(self.page_url, new=0)
        except Exception as exc:
            if not self._warned:
                self._warned = True
                print(f"Warning: failed to open live screen {self.page_url}: {exc}")

    @property
    def page_url(self) -> str:
        return self.build_page_url()

    def build_page_url(
        self,
        *,
        showcase: Optional[bool] = None,
    ) -> str:
        host, port = self._resolved_address()
        query: dict[str, str] = {}
        if showcase if showcase is not None else self.showcase_mode:
            query["showcase"] = "1"
        query_string = f"?{urlencode(query)}" if query else ""
        return f"http://{host}:{port}{LIVE_SCREEN_PAGE_PATH}{query_string}"

    @property
    def state_url(self) -> str:
        host, port = self._resolved_address()
        return f"http://{host}:{port}{LIVE_SCREEN_STATE_PATH}"

    def should_publish(self, timestamp_ms: int) -> bool:
        return (
            self._last_publish_ms < 0
            or timestamp_ms - self._last_publish_ms >= self.publish_interval_ms
        )

    def publish(self, payload: Mapping[str, object]) -> None:
        self._state_store.update(payload)

    def publish_state(
        self,
        timestamp_ms: int,
        emotion: Optional[Mapping[str, object]],
        effort: Optional[Mapping[str, float]],
        soundscape: Optional[Mapping[str, object]],
        *,
        status: str,
        calibrated: bool,
    ) -> None:
        self.publish(
            build_live_screen_payload(
                timestamp_ms,
                emotion,
                effort,
                soundscape,
                status=status,
                calibrated=calibrated,
            )
        )
        self._last_publish_ms = timestamp_ms

    def close(self) -> None:
        if self._server is None:
            return

        self._state_store.update(create_live_screen_state(status="stopped"))
        if self.shutdown_grace_seconds > 0:
            threading.Event().wait(self.shutdown_grace_seconds)
        self._server.shutdown()
        self._server.server_close()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
        self._server = None
        self._thread = None
        self._last_publish_ms = -1

    def _resolved_address(self) -> tuple[str, int]:
        if self._server is None:
            return self.host, self.port

        host, port = self._server.server_address[:2]
        return str(host), int(port)
