import numpy as np

from modules.pose import run_pose


class _FakeCapture:
    def __init__(self, opened=True, frames=None):
        self._opened = opened
        self._frames = list(frames or [])
        self.released = False

    def isOpened(self):
        return self._opened

    def read(self):
        if self._frames:
            return self._frames.pop(0)
        return False, None

    def release(self):
        self.released = True


def test_read_first_frame_with_retry_allows_camera_warmup(monkeypatch):
    frame = np.zeros((4, 4, 3), dtype=np.uint8)
    cap = _FakeCapture(frames=[(False, None), (False, None), (True, frame)])
    monkeypatch.setattr(run_pose.time, "sleep", lambda _: None)

    ok, first_frame = run_pose._read_first_frame_with_retry(cap, timeout_seconds=0.5)

    assert ok is True
    assert first_frame is frame


def test_open_capture_camera_falls_back_to_avfoundation(monkeypatch):
    fallback_frame = np.zeros((2, 2, 3), dtype=np.uint8)
    default_cap = _FakeCapture(opened=True)
    avfoundation_cap = _FakeCapture(opened=True)

    def fake_video_capture(target, backend=None):
        assert target == 0
        if backend == 1200:
            return avfoundation_cap
        return default_cap

    def fake_read_first_frame(cap, timeout_seconds):
        assert timeout_seconds == run_pose.CAMERA_WARMUP_SECONDS
        if cap is avfoundation_cap:
            return True, fallback_frame
        return False, None

    monkeypatch.setattr(run_pose, "_camera_backend_candidates", lambda: [("default", None), ("avfoundation", 1200)])
    monkeypatch.setattr(run_pose.cv2, "VideoCapture", fake_video_capture)
    monkeypatch.setattr(run_pose, "_read_first_frame_with_retry", fake_read_first_frame)

    source = run_pose.InputSource(capture_target=0, label="camera:0", file_path=None, is_live=True)
    cap, first_frame = run_pose._open_capture(source)

    assert cap is avfoundation_cap
    assert first_frame is fallback_frame
    assert default_cap.released is True
