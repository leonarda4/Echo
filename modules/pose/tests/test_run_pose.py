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


class _FakeExtractor:
    def __init__(self, calibrated=True, ci_state=None):
        self._calibrated = calibrated
        self._ci_state = ci_state

    def is_calibrated(self):
        return self._calibrated

    def get_status(self):
        return "live" if self._calibrated else "waiting for pose"

    def get_ci_overlay_state(self):
        return self._ci_state


class _FakeLiveScreenServer:
    instances = []

    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.started = False
        self.closed = False
        self.page_url = "http://127.0.0.1:8765/echo-screen?showcase=1"
        type(self).instances.append(self)

    def start(self):
        self.started = True

    def close(self):
        self.closed = True


def _single_frame_classifier():
    return run_pose.EmotionClassifier(
        window=1,
        min_frames=1,
        hysteresis_frames=0,
        window_by_emotion={emotion: 1 for emotion in run_pose.EMOTION_PROTOTYPES},
    )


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


def test_classify_emotion_uses_effort_weight_and_ci():
    classifier = _single_frame_classifier()
    emotion = run_pose._classify_emotion(
        {
            "weight": 0.7,
            "time": 0.4,
            "space": 0.5,
            "flow": 0.6,
            "ci": 0.2,
        },
        classifier,
    )

    assert emotion is not None
    assert emotion["emotion"] == "happiness"
    assert emotion["confidence"] == emotion["scores"]["happiness"]


def test_graph_panel_only_tracks_core_signals():
    assert run_pose.GRAPH_KEYS == ("weight", "ci", "time", "flow")


def test_graph_panel_uses_fixed_unit_bounds_for_core_signals():
    assert run_pose._graph_bounds("weight", [0.49, 0.51]) == (0.0, 1.0)
    assert run_pose._graph_bounds("ci", [0.1, 0.9]) == (0.0, 1.0)
    assert run_pose._graph_bounds("time", [0.2, 0.25]) == (0.0, 1.0)
    assert run_pose._graph_bounds("flow", [0.6, 0.61]) == (0.0, 1.0)


def test_classify_emotion_uses_windowed_classifier_when_provided():
    classifier = _single_frame_classifier()
    expected_classifier = _single_frame_classifier()
    effort = {
        "weight": 0.8,
        "time": 0.5,
        "space": 0.5,
        "flow": 0.35,
        "ci": 0.35,
    }

    expected = expected_classifier.update(effort)
    emotion = run_pose._classify_emotion(effort, classifier)

    assert emotion is not None
    assert expected is not None
    assert emotion == expected


def test_build_feature_record_includes_emotion_payload():
    effort = {"weight": 0.7, "ci": 0.2}
    emotion = {
        "emotion": "happiness",
        "confidence": 0.31,
        "scores": {"happiness": 0.31, "anger": 0.29},
    }
    soundscape = {
        "emotion": "happiness",
        "confidence": 0.31,
        "soundscape": {
            "id": "happiness",
            "name": "Happiness",
        },
        "pointControls": {
            "availableSources": ["preset", "manual", "motion"],
        },
    }

    record = run_pose._build_feature_record(
        frame_index=12,
        timestamp_ms=400,
        landmarks=[],
        effort=effort,
        emotion=emotion,
        extractor=_FakeExtractor(calibrated=True),
        soundscape=soundscape,
    )

    assert record["frame_index"] == 12
    assert record["calibrated"] is True
    assert record["effort"] == effort
    assert record["emotion"] == emotion
    assert record["soundscape"] == soundscape


def test_build_session_csv_row_includes_effort_and_classification_fields():
    effort = {
        "weight": 0.7,
        "time": 0.4,
        "space": 0.6,
        "flow": 0.3,
        "qom": 1.2,
        "static_tension": 0.2,
        "fluency": 0.8,
        "bound_ratio": 0.1,
        "impulsiveness": 0.9,
        "vel_var": 0.15,
        "directness": 0.55,
        "ci": 0.25,
    }
    emotion = {
        "emotion": "happiness",
        "confidence": 0.61,
        "candidate_emotion": "determination",
        "candidate_confidence": 0.25,
        "scores": {
            "sadness": 0.03,
            "serenity": 0.05,
            "happiness": 0.61,
            "anger": 0.11,
            "fear": 0.07,
            "determination": 0.13,
        },
        "point": {
            "weight": 0.66,
            "ci": 0.22,
            "time": 0.51,
            "flow": 0.74,
        },
    }
    soundscape = {
        "emotion": "happiness",
        "soundscape": {
            "id": "happiness",
            "name": "Happiness",
        },
    }

    row = run_pose._build_session_csv_row(
        frame_index=12,
        timestamp_ms=400,
        landmarks=[run_pose.Landmark(0.1, 0.2, 0.0, 1.0)] * 33,
        effort=effort,
        emotion=emotion,
        extractor=_FakeExtractor(calibrated=True),
        soundscape=soundscape,
    )

    assert row["frame_index"] == 12
    assert row["status"] == "live"
    assert row["calibrated"] is True
    assert row["landmarks_detected"] == 33
    assert row["effort_weight"] == effort["weight"]
    assert row["effort_ci"] == effort["ci"]
    assert row["classification_emotion"] == "happiness"
    assert row["classification_confidence"] == emotion["confidence"]
    assert row["classification_candidate_emotion"] == "determination"
    assert row["classification_score_happiness"] == emotion["scores"]["happiness"]
    assert row["classification_point_flow"] == emotion["point"]["flow"]
    assert row["soundscape_id"] == "happiness"
    assert row["soundscape_name"] == "Happiness"


def test_resolve_output_paths_adds_default_session_csv_for_video():
    source = run_pose.InputSource(
        capture_target="demo.mov",
        label="demo.mov",
        file_path=run_pose.Path("clips/demo.mov"),
        is_live=False,
    )

    output_path, features_path, session_csv_path = run_pose._resolve_output_paths(
        source,
        output_path=None,
        features_output_path=None,
        session_csv_output_path=None,
    )

    assert output_path == run_pose.Path("data/processed/demo_pose.mp4")
    assert features_path == run_pose.Path("data/processed/demo_features.json")
    assert session_csv_path == run_pose.Path("data/processed/demo_session.csv")


def test_default_live_output_path_picks_next_camera_pose_id(tmp_path):
    (tmp_path / "camera_pose.mp4").write_bytes(b"")
    (tmp_path / "camera_pose1.mp4").write_bytes(b"")
    (tmp_path / "camera_pose2.mp4").write_bytes(b"")
    (tmp_path / "camera_pose_notes.txt").write_text("ignore me", encoding="utf-8")

    path = run_pose._default_live_output_path(tmp_path)

    assert path == tmp_path / "camera_pose3.mp4"


def test_resolve_output_paths_defaults_live_session_to_next_recording_bundle(tmp_path, monkeypatch):
    monkeypatch.setattr(run_pose, "_default_live_output_path", lambda: tmp_path / "camera_pose4.mp4")
    source = run_pose.InputSource(
        capture_target=0,
        label="camera:0",
        file_path=None,
        is_live=True,
    )

    output_path, features_path, session_csv_path = run_pose._resolve_output_paths(
        source,
        output_path=None,
        features_output_path=None,
        session_csv_output_path=None,
    )

    assert output_path == tmp_path / "camera_pose4.mp4"
    assert features_path == tmp_path / "camera_pose4_features.json"
    assert session_csv_path == tmp_path / "camera_pose4_session.csv"


def test_resolve_output_paths_skips_default_live_recording_when_disabled():
    source = run_pose.InputSource(
        capture_target=0,
        label="camera:0",
        file_path=None,
        is_live=True,
    )

    output_path, features_path, session_csv_path = run_pose._resolve_output_paths(
        source,
        output_path=None,
        features_output_path=None,
        session_csv_output_path=None,
        auto_record_live=False,
    )

    assert output_path is None
    assert features_path is None
    assert session_csv_path is None


def test_write_features_json_includes_soundscape_presets(tmp_path):
    features_path = tmp_path / "features.json"
    source = run_pose.InputSource(
        capture_target="demo.mov",
        label="demo.mov",
        file_path=tmp_path / "demo.mov",
        is_live=False,
    )

    run_pose._write_features_json(
        features_path=features_path,
        source=source,
        output_path=tmp_path / "demo_pose.mp4",
        fps=24.0,
        width=640,
        height=480,
        soundscape_presets={"happiness": {"soundscape": {"id": "happiness"}}},
        frames=[{"frame_index": 0}],
    )

    payload = features_path.read_text(encoding="utf-8")

    assert '"soundscape_presets"' in payload
    assert '"happiness"' in payload


def test_draw_emotion_overlay_modifies_frame_when_emotion_available():
    frame = np.zeros((240, 320, 3), dtype=np.uint8)
    emotion = {
        "emotion": "happiness",
        "confidence": 0.33,
        "scores": {
            "happiness": 0.33,
            "anger": 0.24,
            "fear": 0.18,
            "serenity": 0.15,
            "sadness": 0.10,
        },
    }

    output = run_pose._draw_emotion_overlay(frame.copy(), emotion, _FakeExtractor(calibrated=True))

    assert output.shape == frame.shape
    assert np.any(output != frame)

def test_draw_ci_bbox_overlay_modifies_frame_when_ci_state_available():
    frame = np.zeros((240, 320, 3), dtype=np.uint8)
    ci_state = {
        "left": 92.0,
        "top": 40.0,
        "right": 188.0,
        "bottom": 196.0,
        "center_x": 140.0,
        "center_y": 118.0,
        "width": 96.0,
        "height": 156.0,
        "area": 14976.0,
        "reference_width": 130.0,
        "reference_height": 180.0,
        "reference_area": 23400.0,
        "area_ratio": 0.64,
        "calibrated": True,
        "status": "live",
    }

    output = run_pose._draw_ci_bbox_overlay(
        frame.copy(),
        {"ci": 0.36},
        _FakeExtractor(calibrated=True, ci_state=ci_state),
    )

    assert output.shape == frame.shape
    assert np.any(output != frame)


def test_parse_args_supports_screen_mode_only(monkeypatch):
    monkeypatch.setattr(
        "sys.argv",
        ["run_pose.py", "--camera", "0", "--screen"],
    )

    args = run_pose.parse_args()

    assert args.camera == 0
    assert args.screen is True


def test_parse_args_supports_no_record(monkeypatch):
    monkeypatch.setattr(
        "sys.argv",
        ["run_pose.py", "--camera", "0", "--screen", "--no-record"],
    )

    args = run_pose.parse_args()

    assert args.camera == 0
    assert args.screen is True
    assert args.no_record is True


def test_parse_args_supports_showcase(monkeypatch):
    monkeypatch.setattr(
        "sys.argv",
        ["run_pose.py", "--showcase"],
    )

    args = run_pose.parse_args()

    assert args.showcase is True


def test_run_showcase_mode_starts_override_server_without_pose_capture(monkeypatch):
    _FakeLiveScreenServer.instances.clear()
    monkeypatch.setattr(run_pose, "LiveScreenServer", _FakeLiveScreenServer)
    monkeypatch.setattr(
        run_pose,
        "_resolve_input_source",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("pose capture should be skipped")),
    )

    sleep_calls = {"count": 0}

    def fake_sleep(_seconds):
        sleep_calls["count"] += 1
        raise KeyboardInterrupt

    monkeypatch.setattr(run_pose.time, "sleep", fake_sleep)

    run_pose.run(
        open_live_screen=False,
        showcase_mode=True,
    )

    assert sleep_calls["count"] == 1
    assert len(_FakeLiveScreenServer.instances) == 1
    server = _FakeLiveScreenServer.instances[0]
    assert server.started is True
    assert server.closed is True
    assert server.kwargs["showcase_mode"] is True
    assert server.kwargs["open_browser"] is True


def test_parse_args_rejects_removed_visual_tab_flag(monkeypatch):
    monkeypatch.setattr(
        "sys.argv",
        ["run_pose.py", "--camera", "0", "--visual-tab"],
    )

    try:
        run_pose.parse_args()
    except SystemExit as exc:
        assert exc.code == 2
    else:
        raise AssertionError("Expected argparse to reject --visual-tab")


def test_parse_args_rejects_removed_screen_audio_companion_flag(monkeypatch):
    monkeypatch.setattr(
        "sys.argv",
        ["run_pose.py", "--camera", "0", "--screen-audio-companion"],
    )

    try:
        run_pose.parse_args()
    except SystemExit as exc:
        assert exc.code == 2
    else:
        raise AssertionError("Expected argparse to reject --screen-audio-companion")
