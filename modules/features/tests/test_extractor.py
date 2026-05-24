import csv

import numpy as np

from modules.features.extractor import LMAExtractor, RAW_SIGNAL_KEYS


def _make_landmarks(xs, ys, vis=1.0):
    return [(float(x), float(y), 0.0, float(vis)) for x, y in zip(xs, ys)]


def _stationary_frame(n=33, x=0.5, y=0.5):
    return _make_landmarks([x] * n, [y] * n, vis=1.0)


def _smooth_frame(n=33, t=0, speed=0.001):
    xs = [0.4 + speed * t for _ in range(n)]
    ys = [0.4 + speed * t for _ in range(n)]
    return _make_landmarks(xs, ys, vis=1.0)


def _jitter_frame(n=33, rng=None):
    rng = rng or np.random.default_rng(0)
    xs = rng.normal(0.5, 0.02, size=n)
    ys = rng.normal(0.5, 0.02, size=n)
    return _make_landmarks(xs, ys, vis=1.0)


def _pose_frame(scale=1.0, center_x=0.5, center_y=0.5):
    xs = []
    ys = []
    for idx in range(33):
        col = (idx % 5) - 2
        row = (idx // 5) - 3
        xs.append(float(np.clip(center_x + col * 0.025 * scale, 0.05, 0.95)))
        ys.append(float(np.clip(center_y + row * 0.03 * scale, 0.05, 0.95)))
    return _make_landmarks(xs, ys, vis=1.0)


def _moving_pose_sequence(count, start_x=0.5, delta_x=0.0, scale=1.0, center_y=0.5):
    return [
        _pose_frame(scale=scale, center_x=start_x + delta_x * (i + 1), center_y=center_y)
        for i in range(count)
    ]


def _finish_calibration(ex, frame=None, start_frame=0):
    frame = frame or _stationary_frame()
    for frame_index in range(start_frame, start_frame + ex.calibration_frames):
        assert ex.update(frame, frame_index) is None
    return start_frame + ex.calibration_frames


def test_calibration_holds_output_until_complete():
    ex = LMAExtractor(frame_width=640, frame_height=480, calibration_frames=2)

    assert ex.update(_stationary_frame(), 0) is None
    assert ex.get_status() == "calibrating (1/2)"
    assert not ex.is_calibrated()

    assert ex.update(_stationary_frame(), 1) is None
    assert ex.get_status() == "live"
    assert ex.is_calibrated()

    out = ex.update(_smooth_frame(t=2), 2)

    assert out is not None


def test_output_contains_all_signal_keys():
    ex = LMAExtractor(frame_width=640, frame_height=480, calibration_frames=1)

    next_frame = _finish_calibration(ex)
    out = ex.update(_smooth_frame(t=1), next_frame)

    assert out is not None
    assert tuple(out.keys()) == RAW_SIGNAL_KEYS


def test_qom_increases_when_body_moves():
    ex = LMAExtractor(frame_width=640, frame_height=480, calibration_frames=3)

    next_frame = _finish_calibration(ex)
    still = [
        ex.update(_stationary_frame(), next_frame + i)
        for i in range(5)
    ]
    moving = [
        ex.update(_smooth_frame(t=10 + i, speed=0.01), next_frame + 5 + i)
        for i in range(5)
    ]

    assert moving[-1]["qom"] > still[-1]["qom"]
    assert 0.0 <= moving[-1]["weight"] <= 1.0


def test_weight_is_stable_after_high_energy_history():
    baseline = LMAExtractor(frame_width=640, frame_height=480, calibration_frames=5)
    bursty = LMAExtractor(frame_width=640, frame_height=480, calibration_frames=5)

    calib_frame = _pose_frame(scale=1.0, center_x=0.5, center_y=0.5)
    next_frame = _finish_calibration(baseline, frame=calib_frame)
    _finish_calibration(bursty, frame=calib_frame)

    moderate_frames = _moving_pose_sequence(count=40, start_x=0.5, delta_x=0.002)
    baseline_weights = [
        baseline.update(frame, next_frame + i)["weight"]
        for i, frame in enumerate(moderate_frames)
    ]

    burst_frames = _moving_pose_sequence(count=20, start_x=0.5, delta_x=0.01)
    for i, frame in enumerate(burst_frames):
        bursty.update(frame, next_frame + i)

    burst_end_x = 0.5 + (0.01 * 20)
    moderate_after_burst = _moving_pose_sequence(
        count=40,
        start_x=burst_end_x,
        delta_x=0.002,
    )
    bursty_weights = [
        bursty.update(frame, next_frame + len(burst_frames) + i)["weight"]
        for i, frame in enumerate(moderate_after_burst)
    ]

    assert np.isclose(
        np.mean(baseline_weights[-8:]),
        np.mean(bursty_weights[-8:]),
        atol=0.05,
    )


def test_jittery_flow_lower_than_smooth():
    smooth_ex = LMAExtractor(frame_width=640, frame_height=480, calibration_frames=5)
    jitter_ex = LMAExtractor(frame_width=640, frame_height=480, calibration_frames=5)

    for frame_index in range(smooth_ex.calibration_frames):
        assert smooth_ex.update(_smooth_frame(t=frame_index, speed=0.002), frame_index) is None
    smooth_flows = [
        smooth_ex.update(
            _smooth_frame(t=smooth_ex.calibration_frames + i, speed=0.002),
            smooth_ex.calibration_frames + i,
        )["flow"]
        for i in range(20)
    ]

    rng = np.random.default_rng(42)
    for frame_index in range(jitter_ex.calibration_frames):
        assert jitter_ex.update(_smooth_frame(t=frame_index, speed=0.002), frame_index) is None
    jitter_flows = [
        jitter_ex.update(_jitter_frame(rng=rng), jitter_ex.calibration_frames + i)["flow"]
        for i in range(20)
    ]

    assert np.mean(jitter_flows[-8:]) < np.mean(smooth_flows[-8:])


def test_new_raw_signals_are_available():
    ex = LMAExtractor(frame_width=640, frame_height=480, calibration_frames=1)

    next_frame = _finish_calibration(ex)
    out = ex.update(_smooth_frame(t=3), next_frame)

    assert out is not None
    assert isinstance(out["static_tension"], float)
    assert isinstance(out["bound_ratio"], float)


def test_calibration_stats_are_available_after_calibration():
    ex = LMAExtractor(frame_width=640, frame_height=480, calibration_frames=2)

    _finish_calibration(ex)
    stats = ex.get_calibration_stats()

    assert set(
        (
            "qom",
            "static_tension",
            "impulsiveness",
            "vel_var",
            "directness",
            "ci",
            "fluency",
            "bound_ratio",
        )
    ).issubset(stats.keys())
    assert all(len(value) == 2 for value in stats.values())


def test_ci_overlay_state_tracks_live_box_against_reference():
    ex = LMAExtractor(frame_width=640, frame_height=480, calibration_frames=3)

    for frame_index in range(ex.calibration_frames):
        assert ex.update(_pose_frame(scale=1.0), frame_index) is None

    smaller_out = None
    for frame_index in range(3, 8):
        smaller_out = ex.update(_pose_frame(scale=0.7), frame_index)

    smaller_state = ex.get_ci_overlay_state()
    assert smaller_out is not None
    assert smaller_state is not None
    assert smaller_state["reference_area"] > 0.0
    assert smaller_state["area_ratio"] < 1.0
    assert smaller_out["ci"] > 0.0

    for frame_index in range(8, 13):
        ex.update(_pose_frame(scale=1.35), frame_index)

    larger_state = ex.get_ci_overlay_state()
    assert larger_state is not None
    assert larger_state["area_ratio"] > 1.0


def test_csv_logging_writes_all_signal_columns(tmp_path):
    ex = LMAExtractor(frame_width=640, frame_height=480, calibration_frames=1)
    csv_path = tmp_path / "effort.csv"
    ex.open_csv_log(str(csv_path))

    next_frame = _finish_calibration(ex)
    ex.update(_smooth_frame(t=1), next_frame)
    ex.close_csv_log()

    with csv_path.open(newline="") as handle:
        rows = list(csv.reader(handle))

    assert rows[0] == ["frame", "timestamp_ms", *RAW_SIGNAL_KEYS]
    assert rows[1][0] == str(next_frame)
