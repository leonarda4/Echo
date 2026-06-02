import csv

import numpy as np

from modules.features.extractor import LMAExtractor, RAW_SIGNAL_KEYS


def _make_extractor():
    return LMAExtractor(frame_width=640, frame_height=480)


def _make_landmarks(xs, ys, vis=1.0):
    return [(float(x), float(y), 0.0, float(vis)) for x, y in zip(xs, ys)]


def _stationary_frame(n=33, x=0.5, y=0.5):
    return _pose_frame(center_x=x, center_y=y)


def _invalid_frame(n=33, x=0.5, y=0.5):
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


def _warm_extractor(ex, frames, start_frame=0):
    for offset, frame in enumerate(frames):
        assert ex.update(frame, start_frame + offset) is not None
    return start_frame + len(frames)


def test_extractor_waits_for_valid_pose_before_output():
    ex = _make_extractor()

    assert ex.update(_invalid_frame(), 0) is None
    assert ex.get_status() == "waiting for pose"
    assert not ex.is_calibrated()

    out = ex.update(_stationary_frame(), 1)
    assert ex.get_status() == "live"
    assert ex.is_calibrated()

    assert out is not None


def test_output_contains_all_signal_keys():
    ex = _make_extractor()

    out = ex.update(_stationary_frame(), 0)

    assert out is not None
    assert tuple(out.keys()) == RAW_SIGNAL_KEYS


def test_qom_increases_when_body_moves():
    ex = _make_extractor()

    next_frame = _warm_extractor(ex, [_stationary_frame() for _ in range(3)])
    still = [
        ex.update(_stationary_frame(), next_frame + i)
        for i in range(5)
    ]
    moving = [
        ex.update(_pose_frame(center_x=0.5 + 0.01 * (i + 1)), next_frame + 5 + i)
        for i in range(5)
    ]

    assert moving[-1]["qom"] > still[-1]["qom"]
    assert 0.0 <= moving[-1]["weight"] <= 1.0


def test_weight_is_stable_after_high_energy_history():
    baseline = _make_extractor()
    bursty = _make_extractor()

    calib_frame = _pose_frame(scale=1.0, center_x=0.5, center_y=0.5)
    next_frame = _warm_extractor(baseline, [calib_frame] * 5)
    _warm_extractor(bursty, [calib_frame] * 5)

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
    smooth_ex = _make_extractor()
    jitter_ex = _make_extractor()

    smooth_warmup = [_pose_frame(center_x=0.5 + 0.002 * frame_index) for frame_index in range(5)]
    _warm_extractor(smooth_ex, smooth_warmup)
    smooth_flows = [
        smooth_ex.update(
            _pose_frame(center_x=0.5 + 0.002 * (5 + i)),
            5 + i,
        )["flow"]
        for i in range(20)
    ]

    rng = np.random.default_rng(42)
    jitter_warmup = [_pose_frame(center_x=0.5 + 0.002 * frame_index) for frame_index in range(5)]
    _warm_extractor(jitter_ex, jitter_warmup)
    jitter_flows = [
        jitter_ex.update(_jitter_frame(rng=rng), 5 + i)["flow"]
        for i in range(20)
    ]

    assert np.mean(jitter_flows[-8:]) < np.mean(smooth_flows[-8:])


def test_new_raw_signals_are_available():
    ex = _make_extractor()

    out = ex.update(_stationary_frame(), 0)

    assert out is not None
    assert isinstance(out["static_tension"], float)
    assert isinstance(out["bound_ratio"], float)


def test_running_baseline_stats_are_available_after_live_updates():
    ex = _make_extractor()

    _warm_extractor(ex, [_stationary_frame(), _pose_frame(center_x=0.52)])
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
    ex = _make_extractor()

    _warm_extractor(ex, [_pose_frame(scale=1.0) for _ in range(3)])

    smaller_out = None
    for frame_index in range(3, 8):
        smaller_out = ex.update(_pose_frame(scale=0.7), frame_index)

    smaller_state = ex.get_ci_overlay_state()
    assert smaller_out is not None
    assert smaller_state is not None
    assert smaller_state["reference_area"] > 0.0
    assert smaller_state["area_ratio"] < 1.0
    assert smaller_out["ci"] > 0.0

    larger_out = None
    for frame_index in range(8, 13):
        larger_out = ex.update(_pose_frame(scale=1.35), frame_index)

    larger_state = ex.get_ci_overlay_state()
    assert larger_out is not None
    assert larger_state is not None
    assert larger_state["reference_area"] > smaller_state["reference_area"]
    assert larger_state["area_ratio"] == 1.0
    assert larger_out["ci"] == 0.0


def test_ci_reference_area_stays_fixed_for_smaller_pose_history():
    ex = _make_extractor()

    _warm_extractor(ex, [_pose_frame(scale=1.0) for _ in range(3)])

    first_small = ex.update(_pose_frame(scale=0.4), 3)
    first_state = ex.get_ci_overlay_state()

    latest_small = first_small
    for frame_index in range(4, 10):
        latest_small = ex.update(_pose_frame(scale=0.4), frame_index)

    latest_state = ex.get_ci_overlay_state()

    assert first_small is not None
    assert latest_small is not None
    assert first_state is not None
    assert latest_state is not None
    assert np.isclose(latest_state["reference_area"], first_state["reference_area"])
    assert first_state["area_ratio"] < 1.0
    assert latest_state["area_ratio"] < 1.0
    assert first_small["ci"] > 0.0
    assert latest_small["ci"] > 0.0


def test_csv_logging_writes_all_signal_columns(tmp_path):
    ex = _make_extractor()
    csv_path = tmp_path / "effort.csv"
    ex.open_csv_log(str(csv_path))

    ex.update(_stationary_frame(), 0)
    ex.close_csv_log()

    with csv_path.open(newline="") as handle:
        rows = list(csv.reader(handle))

    assert rows[0] == ["frame", "timestamp_ms", *RAW_SIGNAL_KEYS]
    assert rows[1][0] == "0"
