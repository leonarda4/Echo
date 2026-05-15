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


def test_raw_mode_returns_output_immediately():
    ex = LMAExtractor(frame_width=640, frame_height=480, calibration_frames=30)

    out = ex.update(_stationary_frame(), 0)

    assert out is not None
    assert ex.get_status() == "live (raw)"
    assert ex.is_calibrated()


def test_output_contains_all_signal_keys():
    ex = LMAExtractor(frame_width=640, frame_height=480)

    ex.update(_stationary_frame(), 0)
    out = ex.update(_smooth_frame(t=1), 1)

    assert out is not None
    assert set(RAW_SIGNAL_KEYS).issubset(out.keys())


def test_qom_increases_when_body_moves():
    ex = LMAExtractor(frame_width=640, frame_height=480)

    still = ex.update(_stationary_frame(), 0)
    moving = ex.update(_smooth_frame(t=1), 1)

    assert still is not None
    assert moving is not None
    assert moving["qom"] > still["qom"]
    assert moving["weight"] == moving["qom"]


def test_jittery_flow_lower_than_smooth():
    smooth_ex = LMAExtractor(frame_width=640, frame_height=480)
    jitter_ex = LMAExtractor(frame_width=640, frame_height=480)

    smooth_flows = [smooth_ex.update(_smooth_frame(t=i), i)["flow"] for i in range(12)]

    rng = np.random.default_rng(42)
    jitter_flows = [jitter_ex.update(_jitter_frame(rng=rng), i)["flow"] for i in range(12)]

    assert np.mean(jitter_flows) < np.mean(smooth_flows)


def test_qom_window_bounds_are_available():
    ex = LMAExtractor(frame_width=640, frame_height=480)

    out = None
    for frame in range(8):
        out = ex.update(_smooth_frame(t=frame), frame)

    assert out is not None
    assert isinstance(out["qom_low"], float)
    assert isinstance(out["qom_rolling_high"], float)


def test_calibration_stats_are_empty_in_raw_mode():
    ex = LMAExtractor(frame_width=640, frame_height=480)

    ex.update(_stationary_frame(), 0)

    assert ex.get_calibration_stats() == {}


def test_csv_logging_writes_all_signal_columns(tmp_path):
    ex = LMAExtractor(frame_width=640, frame_height=480)
    csv_path = tmp_path / "effort.csv"
    ex.open_csv_log(str(csv_path))

    ex.update(_smooth_frame(t=0), 0)
    ex.close_csv_log()

    with csv_path.open(newline="") as handle:
        rows = list(csv.reader(handle))

    assert rows[0] == ["frame", "timestamp_ms", *RAW_SIGNAL_KEYS]
    assert rows[1][0] == "0"
