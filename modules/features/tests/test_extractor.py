import csv

import numpy as np

from modules.features.extractor import LMAExtractor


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


def _advance_until_status(ex, target_prefix, start_frame=0, limit=240):
    frame = start_frame
    for _ in range(limit):
        assert ex.update(_stationary_frame(), frame) is None
        frame += 1
        if ex.get_status().startswith(target_prefix):
            return frame
    raise AssertionError(f"Extractor never reached status prefix {target_prefix!r}")


def _advance_to_live(ex, start_frame=0):
    frame = _advance_until_status(ex, "calibrating", start_frame=start_frame)
    frame = _advance_until_status(ex, "live", start_frame=frame)
    assert ex.get_status() == "live"
    return frame


def test_calibration_returns_none():
    ex = LMAExtractor(frame_width=640, frame_height=480, calibration_frames=30)
    _advance_to_live(ex)
    assert ex.get_status() == "live"


def test_effort_range_after_calibration():
    ex = LMAExtractor(frame_width=640, frame_height=480, calibration_frames=30)
    frame = _advance_to_live(ex)
    out = ex.update(_smooth_frame(t=frame), frame)
    assert out is not None
    for k in ("weight", "time", "space", "flow"):
        assert 0.0 <= out[k] <= 1.0


def test_calibration_starts_immediately():
    ex = LMAExtractor(frame_width=640, frame_height=480, calibration_frames=30)
    assert ex.get_status().startswith("calibrating")
    assert ex.update(_smooth_frame(t=0), 0) is None
    assert ex.get_status() == "calibrating (1/30)"


def test_respects_configured_calibration_frames():
    ex = LMAExtractor(frame_width=640, frame_height=480, calibration_frames=3)
    for frame in range(3):
        assert ex.update(_stationary_frame(), frame) is None
    assert ex.get_status() == "live"
    assert ex.is_calibrated()


def test_jittery_flow_lower_than_smooth():
    ex = LMAExtractor(frame_width=640, frame_height=480, calibration_frames=30)
    frame = _advance_to_live(ex)

    smooth_flows = []
    for i in range(10):
        out = ex.update(_smooth_frame(t=frame + i), frame + i)
        smooth_flows.append(out["flow"])

    rng = np.random.default_rng(42)
    jitter_flows = []
    for i in range(10):
        out = ex.update(_jitter_frame(rng=rng), frame + 100 + i)
        if out is not None:
            jitter_flows.append(out["flow"])

    assert np.mean(jitter_flows) < np.mean(smooth_flows)


def test_calibration_stats_keys():
    ex = LMAExtractor(frame_width=640, frame_height=480, calibration_frames=30)
    _advance_to_live(ex)
    stats = ex.get_calibration_stats()
    for key in ("qom", "impulsiveness", "vel_var", "directness", "ci", "fluency"):
        assert key in stats


def test_csv_logging_writes_output_frame(tmp_path):
    ex = LMAExtractor(frame_width=640, frame_height=480, calibration_frames=30)
    csv_path = tmp_path / "effort.csv"
    ex.open_csv_log(str(csv_path))

    frame = _advance_to_live(ex)
    out = ex.update(_smooth_frame(t=frame), frame)
    assert out is not None

    ex.close_csv_log()

    with csv_path.open(newline="") as handle:
        rows = list(csv.reader(handle))

    assert rows[0] == ["frame", "timestamp_ms", "weight", "time", "space", "flow"]
    assert rows[1][0] == str(frame)
