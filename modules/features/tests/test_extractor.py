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


def test_calibration_returns_none():
    ex = LMAExtractor(frame_width=640, frame_height=480, calibration_frames=30)
    for i in range(30):
        out = ex.update(_stationary_frame(), i)
        assert out is None


def test_effort_range_after_calibration():
    ex = LMAExtractor(frame_width=640, frame_height=480, calibration_frames=30)
    for i in range(30):
        ex.update(_stationary_frame(), i)
    out = ex.update(_smooth_frame(t=31), 31)
    assert out is not None
    for k in ("weight", "time", "space", "flow"):
        assert 0.0 <= out[k] <= 1.0


def test_zero_motion_weight_and_flow():
    ex = LMAExtractor(frame_width=640, frame_height=480, calibration_frames=30)
    for i in range(30):
        ex.update(_stationary_frame(), i)
    out = ex.update(_stationary_frame(), 31)
    assert out is not None
    assert out["weight"] <= 0.1
    assert out["flow"] >= 0.9


def test_jittery_flow_lower_than_smooth():
    ex = LMAExtractor(frame_width=640, frame_height=480, calibration_frames=30)
    for i in range(30):
        ex.update(_stationary_frame(), i)

    smooth_flows = []
    for i in range(10):
        out = ex.update(_smooth_frame(t=31 + i), 31 + i)
        smooth_flows.append(out["flow"])

    rng = np.random.default_rng(42)
    jitter_flows = []
    for i in range(10):
        out = ex.update(_jitter_frame(rng=rng), 100 + i)
        jitter_flows.append(out["flow"])

    assert np.mean(jitter_flows) < np.mean(smooth_flows)


def test_calibration_stats_keys():
    ex = LMAExtractor(frame_width=640, frame_height=480, calibration_frames=30)
    for i in range(30):
        ex.update(_stationary_frame(), i)
    stats = ex.get_calibration_stats()
    for key in ("qom", "impulsiveness", "vel_var", "directness", "ci_inv_dev", "fluency"):
        assert key in stats
