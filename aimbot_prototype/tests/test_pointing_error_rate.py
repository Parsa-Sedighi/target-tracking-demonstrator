"""PROJECT23-61 / UC-23 preliminary mock tests; hardware and ROS DDS are untested."""

import json
import math
import time

import numpy as np
import pytest

from aimbot import clock
from aimbot.bus import Topics
from aimbot.config import load_config
from aimbot.engine import Engine, Lock
from aimbot.perception.geometry import Intrinsics
from aimbot.ros2_bridge import Ros2Bridge
from aimbot.state_machine import TRACKING
from aimbot.types import Frame, GimbalCommand
from ros2_mock import install_ros2_mock


@pytest.fixture
def engine(tmp_path):
    cfg = load_config("search_mock", [f"calibration.file={tmp_path / 'calibration.json'}",
                                     f"logging.dir={tmp_path / 'logs'}", "sim.noise_sigma=0",
                                     "sensors.vis.width=640", "sensors.vis.height=480",
                                     "gimbal.sim_encoder_noise_deg=0", "safety.home_on_shutdown=false"])
    e = Engine(cfg)
    e.intr = Intrinsics.from_hfov(640, 480, 60.0)
    yield e
    e.shutdown()


@pytest.fixture
def bridge(engine, monkeypatch):
    install_ros2_mock(monkeypatch)
    b = Ros2Bridge(engine, {})
    unsubscribe = engine.bus.subscribe(Topics.TARGET_OFFSET, b._on_bus)
    yield b
    unsubscribe()


@pytest.fixture
def now(monkeypatch):
    value = [100.0]
    monkeypatch.setattr(clock, "now", lambda: value[0])
    return value


def frame(fid, capture):
    image = np.zeros((480, 640, 3), dtype=np.uint8)
    # Repeatable texture for the existing OpenCV template tracker, not a stubbed tracker.
    image[206:226, 342:362] = np.random.default_rng(23).integers(40, 255, (20, 20, 3), dtype=np.uint8)
    return Frame(fid, capture, image)


BBOX = (342, 206, 362, 226)  # centre (352, 216): right and above image centre


def begin_tracking(e):
    e.sm.fire("start")
    e.sm.fire("acquired")


@pytest.mark.parametrize("fps", [30, 60, 130])
def test_each_tracked_frame_reaches_bus_ros_and_controller(engine, bridge, now, fps, record_property):
    e = engine
    first = frame(0, now[0])
    assert e._init_micro(first, BBOX, first, keep_velocity=False)
    e.lock = Lock("manual", "region", -1, 1.0, BBOX, now[0], now[0], 0, t_good=now[0])
    e.sm.fire("start")
    e._on_new_lock("UC-23 textured mock target")
    received = []
    e.bus.subscribe(Topics.TARGET_OFFSET, lambda _, msg: received.append(msg))
    for fid in range(fps):
        capture = 100.0 + fid / fps
        now[0] = capture + 0.008
        e._step_micro(frame(fid, capture))
        assert e._tracking_command(now[0], e.gimbal.state()) is not None
        assert e._last_meas.frame_id == fid
    assert [m["frame_id"] for m in received] == list(range(fps))
    assert len(bridge.p_off.messages) == len(bridge.p_offn.messages) == fps
    assert e._macro_count == 0  # updates continue between slow/absent macro detections
    for offset, (_, angular), (_, normal) in zip(received, bridge.p_off.messages, bridge.p_offn.messages):
        assert angular.vector.x == offset["err_az_rad"] > 0
        assert angular.vector.y == offset["err_el_rad"] > 0
        assert angular.vector.z == offset["score"]
        assert normal.vector.x == pytest.approx(0.1, abs=0.004)
        assert normal.vector.y == pytest.approx(0.1, abs=0.004)
        assert angular.header.frame_id == "aimbot_aim"
        stamp = angular.header.stamp.sec + angular.header.stamp.nanosec / 1e9
        assert stamp == pytest.approx(offset["t_capture"] + 1000, abs=2e-9)
        assert offset["latency_ms"] == pytest.approx(8.0)
    assert bridge.p_off.qos.depth == bridge.p_offn.qos.depth == 1
    assert bridge.p_off.qos.history == bridge.rclpy.qos.HistoryPolicy.KEEP_LAST
    assert bridge.p_off.qos.reliability == bridge.rclpy.qos.ReliabilityPolicy.BEST_EFFORT
    record_property("uc23", json.dumps({"kind": "deterministic_mock", "camera_hz": fps,
                                       "frames": fps, "offsets": len(received), "injected_latency_ms": 8.0}))


@pytest.mark.parametrize("fault", ["duplicate", "older_id", "older_stamp", "stale", "future", "nan_stamp", "nan_box", "nan_score"])
def test_invalid_measurement_cannot_refresh_controller_or_publish(engine, bridge, now, fault):
    e = engine
    assert e._publish_measurement(frame(10, 99.99), BBOX, 1.0)
    previous = e._last_meas
    fid, stamp, bbox, score = 11, 100.0, BBOX, 1.0
    if fault == "duplicate":
        fid, stamp = 10, 99.99
    elif fault == "older_id":
        fid = 9
    elif fault == "older_stamp":
        stamp = 99.98
    elif fault == "stale":
        stamp = 99.0
    elif fault == "future":
        stamp = 101.0
    elif fault == "nan_stamp":
        stamp = math.nan
    elif fault == "nan_box":
        bbox = (math.nan, 0, 30, 30)
    elif fault == "nan_score":
        score = math.nan
    assert not e._publish_measurement(frame(fid, stamp), bbox, score)
    assert e._last_meas is previous
    assert e.kf.updates == 1
    assert len(bridge.p_off.messages) == 1


@pytest.mark.parametrize("mode", ["angle", "rate", "external"])
def test_stale_camera_holds_even_with_fresh_external_commands(engine, now, mode):
    e = engine
    begin_tracking(e)
    if mode == "external":
        e.control_source = "external"
    else:
        e.controller.mode = mode
    # Hold, resume, then expire before the usual 0.5 s hold throttle interval.
    e._hold(now[0], TRACKING)
    assert e._publish_measurement(frame(1, now[0]), BBOX, 1.0)
    e._ext_cmd = (0.2, 0.1, now[0])
    assert e._tracking_command(now[0], e.gimbal.state()) is not None
    now[0] += e.max_measurement_age + 0.001
    e._ext_cmd = (0.2, 0.1, now[0])
    assert e._tracking_command(now[0], e.gimbal.state()) is None
    e._hold(now[0], TRACKING)
    assert e.gimbal.last_cmd.mode == "hold"
    # New data resumes the same control path without a restart.
    assert e._publish_measurement(frame(2, now[0]), BBOX, 1.0)
    assert e._tracking_command(now[0], e.gimbal.state()) is not None


def test_rejected_outlier_does_not_extend_measurement_deadline(engine, now):
    begin_tracking(engine)
    assert engine._publish_measurement(frame(1, now[0]), BBOX, 1.0)
    now[0] += 0.05
    assert not engine._publish_measurement(frame(2, now[0]), (610, 440, 630, 460), 1.0)
    assert engine.kf.t == now[0]  # KF predicts forward even when the innovation gate rejects
    assert engine._tracking_command(now[0], engine.gimbal.state()) is not None
    assert engine.lat_cmd_ms[-1] == pytest.approx(50.0)  # age of accepted frame 1, not rejected frame 2
    now[0] = 100.0 + engine.max_measurement_age + 0.001
    assert engine._tracking_command(now[0], engine.gimbal.state()) is None


def test_measurement_expiring_during_compute_cannot_command(engine, now, monkeypatch):
    begin_tracking(engine)
    assert engine._publish_measurement(frame(1, now[0]), BBOX, 1.0)
    original = engine.controller.compute

    def slow_compute(*args):
        command = original(*args)
        now[0] += engine.max_measurement_age + 0.001
        return command

    monkeypatch.setattr(engine.controller, "compute", slow_compute)
    previous = engine.gimbal.last_cmd
    assert engine._tracking_command(now[0], engine.gimbal.state()) is None
    assert engine.gimbal.last_cmd is previous


def test_new_lock_waits_for_its_own_measurement(engine, now):
    begin_tracking(engine)
    assert engine._publish_measurement(frame(1, now[0]), BBOX, 1.0)
    engine._on_new_lock("operator selects a different target")
    assert engine._tracking_command(now[0], engine.gimbal.state()) is None


@pytest.mark.parametrize("change", ["new_frame", "new_lock"])
def test_precomputed_command_cannot_use_superseded_measurement(engine, now, change):
    begin_tracking(engine)
    assert engine._publish_measurement(frame(1, now[0]), BBOX, 1.0)
    old_stamp = engine._last_meas.t_capture
    if change == "new_frame":
        now[0] += 0.01
        assert engine._publish_measurement(frame(2, now[0]), BBOX, 1.0)
    else:
        engine._on_new_lock("different target")
    previous = engine.gimbal.last_cmd
    assert engine._command_for_state(GimbalCommand("rate", 0.2, 0.1), TRACKING, old_stamp) is None
    assert engine.gimbal.last_cmd is previous


def test_external_target_with_evicted_frame_is_not_stamped_as_current(engine, now):
    current = frame(100, now[0])
    engine.framebuf.put(current)
    engine.command({"cmd": "external_target", "frame_id": 1, "x": 0.6, "y": 0.4})
    engine._handle_external(current)
    assert engine.bus.latest(Topics.TARGET_OFFSET) is None
    assert engine._last_meas is None
    # A valid frame reference still feeds the existing external tracking path.
    engine.command({"cmd": "external_target", "frame_id": 100, "x": 0.6, "y": 0.4})
    engine._handle_external(current)
    assert engine.bus.latest(Topics.TARGET_OFFSET)["frame_id"] == 100


def test_controller_uses_newest_frame_and_current_prediction(engine, now):
    begin_tracking(engine)
    for fid in range(4):
        now[0] = 100.0 + fid / 60
        box = tuple(v + (fid if i % 2 == 0 else 0) for i, v in enumerate(BBOX))
        assert engine._publish_measurement(frame(fid, now[0]), box, 1.0)
    seen = []
    predict = engine.kf.predict_to

    def observe(t):
        seen.append((t, engine._last_meas.frame_id))
        return predict(t)

    engine.kf.predict_to = observe
    # Controller runs faster than the camera; it predicts from frame 3, not a FIFO of frames 0-2.
    for step in (0.001, 0.011):
        now[0] = 100.05 + step
        assert engine._tracking_command(now[0], engine.gimbal.state()) is not None
        assert seen[-1] == pytest.approx((now[0] + engine.controller.lead, 3))


def wait_for(predicate, timeout=6):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if predicate():
            return
        time.sleep(0.005)
    pytest.fail("timed out waiting for UC-23 mock camera/controller")


@pytest.mark.slow
@pytest.mark.parametrize("fps", [30, 60])
@pytest.mark.parametrize("mode", ["angle", "rate"])
def test_live_camera_rate_and_freeze(engine, bridge, fps, mode, record_property):
    e = engine
    e.sensors["vis"]["fps"] = fps
    e.cfg.detector.max_hz = 10  # ensure error updates are not capped by the macro detector
    e.cfg.micro.confirm_timeout_s = 0  # this test isolates camera/measurement freshness
    e.controller.mode = mode
    e.gimbal.cfg["command_mode"] = mode
    captures, offsets, commands = [], [], []
    e.framebuf.listeners.append(lambda f: captures.append((f.frame_id, f.t_capture)))
    e.bus.subscribe(Topics.TARGET_OFFSET, lambda _, msg: offsets.append(msg))
    e.bus.subscribe(Topics.GIMBAL_CMD, lambda _, cmd: commands.append((clock.now(), cmd.mode)))
    e.start()
    e.world.targets[0].path = lambda t: np.array([3.048, 0.12 * math.sin(0.7 * t), 0.0])
    e.command({"cmd": "start"})
    wait_for(lambda: e.sm.state == TRACKING and len(offsets) >= 10)
    start, skipped_before = clock.now(), e.vision_skipped
    wait_for(lambda: clock.now() - start >= 2.0)
    end = clock.now()
    sample = [m for m in list(offsets) if start <= m["t_capture"] <= end - 0.1]
    assert len(sample) >= fps
    first, last = sample[0], sample[-1]
    ids = [m["frame_id"] for m in sample]
    source = [fid for fid, t in list(captures) if first["frame_id"] <= fid <= last["frame_id"]]
    duration = last["t_capture"] - first["t_capture"]
    offset_hz = (len(sample) - 1) / duration
    capture_hz = (len(source) - 1) / duration
    assert ids == sorted(set(ids))
    assert len(sample) / len(source) >= 0.9
    assert offset_hz >= 0.8 * fps  # host scheduling tolerance, not a hardware acceptance claim
    assert offset_hz > e.cfg.detector.max_hz * 2
    assert all(0 <= m["latency_ms"] <= e.max_measurement_age * 1000 for m in sample)
    assert len(bridge.p_off.messages) >= len(sample)
    e.camera.stop()  # actual capture thread stops; vision gets no new frames
    frozen_at = clock.now()
    wait_for(lambda: e.gimbal.last_cmd.mode == "hold")
    held_at = clock.now()
    wait_for(lambda: clock.now() - held_at >= 0.15)
    assert not any(t > held_at and kind != "hold" for t, kind in list(commands))
    assert e.sm.state == TRACKING  # freshness protection is independent of target-loss callbacks
    assert held_at - frozen_at <= e.max_measurement_age + 0.10
    record_property("uc23", json.dumps({
        "kind": "live_simulator", "camera_requested_hz": fps, "mode": mode,
        "capture_hz": capture_hz, "offset_hz": offset_hz, "macro_cap_hz": 10,
        "captured_frames": len(source), "offsets": len(sample),
        "vision_skipped_during_window": e.vision_skipped - skipped_before,
        "capture_to_offset_p95_ms": float(np.percentile([m["latency_ms"] for m in sample], 95)),
        "freeze_to_hold_ms": (held_at - frozen_at) * 1000,
        "measurement_deadline_ms": e.max_measurement_age * 1000,
    }))
