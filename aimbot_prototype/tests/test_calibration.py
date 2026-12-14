"""PROJECT23-11 / UC-07 laser calibration, preliminary mock tests. Physical hardware remains untested.

The simulator draws the aiming laser spot at a deliberate offset from the image centre
(laser.sim_offset_px); the calibration must find it and make it the aim point.
"""

import json
import math
import os
import time

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PyQt6.QtCore import QPoint, Qt
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication, QPushButton

from aimbot.config import load_config
from aimbot.engine import Engine
from aimbot.laser import NoLaser
from aimbot.types import GimbalCommand
from aimbot.ui.main_window import MainWindow

DISTANCE_M = 3.048  # 10 feet
SPOT_OFFSET = (18.0, -11.0)   # config/default.yaml laser.sim_offset_px


def wait_for(predicate, timeout=10, app=None):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if app:
            app.processEvents()
        if predicate():
            return
        time.sleep(0.01)
    pytest.fail("timed out waiting for simulator / calibration")


@pytest.fixture
def engine(tmp_path):
    cfg = load_config("calibration_mock", [f"calibration.file={tmp_path / 'calibration.json'}",
                                           f"logging.dir={tmp_path / 'logs'}", "safety.stow_on_shutdown=false",
                                           "safety.stow_timeout_s=4", "calibration.click_timeout_s=20"])
    e = Engine(cfg)
    yield e
    e.shutdown()


@pytest.fixture
def running(engine):
    engine.start()
    wait_for(lambda: engine.framebuf.latest() is not None and engine.gimbal.feedback_age() < 0.1
             and engine.stow_status.get("state") == "done")          # startup stow finished
    assert engine.gimbal.kind == engine.laser.kind == "sim"
    assert engine.camera.world is engine.world
    return engine


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


def calibrate(e, timeout=15):
    assert e.command({"cmd": "calibrate", "distance_m": DISTANCE_M})["ok"]
    wait_for(lambda: bool(e.calib_result), timeout)
    return e.calib_result


def expected_spot(e):
    return e.intr.cx + SPOT_OFFSET[0], e.intr.cy + SPOT_OFFSET[1]


def use_no_laser(e):
    """Laser hardware that the software cannot switch (backend none): the spot never appears."""
    e.laser = NoLaser({})


@pytest.mark.slow
def test_gui_laser_calibration_at_ten_feet(running, app, record_property):
    """Click the real GUI button; the gimbal stows, zeroes, and the laser spot becomes the aim point."""
    e = running
    e.gimbal.command(GimbalCommand("angle", math.radians(8), math.radians(-4)))
    wait_for(lambda: abs(math.degrees(e.gimbal.state().pan) - 8) < 0.1)
    e.command({"cmd": "set_boresight", "x": 0.65, "y": 0.35})      # deliberately wrong old aim point
    window = MainWindow(e)
    window.show()
    try:
        wait_for(lambda: window.video._target.width() > 0, app=app)
        window.spin_dist.setValue(10.0)
        button = next(b for b in window.findChildren(QPushButton) if b.text() == "Calibrate with laser")
        QTest.mouseClick(button, Qt.MouseButton.LeftButton)
        wait_for(lambda: bool(e.calib_result), app=app)
        result = e.calib_result
        assert result["ok"], result
        assert result["preliminary_mock"] and result["method"] == "laser"
        assert result["known_distance_m"] == pytest.approx(DISTANCE_M)
        assert e.sm.state == "IDLE"
        assert all(s["ok"] for s in result["steps"])
        zero = next(s for s in result["steps"] if s["step"] == "encoder zero")
        assert abs(zero["pan_deg"]) < 0.3 and abs(zero["tilt_deg"]) < 0.3
        spot = next(s for s in result["steps"] if s["step"] == "laser spot")
        assert spot["method"] == "auto"
        assert not e.laser.is_on and not e.world.laser_on               # always off afterwards
        aim_error = math.dist(e._aim_px(), expected_spot(e))
        assert aim_error <= 1.5
        wait_for(lambda: "PRELIMINARY MOCK" in window.lbl_cal.text() and "laser spot (auto)" in window.lbl_cal.text(),
                 app=app)
        saved = json.loads(e.calib_path.read_text())
        assert saved["laser_spot_method"] == "auto" and "range_offset_m" not in saved
        assert saved["laser_board_distance_m"] == pytest.approx(DISTANCE_M)
        restored = Engine(e.cfg)
        assert restored.calib == saved
        assert restored.gimbal.zero_pan == pytest.approx(e.gimbal.zero_pan)
        evidence = dict(status="PRELIMINARY MOCK - physical hardware untested", known_distance_m=DISTANCE_M,
                        aim_error_px=aim_error, encoder_pan_deg=zero["pan_deg"], encoder_tilt_deg=zero["tilt_deg"],
                        calibration=result)
        record_property("uc07_mock_measurements", json.dumps(evidence))
        print("\nUC-07 preliminary mock measurements: " + json.dumps(evidence))
    finally:
        window.timer.stop()
        window.close()


@pytest.mark.slow
def test_operator_clicks_the_spot_when_it_is_not_found(running, app):
    """No switchable laser: the GUI asks for a click on the spot and that click becomes the aim point."""
    e = running
    use_no_laser(e)
    window = MainWindow(e)
    window.show()
    try:
        wait_for(lambda: window.video._target.width() > 0, app=app)
        assert e.command({"cmd": "calibrate", "distance_m": DISTANCE_M})["ok"]
        wait_for(lambda: window.video.aim_mode and window.video.aim_text.startswith("LASER CALIBRATION"), app=app)
        frame = e.framebuf.latest()
        target = (0.42 * frame.width, 0.58 * frame.height)      # where the operator sees the spot
        r = window.video._target
        click = QPoint(round(r.x() + target[0] / frame.width * r.width()),
                       round(r.y() + target[1] / frame.height * r.height()))
        QTest.mouseClick(window.video, Qt.MouseButton.LeftButton, pos=click)
        wait_for(lambda: bool(e.calib_result), app=app)
        result = e.calib_result
        assert result["ok"], result
        assert next(s for s in result["steps"] if s["step"] == "laser spot")["method"] == "click"
        px_per_widget_px = frame.width / r.width()
        assert math.dist(e._aim_px(), target) <= 1.5 * px_per_widget_px + 0.5
        wait_for(lambda: not window.video.aim_mode, app=app)
    finally:
        window.timer.stop()
        window.close()


@pytest.mark.parametrize("distance", [0, -1, "invalid", None, float("nan"), float("inf"), float("-inf")])
def test_invalid_distance_is_rejected_without_saving(engine, distance):
    assert not engine.command({"cmd": "calibrate", "distance_m": distance})["ok"]
    assert engine.sm.state == "IDLE"
    assert not engine.calib_path.exists()


@pytest.mark.parametrize("event", ["start", "calibrate", "estop"])
def test_calibration_is_rejected_while_busy(engine, event):
    engine.sm.fire(event)
    assert not engine.command({"cmd": "calibrate", "distance_m": DISTANCE_M})["ok"]
    assert not engine.calib_path.exists()


@pytest.mark.slow
@pytest.mark.parametrize("fault, expected", [
    ("stale_encoder", "no fresh gimbal"),
    ("encoder_zero", "encoder zero not confirmed"),
    ("laser_fails", "laser could not be switched on"),
    ("no_click", "not clicked"),
    ("save_failure", "could not save"),
])
def test_failed_calibration_does_not_replace_saved_values(running, monkeypatch, fault, expected):
    e = running
    e.calib["boresight_px"] = [0.5, 0.5]
    assert e._save_calibration()
    saved = e.calib_path.read_bytes()
    old_zero = e.gimbal.zero_pan, e.gimbal.zero_tilt
    if fault == "stale_encoder":
        monkeypatch.setattr(e.gimbal, "feedback_age", lambda: 2.0)
    elif fault == "encoder_zero":
        real_zero = e.gimbal.zero_here

        def bad_zero():
            real_zero()
            e.gimbal.zero_pan += math.radians(5)
            return e.gimbal.zero_pan, e.gimbal.zero_tilt
        monkeypatch.setattr(e.gimbal, "zero_here", bad_zero)
    elif fault == "laser_fails":
        monkeypatch.setattr(e.laser, "_write", lambda on: (_ for _ in ()).throw(OSError("driver missing")) if on else None)
    elif fault == "no_click":
        use_no_laser(e)
        e.cfg.set_path("calibration.click_timeout_s", 0.5)
    elif fault == "save_failure":
        monkeypatch.setattr(e, "_save_calibration", lambda: False)
    result = calibrate(e)
    assert not result["ok"], result
    assert expected in result["error"]
    assert e.sm.state == "IDLE"
    assert e.calib_path.read_bytes() == saved
    assert (e.gimbal.zero_pan, e.gimbal.zero_tilt) == old_zero
    assert e.calib["boresight_px"] == [0.5, 0.5]
    assert not e.laser.is_on


@pytest.mark.slow
@pytest.mark.parametrize("command", ["estop", "stop", "stow"])
def test_interrupt_calibration_preserves_state_and_does_not_save(running, command):
    e = running
    assert e.command({"cmd": "calibrate", "distance_m": DISTANCE_M})["ok"]
    assert e.sm.state == "CALIBRATING"
    assert not e.command({"cmd": "calibrate", "distance_m": DISTANCE_M})["ok"]
    assert not e.command({"cmd": "set_scenario", "name": "card_walk"})["ok"]
    assert not e.command({"cmd": "set_boresight", "x": 0.9, "y": 0.9})["ok"]
    assert not e.command({"cmd": "laser", "on": True})["ok"]
    e.command({"cmd": command})
    wait_for(lambda: bool(e.calib_result))
    assert not e.calib_result["ok"]
    assert e.sm.state == ("ESTOP" if command == "estop" else "IDLE")
    assert not e.calib_path.exists()
    assert not e.laser.is_on


@pytest.mark.slow
def test_failed_homing_does_not_zero_or_save(running, monkeypatch):
    e = running
    e.gimbal.command(GimbalCommand("angle", math.radians(8), 0))
    wait_for(lambda: abs(math.degrees(e.gimbal.state().pan) - 8) < 0.1)
    monkeypatch.setattr(e.gimbal, "command", lambda cmd: None)  # stuck actuator
    result = calibrate(e)
    assert not result["ok"]
    assert result["steps"][0]["step"] == "home" and not result["steps"][0]["ok"]
    assert not any(s["step"] == "encoder zero" for s in result["steps"])
    assert not e.calib_path.exists()
    assert not e.laser.is_on
