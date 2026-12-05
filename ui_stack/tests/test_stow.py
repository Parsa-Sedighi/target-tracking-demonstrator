"""Stow button in the operator UI: stop tracking, laser off, gimbal level + forward with pan unwound to 0.

PRELIMINARY MOCK TEST. The gimbal and laser are simulated (DemoGimbal, RecordedLaser in
ros2_ws/src/integration_stack/control_interface/stow.py); no hardware link exists yet.
"""
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "ui_stack" / "src" / "display_gui"))
sys.path.insert(0, str(ROOT / "ros2_ws" / "src" / "integration_stack" / "sensor_interface"))
sys.path.insert(0, str(ROOT / "ros2_ws" / "src" / "integration_stack" / "control_interface"))
from main_window import MainWindow
from stow import DemoGimbal, PanUnwrapper, RecordedLaser, StowController, wrap180


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


def wait_for(predicate, timeout=10.0, app=None):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if app is not None:
            app.processEvents()
        if predicate():
            return
        time.sleep(0.01)
    pytest.fail("timed out")


def controller(pan=0.0, tilt=0.0, rate=360.0, **kw):
    """Fast simulated gimbal so the tests run quickly; the logic is rate-independent."""
    return StowController(DemoGimbal(pan, tilt, rate_dps=rate), RecordedLaser(on=True), poll_s=0.002, **kw)


def at_home(c, tol=0.5):
    c.gimbal.position()                   # the simulated gimbal advances when it is read
    return abs(c.gimbal.true_pan) < tol and abs(c.gimbal.tilt) < tol


def wind(c, total_deg, step=30.0):
    """Turn the gimbal through total_deg in small moves while the controller watches the encoder."""
    target = c.gimbal.true_pan
    for _ in range(int(abs(total_deg) // step)):
        target += step if total_deg > 0 else -step
        c.gimbal.move_to(wrap180(target), c.gimbal.tilt)
        wait_for(lambda: c.track() is not None and abs(c.gimbal.true_pan - target) < 0.1)
    c.track()


# ---------------------------------------------------------------- controller
def test_unwrapper_counts_turns_across_the_encoder_wrap():
    u = PanUnwrapper()
    for deg in (0, 90, 170, -170, -90, 0, 90, 179, -170):      # 1.5 turns, reported -180..180
        u.update(deg)
    assert u.unwrapped == pytest.approx(360 + 190)
    for deg in (179, 90, 0, -90, -179, 179, 0):
        u.update(deg)
    assert u.unwrapped == pytest.approx(0)


@pytest.mark.parametrize("turn", [300.0, -300.0, 510.0])
def test_stow_unwinds_fully_instead_of_taking_the_short_way(turn):
    c = controller()
    c.track()
    wind(c, turn)
    assert c.gimbal.true_pan == pytest.approx(turn, abs=0.5)
    path = []
    real_track = c.track

    def recording_track():
        p = real_track()
        path.append(c.gimbal.true_pan)
        return p
    c.track = recording_track
    report = c.stow("operator")
    assert report.ok, report
    assert report.unwound_deg == pytest.approx(turn, abs=0.5)
    assert at_home(c)                                     # the real cable angle is 0, not +-360
    sign = 1 if turn > 0 else -1
    assert all(sign * (b - a) <= 0.5 for a, b in zip(path, path[1:]))   # always the unwinding way
    assert min(sign * p for p in path) > -0.6                            # never past zero
    assert c.laser.on is False


def test_stow_stops_tracking_halts_and_turns_laser_off_first():
    order = []
    c = controller(40, 10, stop_tracking=lambda: order.append("stop"), halt=lambda: order.append("halt"))
    c.laser.set = lambda on, real=c.laser.set: (order.append(f"laser {on}"), real(on))
    c.gimbal.move_to = lambda p, t, real=c.gimbal.move_to: (order.append("move"), real(p, t))
    assert c.stow().ok
    assert order[:3] == ["stop", "halt", "laser False"] and order[3] == "move"


def test_stow_reports_failure_when_gimbal_does_not_move():
    c = controller(45, 0, timeout_s=0.3)
    c.gimbal.move_to = lambda p, t: None                  # stuck actuator
    report = c.stow()
    assert not report.ok and "did not reach home" in report.error
    assert c.laser.on is False                            # the laser is off even though the move failed


def test_link_loss_laser_off_now_stow_when_link_returns():
    stopped = []
    c = controller(70, 15, stop_tracking=lambda: stopped.append(True))
    c.track()
    c.on_link_lost()
    assert c.laser.on is False and stopped and c.pending_after_link_loss
    report = c.on_link_restored()
    assert report is not None and report.ok and report.reason == "link restored after loss"
    assert at_home(c) and c.on_link_restored() is None    # only once


# ---------------------------------------------------------------- operator UI
def make_window(app, c, **kw):
    window = MainWindow(stow_controller=c, **kw)
    window.show()
    return window


def close(window, app):
    window.close()
    app.processEvents()


def test_ui_stows_at_startup(app):
    c = controller(120, 20, rate=240)
    window = make_window(app, c, stow_on_shutdown=False)  # the startup stow finishes before the UI is usable
    try:
        assert c.laser.on is False
        assert not window.stow_running() and at_home(c, 0.6)
        assert c.last_report.ok and c.last_report.reason == "startup"
        assert c.last_report.unwound_deg == pytest.approx(120, abs=0.5)
        assert "done (startup" in window.gimbal_label.text()
    finally:
        close(window, app)


def test_stow_button_stops_tracking_laser_off_and_unwinds(app):
    c = controller(0, 0, rate=240)
    window = make_window(app, c, stow_on_startup=False, stow_on_shutdown=False)
    try:
        # select the demo drone and start tracking
        wait_for(lambda: any(d["class"] == "drone" for d in window.last_dets), app=app)
        det = next(d for d in window.last_dets if d["class"] == "drone")
        x, y, w, h = det["bbox"]
        window._on_video_clicked(int(x + w / 2), int(y + h / 2))
        QTest.mouseClick(window.start_button, Qt.LeftButton)
        assert window.tracking
        c.laser.set(True)
        c.track()
        wind(c, 240)                                      # gimbal followed the target past half a turn
        window.gimbal_halted = False
        QTest.mouseClick(window.stow_button, Qt.LeftButton)
        assert not window.tracking and window.state == "IDLE"   # tracking stopped at once
        assert c.laser.on is False                              # laser off at once
        assert not window.stow_button.isEnabled() and not window.start_button.isEnabled()
        wait_for(lambda: not window.stow_running(), app=app)
        app.processEvents()
        assert c.last_report.ok and c.last_report.reason == "operator"
        assert c.last_report.unwound_deg == pytest.approx(240, abs=5)
        assert at_home(c, 0.6)
        time.sleep(0.5)
        app.processEvents()
        assert at_home(c, 0.6) and not window.tracking         # stays home: tracking does not resume
        assert window.stow_button.isEnabled()
        assert "Laser: OFF" in window.gimbal_label.text() and "done (operator" in window.gimbal_label.text()
    finally:
        close(window, app)


def test_demo_gimbal_follows_target_then_stows_on_close(app):
    c = controller(0, 0, rate=240)
    window = make_window(app, c, stow_on_startup=False)
    closed = False
    try:
        wait_for(lambda: any(d["class"] == "drone" for d in window.last_dets), app=app)
        det = next(d for d in window.last_dets if d["class"] == "drone")
        x, y, w, h = det["bbox"]
        window._on_video_clicked(int(x + w / 2), int(y + h / 2))
        window._on_start()
        wait_for(lambda: abs(c.gimbal.true_pan) > 1.0, 10, app=app)   # simulated gimbal turned toward it
        c.laser.set(True)
        close(window, app)
        closed = True
        assert c.last_report.reason == "shutdown" and c.last_report.ok
        assert at_home(c) and c.laser.on is False
    finally:
        if not closed:
            close(window, app)


def test_ui_link_loss_then_restore_stows(app):
    c = controller(0, 0, rate=240)
    window = make_window(app, c, stow_on_startup=False, stow_on_shutdown=False)
    try:
        c.laser.set(True)
        c.track()
        wind(c, 90)
        window.on_gimbal_link_lost()
        assert c.laser.on is False and "link lost" in window.gimbal_label.text()
        assert not window.stow_running()                   # no motion without the link
        window.on_gimbal_link_restored()
        wait_for(lambda: not window.stow_running(), app=app)
        app.processEvents()
        assert c.last_report.ok and c.last_report.reason == "link restored after loss"
        assert at_home(c, 0.6)
    finally:
        close(window, app)
