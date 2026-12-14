"""Stow (stop tracking, laser off, level + forward with pan unwound to zero) and laser control.

Simulator only (preliminary mock): the gimbal, laser and operator link are simulated.
"""

import math
import os
import socket
import time

import cv2
import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PyQt6.QtCore import Qt
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication, QPushButton

from aimbot import clock
from aimbot.config import load_config
from aimbot.engine import Engine
from aimbot.gimbal.base import GimbalBase
from aimbot.laser import find_laser_spot
from aimbot.types import GimbalCommand
from aimbot.ui.main_window import MainWindow

D, R = math.degrees, math.radians


def wait_for(predicate, timeout=10, app=None):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if app:
            app.processEvents()
        if predicate():
            return
        time.sleep(0.01)
    pytest.fail("timed out")


def make_engine(tmp_path, *extra, config="default"):
    cfg = load_config(config, [f"calibration.file={tmp_path / 'calibration.json'}", f"logging.dir={tmp_path / 'logs'}",
                               "logging.auto_record=false", "sim.scenario=drone_lateral", "seek.target_class=drone",
                               *extra])
    return Engine(cfg)


def at_home(e, tol=0.5):
    g = e.gimbal.state()
    return abs(D(e.gimbal.pan_unwrapped)) < tol and abs(D(g.tilt)) < tol


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


# ---------------------------------------------------------------- units
class _WrappingGimbal(GimbalBase):
    kind = "test"

    def _send_angles(self, pan, tilt):
        pass

    def _send_rates(self, pr, tr):
        pass


def test_unwrapped_pan_counts_whole_turns():
    """The encoder reports -180..180 deg; the stow must still know the camera cable is wound past 180."""
    g = _WrappingGimbal({})
    t = 1.0
    for deg in (0, 90, 170, 179, -179, -150, -90, 0, 90, 179, -170):   # 1.5 turns clockwise, reported wrapped
        g._on_feedback(t, R(deg), 0.0)
        t += 0.01
    assert D(g.pan_unwrapped) == pytest.approx(360 + 190, abs=1e-6)
    for deg in (179, 90, 0, -90, -179, 179, 0):                        # back one and a half turns
        g._on_feedback(t, R(deg), 0.0)
        t += 0.01
    assert D(g.pan_unwrapped) == pytest.approx(0, abs=1e-6)


def test_laser_spot_finder_finds_spot_and_rejects_scene_changes():
    rng = np.random.default_rng(1)
    off = rng.integers(40, 200, (480, 640, 3), dtype=np.uint8)
    on = off.copy()
    cv2.circle(on, (412, 133), 4, (60, 60, 255), -1, cv2.LINE_AA)
    x, y, contrast = find_laser_spot(off, on)
    assert math.dist((x, y), (412, 133)) < 1.0 and contrast > 35
    assert find_laser_spot(off, off.copy()) is None                    # laser not visible
    brighter = cv2.add(off, np.full_like(off, 60))                     # lights changed, no spot
    assert find_laser_spot(off, brighter) is None


# ---------------------------------------------------------------- engine (simulator)
@pytest.mark.slow
def test_stow_unwinds_past_180_without_taking_the_short_way(tmp_path):
    e = make_engine(tmp_path, "gimbal.limits_deg={pan_min: -350, pan_max: 350, tilt_min: -45, tilt_max: 90}",
                    "safety.stow_on_shutdown=false", "safety.stow_timeout_s=15")
    e.start()
    try:
        wait_for(lambda: e.stow_status.get("state") == "done")
        e.gimbal.command(GimbalCommand("rate", R(90), R(20)))           # wind the cable 300 deg clockwise
        wait_for(lambda: D(e.gimbal.pan_unwrapped) > 300, 8)
        e.gimbal.command(GimbalCommand("angle", R(300), R(25)))
        wait_for(lambda: abs(D(e.gimbal.pan_unwrapped) - 300) < 0.5 and abs(D(e.gimbal.state().tilt) - 25) < 0.5, 8)
        path = []
        assert e.command({"cmd": "stow"})["ok"]
        end = time.monotonic() + 15
        while e.stow_status.get("state") == "moving" and time.monotonic() < end:
            path.append(D(e.gimbal.pan_unwrapped))
            time.sleep(0.01)
        assert e.stow_status["state"] == "done", e.stow_status
        assert e.stow_status["unwound_deg"] == pytest.approx(300, abs=1)
        assert min(path) > -1.0                                         # never went past zero the other way
        assert all(b <= a + 0.5 for a, b in zip(path, path[1:]))          # monotonic unwind
        assert at_home(e, 0.3)
    finally:
        e.shutdown()


@pytest.mark.slow
def test_stow_button_stops_tracking_laser_off_home(tmp_path, app):
    e = make_engine(tmp_path, "safety.stow_on_shutdown=false")
    e.start()
    window = MainWindow(e)
    window.show()
    try:
        wait_for(lambda: e.stow_status.get("state") == "done", app=app)
        e.command({"cmd": "start"})
        wait_for(lambda: e.sm.state == "TRACKING" and abs(D(e.gimbal.state().pan)) > 3, 15, app=app)
        laser_btn = next(b for b in window.findChildren(QPushButton) if b.text().startswith("Laser OFF"))
        QTest.mouseClick(laser_btn, Qt.MouseButton.LeftButton)
        wait_for(lambda: e.laser.is_on and e.world.laser_on and laser_btn.text().startswith("Laser ON"), app=app)
        stow_btn = next(b for b in window.findChildren(QPushButton) if b.text().startswith("STOW"))
        QTest.mouseClick(stow_btn, Qt.MouseButton.LeftButton)
        assert not e.laser.is_on                                          # laser off immediately
        assert e.sm.state == "IDLE"                                       # tracking stopped
        wait_for(lambda: e.stow_status.get("state") == "done", 10, app=app)
        assert at_home(e, 0.3)
        time.sleep(1.0)                                                   # and it stays there (no tracking)
        assert at_home(e, 0.3) and e.sm.state == "IDLE"
        wait_for(lambda: window.tel["Stow"].text().startswith("done") and laser_btn.text().startswith("Laser OFF"),
                 app=app)
    finally:
        window.timer.stop()
        window.close()
        e.shutdown()


@pytest.mark.slow
def test_stow_runs_at_startup_and_at_shutdown(tmp_path):
    e = make_engine(tmp_path)
    e.gimbal._pos = [R(120.0), R(20.0)]           # left wound from the last session
    e.start()
    try:
        wait_for(lambda: e.stow_status.get("state") == "done", 10)
        assert e.stow_status["reason"] == "startup"
        assert e.stow_status["unwound_deg"] == pytest.approx(120, abs=1)
        assert at_home(e, 0.3)
        e.command({"cmd": "laser", "on": True})
        e.gimbal.command(GimbalCommand("angle", R(-70), R(-15)))
        wait_for(lambda: abs(D(e.gimbal.state().pan) + 70) < 0.5)
    finally:
        e.shutdown()
    assert e.stow_status["reason"] == "shutdown" and e.stow_status["state"] == "done"
    assert not e.laser.is_on and not e.world.laser_on
    pan, tilt = e.gimbal.true_angles(clock.now())
    assert abs(D(pan)) < 0.3 and abs(D(tilt)) < 0.3


@pytest.mark.slow
def test_estop_turns_laser_off_and_blocks_stow_until_reset(tmp_path):
    e = make_engine(tmp_path, "safety.stow_on_shutdown=false")
    e.start()
    try:
        wait_for(lambda: e.stow_status.get("state") == "done")
        assert e.command({"cmd": "laser", "on": True})["ok"] and e.laser.is_on
        e.command({"cmd": "estop"})
        assert not e.laser.is_on
        assert not e.command({"cmd": "laser", "on": True})["ok"]
        r = e.command({"cmd": "stow"})
        assert not r["ok"] and "E-stop" in r["msg"]
        e.command({"cmd": "reset"})
        assert e.command({"cmd": "stow"})["ok"]
        wait_for(lambda: e.stow_status.get("state") == "done")
    finally:
        e.shutdown()


@pytest.mark.slow
def test_gimbal_link_loss_laser_off_then_stows_when_link_returns(tmp_path):
    e = make_engine(tmp_path, "safety.stow_on_shutdown=false")
    e.start()
    try:
        wait_for(lambda: e.stow_status.get("state") == "done")
        e.command({"cmd": "start"})
        wait_for(lambda: e.sm.state == "TRACKING" and abs(D(e.gimbal.state().pan)) > 3, 15)
        e.command({"cmd": "laser", "on": True})
        real = e.gimbal._on_feedback
        link = {"up": True}
        e.gimbal._on_feedback = lambda *a, **k: real(*a, **k) if link["up"] else None
        link["up"] = False                                                # serial link drops
        wait_for(lambda: e.sm.state == "FAULT", 3)
        assert not e.laser.is_on
        assert any("gimbal link lost" in x[2] for x in e.events)
        time.sleep(0.5)
        link["up"] = True                                                 # link comes back
        wait_for(lambda: e.stow_status.get("reason", "").startswith("gimbal link restored")
                 and e.stow_status.get("state") == "done", 12)
        assert at_home(e, 0.3)
        assert e.sm.state == "FAULT"                                       # fault stays latched for the operator
        assert not e.laser.is_on
    finally:
        e.shutdown()


def _free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


@pytest.mark.slow
def test_operator_link_loss_stows(tmp_path):
    from aimbot.operator.gateway import RemoteEngine

    port = _free_port()
    e = make_engine(tmp_path, "safety.stow_on_shutdown=false", "gateway.enabled=true", "gateway.host=127.0.0.1",
                    f"gateway.port={port}")
    e.start()
    r = RemoteEngine("127.0.0.1", port)
    r.start()
    try:
        wait_for(lambda: e.stow_status.get("state") == "done")
        wait_for(lambda: r.snapshot().get("state", {}).get("state") == "IDLE", 10)
        r.command({"cmd": "start"})
        wait_for(lambda: e.sm.state == "TRACKING" and abs(D(e.gimbal.state().pan)) > 3, 15)
        r.command({"cmd": "laser", "on": True})
        wait_for(lambda: e.laser.is_on)
        r.stop()                                                          # laptop / network goes away
        wait_for(lambda: e.sm.state == "IDLE" and not e.laser.is_on, 5)
        wait_for(lambda: e.stow_status.get("reason") == "operator link lost" and e.stow_status.get("state") == "done", 10)
        assert at_home(e, 0.3)
    finally:
        r.stop()
        e.shutdown()
