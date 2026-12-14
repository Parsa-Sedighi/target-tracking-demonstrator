"""Stow: stop tracking, laser off, gimbal to the level, forward-facing home position.

``StowController.stow()`` stops the tracker, blocks tracking commands (the UC-14 halt), switches the
laser off, then drives the gimbal home. Pan is always unwound fully back to zero, so the camera cable
never stays wound:

* ``PanUnwrapper`` counts whole turns from the encoder, which only reports -180..180 deg. It must see
  the gimbal often enough (less than half a turn between readings): call ``track()`` from the UI or
  feedback loop.
* The gimbal is moved home in waypoints of at most ``step_deg`` (90) along the unwinding direction.
  A gimbal that takes the shortest way to each commanded angle therefore always turns the unwinding way,
  instead of "home" being reached by winding the cable a further turn.

Stow is meant to run at startup, at shutdown and when communication drops: ``on_link_lost()`` switches
the laser off at once and ``on_link_restored()`` stows (the gimbal cannot be driven safely without
position feedback; the gimbal/ESP32 watchdog stops it meanwhile).

The gimbal interface matches UC-17's ``GimbalPort`` (``position()`` / ``move_to()``, degrees).
``DemoGimbal`` and ``RecordedLaser`` stand in for the hardware in the operator UI and the tests.
"""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from typing import Callable, Optional, Protocol


def wrap180(deg: float) -> float:
    return (deg + 180.0) % 360.0 - 180.0


class GimbalPort(Protocol):
    def position(self) -> tuple[float, float]: ...          # (pan, tilt) deg, pan as the encoder reports it
    def move_to(self, pan_deg: float, tilt_deg: float) -> None: ...


class LaserPort(Protocol):
    def set(self, on: bool) -> None: ...


class PanUnwrapper:
    """Pan including whole turns, from wrapped (-180..180) encoder readings."""

    def __init__(self, pan_deg: Optional[float] = None):
        self.unwrapped: Optional[float] = pan_deg
        self._last: Optional[float] = None if pan_deg is None else wrap180(pan_deg)

    def update(self, pan_deg: float) -> float:
        if self.unwrapped is None or self._last is None:
            self.unwrapped = pan_deg
        else:
            self.unwrapped += wrap180(pan_deg - self._last)
        self._last = wrap180(pan_deg)
        return self.unwrapped


@dataclass(frozen=True)
class StowReport:
    ok: bool
    reason: str
    unwound_deg: float          # pan (with whole turns) when the stow started
    pan_deg: float              # final pan, unwrapped
    tilt_deg: float
    laser_off: bool
    error: str = ""


class StowController:
    def __init__(self, gimbal: GimbalPort, laser: Optional[LaserPort] = None,
                 halt: Optional[Callable[[], object]] = None, stop_tracking: Optional[Callable[[], object]] = None,
                 home: tuple[float, float] = (0.0, 0.0), step_deg: float = 90.0, tolerance_deg: float = 0.5,
                 timeout_s: float = 15.0, poll_s: float = 0.01):
        if not 0 < step_deg < 180:
            raise ValueError("step_deg must be below 180 so every waypoint turns the unwinding way")
        self.gimbal = gimbal
        self.laser = laser
        self.halt = halt
        self.stop_tracking = stop_tracking
        self.home = home
        self.step = step_deg
        self.tolerance = tolerance_deg
        self.timeout_s = timeout_s
        self.poll_s = poll_s
        self.unwrapper = PanUnwrapper()
        self.link_ok = True
        self.pending_after_link_loss = False
        self.stowing = False
        self.last_report: Optional[StowReport] = None
        self._lock = threading.Lock()
        self._track_lock = threading.Lock()
        self._cancel = threading.Event()

    # ------------------------------------------------------------------ feedback
    def track(self) -> tuple[float, float]:
        """Read the gimbal and update the turn count. Returns (unwrapped pan, tilt)."""
        with self._track_lock:          # the UI timer and the stow thread both read the gimbal
            pan, tilt = self.gimbal.position()
            return self.unwrapper.update(pan), tilt

    # ------------------------------------------------------------------ stow
    def laser_off(self) -> bool:
        if self.laser is None:
            return True
        try:
            self.laser.set(False)
            return True
        except Exception:
            return False

    def cancel(self) -> None:
        self._cancel.set()

    def stow(self, reason: str = "operator") -> StowReport:
        """Blocking stow. Safe to call from any thread; a second call waits for the first."""
        with self._lock:
            self._cancel.clear()
            self.stowing = True
            try:
                report = self._stow(reason)
            finally:
                self.stowing = False
            self.last_report = report
            return report

    def stow_async(self, reason: str = "operator",
                   done: Optional[Callable[[StowReport], None]] = None) -> threading.Thread:
        def run():
            report = self.stow(reason)
            if done is not None:
                done(report)
        th = threading.Thread(target=run, name="stow", daemon=True)
        th.start()
        return th

    def _stow(self, reason: str) -> StowReport:
        for step in (self.stop_tracking, self.halt):
            if step is not None:
                step()
        laser_off = self.laser_off()
        home_pan, home_tilt = self.home
        try:
            start_pan, tilt = self.track()
        except Exception as exc:
            self.pending_after_link_loss = True
            return StowReport(False, reason, float("nan"), float("nan"), float("nan"), laser_off,
                              f"no gimbal position: {exc}")
        deadline = time.monotonic() + self.timeout_s
        pan = start_pan
        # waypoints along the unwinding direction, each less than half a turn
        while True:
            remaining = pan - home_pan
            if abs(remaining) <= self.step:
                waypoint = home_pan
            else:
                waypoint = pan - self.step * (1 if remaining > 0 else -1)
            ok, pan, tilt, error = self._go(waypoint, home_tilt, deadline)
            if not ok:
                return StowReport(False, reason, start_pan, pan, tilt, laser_off, error)
            if waypoint == home_pan:
                return StowReport(True, reason, start_pan, pan, tilt, laser_off)

    def _go(self, pan_target: float, tilt_target: float, deadline: float):
        """Command one waypoint (unwrapped pan) and wait until the gimbal is there."""
        self.gimbal.move_to(wrap180(pan_target), tilt_target)
        pan, tilt = self.track()
        while True:
            if abs(pan - pan_target) <= self.tolerance and abs(tilt - tilt_target) <= self.tolerance:
                return True, pan, tilt, ""
            if self._cancel.is_set():
                return False, pan, tilt, "cancelled"
            if not self.link_ok:
                self.pending_after_link_loss = True
                return False, pan, tilt, "gimbal link lost"
            if time.monotonic() > deadline:
                return False, pan, tilt, f"gimbal did not reach home within {self.timeout_s:.0f} s"
            time.sleep(self.poll_s)
            pan, tilt = self.track()

    # ------------------------------------------------------------------ communication loss
    def on_link_lost(self) -> None:
        """Gimbal link dropped: laser off at once; stow as soon as the link is back."""
        self.link_ok = False
        self.pending_after_link_loss = True
        self.laser_off()
        if self.stop_tracking is not None:
            self.stop_tracking()
        if self.halt is not None:
            self.halt()

    def on_link_restored(self) -> Optional[StowReport]:
        self.link_ok = True
        if not self.pending_after_link_loss:
            return None
        self.pending_after_link_loss = False
        return self.stow("link restored after loss")


# ---------------------------------------------------------------------- stand-ins for the hardware
class DemoGimbal:
    """Simulated pan/tilt gimbal for the display-only operator UI and the tests.

    Behaves like real firmware where it matters for stowing: ``position()`` reports pan wrapped to
    -180..180, and ``move_to()`` turns the shortest way to the commanded angle. ``true_pan`` is the
    real (cable) angle including whole turns, which the software cannot read directly.
    """

    simulated = True

    def __init__(self, pan_deg: float = 0.0, tilt_deg: float = 0.0, rate_dps: float = 60.0,
                 tilt_limits: tuple[float, float] = (-45.0, 90.0), clock: Callable[[], float] = time.monotonic):
        self.true_pan = float(pan_deg)
        self.tilt = float(tilt_deg)
        self.rate = float(rate_dps)
        self.tilt_limits = tilt_limits
        self._clock = clock
        self._t = clock()
        self._target: Optional[tuple[float, float]] = None
        self._lock = threading.Lock()

    def _advance(self) -> None:
        now = self._clock()
        dt, self._t = now - self._t, now
        if self._target is None:
            return
        step = self.rate * dt
        tp, tt = self._target
        self.true_pan += max(-step, min(step, tp - self.true_pan))
        self.tilt += max(-step, min(step, tt - self.tilt))

    def position(self) -> tuple[float, float]:
        with self._lock:
            self._advance()
            return wrap180(self.true_pan), self.tilt

    def move_to(self, pan_deg: float, tilt_deg: float) -> None:
        with self._lock:
            self._advance()
            shortest = wrap180(pan_deg - wrap180(self.true_pan))
            lo, hi = self.tilt_limits
            self._target = (self.true_pan + shortest, max(lo, min(hi, tilt_deg)))


class RecordedLaser:
    """Laser placeholder: the switch hardware is not chosen yet, so the state is only recorded."""

    def __init__(self, on: bool = False):
        self.on = on
        self.history: list[bool] = []

    def set(self, on: bool) -> None:
        self.on = bool(on)
        self.history.append(self.on)
