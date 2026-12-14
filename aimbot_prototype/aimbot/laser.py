"""Aiming laser (mounted on the gimbal next to the camera).

The hardware switch for the laser is not decided yet, so only two backends exist:

* ``sim``   the simulator draws the laser spot in the rendered image (calibration demo / tests)
* ``none``  no laser hardware: on/off is recorded and shown, nothing is switched

A hardware backend (ESP32 PCB message, Jetson GPIO, ...) only has to implement ``_write``.
Every safety path (stow, E-stop, fault, shutdown) calls ``off()``, which never raises.
"""

from __future__ import annotations

import logging
import threading
from typing import Optional

import cv2
import numpy as np

from . import clock

log = logging.getLogger(__name__)


class LaserBase:
    kind = "base"
    hardware = False     # True only for a backend that really switches a laser

    def __init__(self, cfg: Optional[dict] = None):
        self.cfg = dict(cfg or {})
        self._on = False
        self._lock = threading.Lock()
        self.t_changed = 0.0
        self.switch_count = 0
        self.last_error = ""

    # ------------------------------------------------------------------ backend hook
    def _write(self, on: bool) -> None:
        raise NotImplementedError

    # ------------------------------------------------------------------ public API
    def start(self) -> None:
        self.off()

    def stop(self) -> None:
        self.off()

    @property
    def is_on(self) -> bool:
        return self._on

    def set(self, on: bool) -> bool:
        """Switch the laser. Returns False (and keeps the old state) if the backend failed."""
        on = bool(on)
        with self._lock:
            try:
                self._write(on)
            except Exception as exc:
                self.last_error = str(exc)
                log.error("laser %s failed: %s", "on" if on else "off", exc)
                return False
            if on != self._on:
                self.switch_count += 1
                self.t_changed = clock.now()
            self._on = on
            return True

    def on(self) -> bool:
        return self.set(True)

    def off(self) -> bool:
        try:
            return self.set(False)
        except Exception:   # never let a safety path fail because of the laser
            return False

    def info(self) -> dict:
        return {"kind": self.kind, "on": self._on, "hardware": self.hardware, "switches": self.switch_count,
                "error": self.last_error}


class NoLaser(LaserBase):
    """Placeholder until the laser switch hardware is chosen: state is recorded, nothing is driven."""

    kind = "none"

    def _write(self, on: bool) -> None:
        pass

    def info(self) -> dict:
        d = super().info()
        d["note"] = "no laser hardware configured (laser.backend: none) - on/off is not switched"
        return d


class SimLaser(LaserBase):
    """Laser spot drawn by the simulator. The laser is fixed to the camera, so the spot stays at a
    fixed pixel offset from the image centre (``sim_offset_px``: deliberate misalignment that the
    laser calibration has to find)."""

    kind = "sim"

    def __init__(self, cfg: Optional[dict], world):
        super().__init__(cfg)
        self.world = world
        off = self.cfg.get("sim_offset_px", [18.0, -11.0])
        self.offset_px = (float(off[0]), float(off[1]))
        if world is not None:
            world.laser_offset_px = self.offset_px

    def _write(self, on: bool) -> None:
        if self.world is not None:
            self.world.laser_on = on


def find_laser_spot(img_off: np.ndarray, img_on: np.ndarray, min_contrast: float = 35.0,
                    max_area_frac: float = 0.005) -> Optional[tuple[float, float, float]]:
    """Locate a red laser spot from a laser-OFF / laser-ON pair of BGR frames of a still scene.

    Returns (x, y, contrast) in pixels, or None when there is no single small bright spot
    (laser not visible, scene moved, or too much changed between the frames).
    """
    if img_off is None or img_on is None or img_off.shape != img_on.shape or img_on.ndim != 3:
        return None
    a = img_on.astype(np.float32)
    b = img_off.astype(np.float32)
    d = a - b
    # a red laser raises the red channel much more than green/blue; scene/lighting changes raise all three
    red = d[..., 2] - 0.5 * (d[..., 1] + d[..., 0])
    red = cv2.GaussianBlur(np.clip(red, 0, None), (5, 5), 0)
    _, peak, _, loc = cv2.minMaxLoc(red)
    if peak < min_contrast:
        return None
    mask = (red >= 0.5 * peak).astype(np.uint8)
    n, labels, stats, cents = cv2.connectedComponentsWithStats(mask, connectivity=8)
    lab = labels[loc[1], loc[0]]
    if lab == 0:
        return None
    area = stats[lab, cv2.CC_STAT_AREA]
    if area > max_area_frac * mask.size:
        return None          # a large region changed: not a laser spot
    total = float(mask.sum())
    if total > 3.0 * area:   # several equally strong changes elsewhere: ambiguous
        return None
    ys, xs = np.nonzero(labels == lab)
    w = red[ys, xs]
    return float((xs * w).sum() / w.sum()), float((ys * w).sum() / w.sum()), float(peak)


def create_laser(cfg: Optional[dict], world=None) -> LaserBase:
    c = dict(cfg or {})
    backend = str(c.get("backend", "none")).lower()
    if backend == "sim":
        if world is None:
            log.warning("laser.backend 'sim' needs the simulated camera - using 'none'")
            return NoLaser(c)
        return SimLaser(c, world)
    if backend not in ("none", "", "off"):
        log.warning("laser backend %r is not implemented yet - using 'none'", backend)
    return NoLaser(c)
