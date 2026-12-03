"""UC-06 / PROJECT23-10: log tracking data and camera frames for post-test analysis.

Each tracking session gets its own folder:

    logs/session_20261202_173000_123456/
        telemetry.csv    one row per frame: time, target coordinates, range
        frames/          the camera image for each row (lossless PNG, no overlays)
        summary.json     counts, so you can check that nothing was dropped

Files are written on a background thread, so a slow disk does not freeze the video.
Each frame and its CSV row travel together, which keeps them synchronized.
"""
import csv
import json
import queue
import threading
import time
from datetime import datetime
from pathlib import Path

import cv2

FIELDS = ["frame_index", "timestamp_s", "elapsed_s", "frame_file", "state",
          "target_id", "target_class", "confidence",
          "bbox_x", "bbox_y", "bbox_w", "bbox_h",
          "center_x", "center_y", "dx_px", "dy_px", "range_m"]


class SessionLogger:
    def __init__(self, root="logs", max_waiting=300):
        self.root = Path(root)
        self.max_waiting = max_waiting   # frames allowed to wait for the disk
        self.active = False
        self.folder = None

    def start(self):
        """Create a new session folder and start the writer thread."""
        if self.active:
            return self.folder
        self.folder = self.root / datetime.now().strftime("session_%Y%m%d_%H%M%S_%f")
        (self.folder / "frames").mkdir(parents=True)
        self.received = self.written = self.dropped = self.failed = 0
        self._started = time.monotonic()
        self._queue = queue.Queue(maxsize=self.max_waiting)
        self._thread = threading.Thread(target=self._write_loop, daemon=True)
        self._thread.start()
        self.active = True
        return self.folder

    def log(self, frame, state, target=None, range_m=None):
        """Queue one frame and its data. Never waits for the disk.

        target is a detection dict (id, class, confidence, bbox) or None if the
        target is not visible. range_m stays blank until the LiDAR is connected.
        """
        if not self.active:
            return
        index = self.received
        self.received += 1
        row = {"frame_index": index,
               "timestamp_s": f"{time.time():.6f}",
               "elapsed_s": f"{time.monotonic() - self._started:.6f}",
               "frame_file": f"frames/{index:06d}.png",
               "state": state,
               "range_m": "" if range_m is None else f"{range_m:.3f}"}
        if target is not None:
            x, y, w, h = target["bbox"]
            frame_h, frame_w = frame.shape[:2]
            cx, cy = x + w / 2, y + h / 2
            row.update(target_id=target["id"], target_class=target["class"],
                       confidence=f"{target['confidence']:.3f}",
                       bbox_x=x, bbox_y=y, bbox_w=w, bbox_h=h,
                       center_x=cx, center_y=cy,
                       dx_px=cx - frame_w / 2, dy_px=cy - frame_h / 2)
        try:
            self._queue.put_nowait((frame.copy(), row))
        except queue.Full:
            self.dropped += 1            # counted and reported, never hidden

    def stop(self):
        """Finish writing everything, save summary.json and return the summary."""
        if not self.active:
            return None
        self.active = False
        duration = time.monotonic() - self._started
        self._queue.put(None)            # "no more data" marker
        self._thread.join()
        summary = {"duration_s": round(duration, 3),
                   "frames_received": self.received,
                   "frames_written": self.written,
                   "frames_dropped": self.dropped,
                   "write_errors": self.failed,
                   "complete": self.written == self.received}
        (self.folder / "summary.json").write_text(json.dumps(summary, indent=2))
        return summary

    def _write_loop(self):
        with open(self.folder / "telemetry.csv", "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, FIELDS)
            writer.writeheader()
            while True:
                item = self._queue.get()
                if item is None:
                    break
                frame, row = item
                try:
                    path = self.folder / row["frame_file"]
                    if not cv2.imwrite(str(path), frame, [cv2.IMWRITE_PNG_COMPRESSION, 1]):
                        raise OSError(f"could not write {path}")
                    writer.writerow(row)
                    f.flush()
                    self.written += 1
                except (OSError, cv2.error) as exc:
                    self.failed += 1
                    print(f"[session_logger] {exc}")