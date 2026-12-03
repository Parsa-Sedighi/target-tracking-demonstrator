"""UC-06 / PROJECT23-10: session logger tests with synthetic frames (no hardware)."""
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "display_gui"))
from session_logger import SessionLogger

TARGET = {"id": 1, "class": "drone", "confidence": 0.9, "bbox": (10, 20, 30, 40)}


def make_frame(value):
    return np.full((120, 160, 3), value, np.uint8)


def read_rows(folder):
    with open(folder / "telemetry.csv", newline="") as f:
        return list(csv.DictReader(f))


def test_every_row_has_its_matching_frame(tmp_path):
    logger = SessionLogger(tmp_path)
    folder = logger.start()
    for i in range(50):
        logger.log(make_frame(i), "TRACKING", TARGET)
    summary = logger.stop()

    rows = read_rows(folder)
    assert len(rows) == 50 and summary["complete"] and summary["frames_dropped"] == 0
    for i, row in enumerate(rows):
        assert int(row["frame_index"]) == i
        assert np.array_equal(cv2.imread(str(folder / row["frame_file"])), make_frame(i))
    assert json.loads((folder / "summary.json").read_text()) == summary


def test_coordinates_and_range(tmp_path):
    logger = SessionLogger(tmp_path)
    folder = logger.start()
    logger.log(make_frame(0), "TRACKING", TARGET, range_m=12.5)
    logger.log(make_frame(0), "SEARCHING", None)
    logger.stop()

    seen, lost = read_rows(folder)
    assert (float(seen["center_x"]), float(seen["center_y"])) == (25, 40)
    assert (float(seen["dx_px"]), float(seen["dy_px"])) == (-55, -20)
    assert float(seen["range_m"]) == 12.5
    assert lost["center_x"] == "" and lost["range_m"] == ""


def test_nothing_is_logged_outside_a_session(tmp_path):
    logger = SessionLogger(tmp_path)
    logger.log(make_frame(0), "IDLE")
    assert logger.stop() is None
    assert list(tmp_path.iterdir()) == []