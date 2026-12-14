# AimBot prototype — YOLO26 tracking pipeline

A standalone prototype of the whole tracking pipeline: camera ingestion, asynchronous YOLO26
detection, a frame-rate tracker, Kalman prediction and gimbal control, with an operator GUI, data
logging and a simulator. It runs on a PC (simulator, webcam or video file) and is written for the
Jetson Orin Nano with the FLIR Blackfly S, Gremsy Mio and an aiming laser.

It is self-contained and does not change the ROS 2 stacks in `../ros2_ws/` or the operator app in
`../ui_stack/`; parts of it can be moved into those stacks later. Run everything from this folder.

## Quick start: reproduce the prototype

You don't need a GPU, camera, gimbal or laser: by default the prototype runs on its built-in
simulator. These steps were tested on Windows 11 with Python 3.11, using a fresh virtual
environment and the CPU build of PyTorch.

### 1. Prerequisites
- **Python 3.11** (64-bit). Python 3.10, 3.12 and 3.13 should also work, but only 3.11 was
  tested. Download it from [python.org](https://www.python.org/downloads/).
- **Git**.
- About **2 GB** of free disk space for the packages.
- Internet access during the install and the first run. On the first run, the stock COCO
  `yolo26n.pt` (5 MB, which adds the tennis ball, phone and person classes) downloads by itself
  into `models/`.

### 2. Get the code and create a virtual environment
Create a virtual environment ("venv") inside `aimbot_prototype/`. Use it only for this prototype:
the operator UI in `../ui_stack/` needs a different Qt and OpenCV, so it has its own venv (see the
[main README](../README.md)).

Windows (PowerShell):
```powershell
git clone https://github.com/Parsa-Sedighi/target-tracking-demonstrator.git
cd target-tracking-demonstrator\aimbot_prototype
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```
If PowerShell says running scripts is disabled, run
`Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned` once, then activate again.

macOS / Linux:
```bash
git clone https://github.com/Parsa-Sedighi/target-tracking-demonstrator.git
cd target-tracking-demonstrator/aimbot_prototype
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```
Your prompt now starts with `(.venv)`. Run every command below from `aimbot_prototype/`, with the
venv active.

### 3. Install the packages
Install PyTorch first, so pip doesn't pick a different build, then the rest:
```
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu    # Windows/Linux, no NVIDIA GPU
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128  # ...or with an NVIDIA GPU
pip install torch torchvision                                                     # ...or on macOS
pip install -r requirements.txt
```
Run only one of the three PyTorch lines. The CPU build works everywhere; YOLO is just slower.

### 4. Run the simulator
```
python -m aimbot
```
A window opens with a simulated scene: a drone, an index card, a tennis ball and a hand moving in
a room, seen by a simulated camera on a simulated gimbal. Detections come from the simulator, so
no model is used here. Then:
1. Press **Start tracking**. The state changes to **TRACKING**, the drone (the highest-priority
   target) is boxed and the simulated gimbal turns to keep it at the aim point.
2. Press **STOW (S)**. Tracking stops, the laser switches off and the gimbal returns to level and
   forward, with pan unwound to 0.
3. Optionally, try **Laser OFF/ON (L)**, **E-STOP (Esc)** then **Reset E-stop / fault**, and
   **Calibrate with laser** (with tracking stopped).

### 5. Run the trained YOLO26 model on a video
```
python -m aimbot -c webcam --video ../Drone2.mp4 --target drone --auto-start
```
- This runs the trained model `models/aimbot_yolo26n.pt` on `Drone2.mp4`, a drone clip in the
  repository root. Both are included in the repository. The video loops.
- The tracker locks onto the drone within about a second, and the state changes to **TRACKING**.
- Any other `.mp4` with a drone in it works too: replace `../Drone2.mp4` with its path.
- No gimbal is attached in this configuration: gimbal commands are only shown on screen.
- Leave out `--video ...` to use webcam 0 instead.
- On the CPU build of PyTorch, detection runs slower than on a GPU: about 14 Hz on the test PC's
  CPU, against up to 30 Hz on a GPU. The tracker still locks onto the drone.

### 6. Run the automated tests
```
python -m pytest -m "not slow"   # unit tests
python -m pytest                 # all tests, including real-time simulator tests (a few minutes)
```
When these instructions were checked (December 2026), the tests that don't open a window gave **139 passed, 1 skipped** in about 2 minutes. The GUI tests
(`tests/test_calibration.py`, `tests/test_stow.py`, about 30 more tests) also run as part of
`python -m pytest`. The real-time simulator tests depend on timing, so run them on an otherwise idle computer.
One known flaky test: `tests/test_integration.py::test_reacquire_after_occlusion` depends on
real-time timing and fails in roughly half the runs: the drone is reacquired after the occlusion,
but sometimes later than the 2.0 s the test allows. If it is the only failure, rerun it on its own
with `python -m pytest tests/test_integration.py::test_reacquire_after_occlusion`.

### Troubleshooting
| Problem | Fix |
|---|---|
| `No module named 'aimbot'` | Run the command from the `aimbot_prototype/` folder. |
| `No module named ...` for another package, or "ultralytics is not installed" | The venv is not active. Activate it (step 2) and run step 3 again. |
| `ImportError: DLL load failed while importing sip: An Application Control policy has blocked this file` (Windows) | Windows Smart App Control is blocking PyQt6, which the GUI needs. The [headless commands](#other-ways-to-run) still run the simulator and the model without a window. For the GUI, use a PC where Smart App Control is off (Windows Security > App & browser control). |
| The video plays slowly | That is expected on the CPU build. Install the CUDA build of PyTorch if you have an NVIDIA GPU. |
| **Read card (OCR)** reports an error | It needs the Tesseract program. On Windows, install it with the UB Mannheim installer into its default folder. Nothing else depends on it. |

## Other ways to run
```
python -m aimbot --headless --no-gateway --auto-start --duration 20      # simulator, no window; prints status each second
python -m aimbot -c webcam --video ../Drone2.mp4 --target drone --auto-start --headless --no-gateway --duration 20   # YOLO26, no window
python3 -m aimbot -c jetson_headless --headless      # on the Jetson with the hardware
python -m aimbot --connect <jetson-ip>               # GUI on the PC, driving the Jetson
```
Configs are in `config/` (`default.yaml` has every setting, commented); override any value with
`--set key=value`. `python -m aimbot --help` lists every option.

## Stow and laser
**STOW** (button or `S`) stops tracking, switches the laser off and returns the gimbal to the level,
forward-facing home position, unwinding pan fully back to zero (it counts whole turns, so the camera
cable never stays wound). It also runs at startup, at shutdown and when communication drops: if the
remote operator disconnects it stows at once; if the gimbal link drops the laser goes off at once and
the gimbal stows as soon as the link is back (it cannot be driven safely without feedback).
**Calibrate with laser** stows, zeroes the encoders and makes the laser spot the aim point (found
automatically, or click it). The laser's hardware switch is not chosen yet: `laser.backend: none` on
the hardware configs shows the laser state but switches nothing; the simulator draws the spot.

## Model
`models/aimbot_yolo26n.pt` is YOLO26n fine-tuned for 20 epochs on 10,000 images taken evenly from six
drone datasets (Anti-UAV, Drone Hunter, MAV-VID, Roboflow indoor, DUT Anti-UAV, Halmstad). Classes:
drone, bird, airplane, helicopter. Averaged over the datasets' validation images it reaches drone
precision 0.91 and recall 0.87 (PRD target 0.85 / 0.80); it is weakest on tiny, distant drones.
The tennis ball comes from the stock COCO yolo26n, which downloads by itself on the first run.
To retrain it on any YOLO-format dataset: `python tools/train_yolo26.py --data <dataset.yaml>`.

## Using your own model
Any Ultralytics detection model (YOLOv8, YOLO11, YOLO26, ...; `.pt`, `.onnx` or a TensorRT `.engine`) drops in:
```
python -m aimbot -c webcam --video ../Drone2.mp4 --target drone --auto-start --set detector.model=path/to/model.pt
```
Its drone class must be called drone, uav or quadcopter, in any capitalisation; for another name add
`--set detector.class_map.<name>=drone`, and `--set detector.imgsz=<size>` if it was trained at another size.
To score it on a labelled YOLO dataset: `yolo val model=path/to/model.pt data=<dataset.yaml>`.

## Tests
`python -m pytest` covers unit tests, closed-loop simulator tests, the dataset pipeline and the
training tools (see [step 6](#6-run-the-automated-tests)). The tests skip a few checks whose optional
tools are missing (git's http-backend, `psutil`, `py7zr`) and some detector checks until the stock
`yolo26n.pt` has downloaded (start the app once).

## Layout
```
aimbot/      tracker: sensors, perception, control, gimbal drivers, GUI, logging, simulator
             training/: dataset readers, quality filter and builder for retraining
config/      settings for each setup        models/   trained detector
tests/       automated tests                tools/    training, label audit, run analysis, gimbal emulator
```

## Status
* Simulator: capture → gimbal-command latency ~21 ms at the 95th percentile (budget 100 ms); the
  target stays in view in 100 % of tracked frames.
* Not yet run on the physical Jetson, Blackfly, Mio or laser; expect first-power-up fixes such as
  axis signs, baud rates and lead time.
* Index card and hand need team-labelled frames: no public dataset has them.
* Licences: Ultralytics YOLO is AGPL-3.0, and the model was trained partly on research-only datasets
  (Anti-UAV, DUT Anti-UAV, MAV-VID, Drone Hunter); check their terms before using it outside the project.
