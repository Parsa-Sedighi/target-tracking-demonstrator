# Target Tracking Demonstrator

**Project 23 · Joint ECE / ME / CS Senior Design**

A multidisciplinary embedded vision and control system for real-time target tracking. The planned system uses camera and LiDAR data to detect and track a target, coordinate tracking commands, and display live video and status to an operator.

## Where the software runs

| Folder | Platform | Purpose |
| --- | --- | --- |
| [`ros2_ws/src/`](ros2_ws/src/) | Jetson | Main ROS 2 software: operator coordination, perception, hardware interfaces, logging, and system startup. |
| [`ui_stack/`](ui_stack/) | Operator PC / laptop | The operator application for viewing video and tracking status, selecting targets, and sending commands. |
| [`firmware/`](firmware/) | External microcontroller / real-time controller | Motor-control firmware and position feedback for the ECE subsystem. |
| [`aimbot_prototype/`](aimbot_prototype/) | PC now; written for the Jetson | Standalone prototype of the full tracking pipeline with the YOLO26 detector. Parts of it can be moved into the stacks above later. |

## Hardware Used
HuskyLens2 - https://www.dfrobot.com/huskylens/huskylens2

**Current status:** development is in progress, and none of it has run on the real hardware yet.

| Area | State |
| --- | --- |
| `aimbot_prototype/` | Working end-to-end prototype on a PC (simulator, webcam or video file), with a trained YOLO26 model. |
| `ui_stack/` | Operator UI with live video, detection overlays, target selection, camera switching and a STOW button (simulated gimbal and laser); runs with demo detections or an RF-DETR model. |
| `ros2_ws/src/` | Early Python modules: RF-DETR training/inference, state machine, camera source, telemetry logger, OCR. These are not yet packaged as ROS 2 nodes. |
| `firmware/` | Not started (folders only). |

Folders with no code yet keep a `placeholder.txt` file so Git preserves them.

## Running the prototype

The prototype is the **AimBot tracking pipeline** in [`aimbot_prototype/`](aimbot_prototype/): YOLO26
drone detection, tracking, Kalman prediction and gimbal control, with Stow, laser calibration and a
built-in simulator. It runs on an ordinary PC and needs no project hardware, GPU or camera. It
includes a trained model and a drone video, `Drone2.mp4`, to run it on.

These steps were tested on Windows 11 with Python 3.11, starting from a fresh clone and fresh
virtual environments, with the CPU build of PyTorch.

**Prerequisites:**
- **Python 3.11** (64-bit) from [python.org](https://www.python.org/downloads/). Other 3.10–3.13
  versions should work but were not tested.
- **Git**.
- About **3 GB** of free disk space: 2 GB for the prototype, 1 GB for the use-case tests.
- Internet access during the install and the first run.

**Get the code:**

```bash
git clone https://github.com/Parsa-Sedighi/target-tracking-demonstrator.git
cd target-tracking-demonstrator
```

On Windows, if PowerShell says running scripts is disabled when you activate a virtual environment
("venv"), see [Windows](#windows) below.

More detail, including troubleshooting and other ways to run, is in
[`aimbot_prototype/README.md`](aimbot_prototype/README.md#quick-start-reproduce-the-prototype).

**1. Create the venv** inside `aimbot_prototype/`, starting from the repository root.

Windows (PowerShell):

```powershell
cd aimbot_prototype
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

macOS / Linux:

```bash
cd aimbot_prototype
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

**2. Install the packages.** Install PyTorch first, using only one of the three lines, then the
rest:

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu    # Windows/Linux, no NVIDIA GPU
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128  # ...or with an NVIDIA GPU
pip install torch torchvision                                                     # ...or on macOS
pip install -r requirements.txt
```

**3. Run the trained YOLO26 model on the drone video** (from `aimbot_prototype/`):

```bash
python -m aimbot -c webcam --video ../Drone2.mp4 --target drone --auto-start
```

A window opens and plays `Drone2.mp4` in a loop through the trained model
(`models/aimbot_yolo26n.pt`). The tracker locks onto the drone within about a second: the state
changes to **TRACKING** and the drone is boxed. No gimbal is attached in this configuration, so
gimbal commands are only shown on screen. With the CPU build of PyTorch, detection runs at about
14 Hz on the test PC, against up to 30 Hz on a GPU.

**4. Run the simulator** (from `aimbot_prototype/`):

```bash
python -m aimbot
```

A window opens with a simulated drone, index card, tennis ball and hand moving in a room, seen by a
simulated camera on a simulated gimbal.

1. Press **Start tracking**. The state changes to **TRACKING**, and the simulated gimbal turns to
   keep the drone at the aim point.
2. Press **STOW (S)**. Tracking stops, the laser switches off and the gimbal returns to level and
   forward, with pan unwound to 0.
3. Optionally, try **Laser OFF/ON (L)**, **E-STOP (Esc)** then **Reset E-stop / fault**, and
   **Calibrate with laser** (with tracking stopped).

**5. Run the automated tests** (from `aimbot_prototype/`):

```bash
python -m pytest
```

Expected: the tests that don't open a window gave **139 passed, 1 skipped** in about 2 minutes;
the GUI tests add 29 more. The real-time simulator tests depend on timing, so run them on an
otherwise idle computer. One test is known to be flaky:
`tests/test_integration.py::test_reacquire_after_occlusion` depends on real-time timing and fails
in roughly half the runs: the drone is reacquired after the occlusion, but sometimes later than the
2.0 s the test allows. If it is the only failure, rerun it on its own with
`python -m pytest tests/test_integration.py::test_reacquire_after_occlusion`.

**If no window opens** and you see `DLL load failed while importing sip: An Application Control
policy has blocked this file`, Windows Smart App Control is blocking PyQt6. The same runs work
without a window:

```bash
python -m aimbot -c webcam --video ../Drone2.mp4 --target drone --auto-start --headless --no-gateway --duration 20
python -m aimbot --headless --no-gateway --auto-start --duration 20
```

They print the tracking state once a second and stop after 20 seconds.

When you are done, run `deactivate` and `cd ..` to return to the repository root.

## Use-case tests

Each use case has automated acceptance tests. They run against simulated or injected inputs: no
hardware is needed, and none of them proves real-hardware performance.

**Setup (once).** UC-07, UC-09, UC-23 and the prototype's Stow tests run in the prototype's venv, from
`aimbot_prototype/` (see [Running the prototype](#running-the-prototype)). The other use cases live in
`ros2_ws/` and `ui_stack/`. They use a second venv in the repository root, because they need
different Qt and OpenCV packages (PySide6 and `opencv-python-headless`), which conflict with the
prototype's. From the repository root:

```powershell
py -3.11 -m venv .venv                      # macOS / Linux: python3.11 -m venv .venv
.venv\Scripts\Activate.ps1                  # macOS / Linux: source .venv/bin/activate
python -m pip install -r ui_stack/requirements.txt pytest
```

**Run.** One command per use case, with the expected result. Add `-p no:cacheprovider` to any
command to avoid creating `.pytest_cache` folders.

| Use case | Run from (venv) | Command | Expected |
| --- | --- | --- | --- |
| UC-07 Laser calibration | `aimbot_prototype/` (prototype) | `python -m pytest tests/test_calibration.py` | 21 passed |
| UC-09 Search mode on target loss | `aimbot_prototype/` (prototype) | `python -m pytest tests/test_search_mode.py` | 21 passed |
| Stow (AimBot prototype) | `aimbot_prototype/` (prototype) | `python -m pytest tests/test_stow.py` | 8 passed |
| UC-23 Pointing errors at the camera frame rate | `aimbot_prototype/` (prototype) | `python -m pytest tests/test_pointing_error_rate.py` | 25 passed |
| UC-10 Camera swap | repository root | `python -m pytest ros2_ws/src/integration_stack/sensor_interface/test_camera_source.py ui_stack/tests/test_camera_swap.py` | 28 passed |
| UC-11 Click to designate any object | repository root | `python -m pytest ui_stack/tests/test_uc11_click_designate.py` | 3 passed |
| UC-12 Keep the chosen target when paths cross | repository root | `python -m pytest ui_stack/tests/test_uc12_target_retention.py` | 3 passed |
| UC-13 Reacquire after a brief blockage | repository root | `python -m pytest ui_stack/tests/test_uc13_reacquisition.py` | 3 passed |
| UC-14 Halt stops all gimbal motion | repository root | `python -m pytest ui_stack/tests/test_uc14_halt.py` | 2 passed (see the note below) |
| UC-15 Manual jog within travel limits | repository root | `python -m pytest ros2_ws/src/perception_stack/detection_tracking/test_uc15_manual_jog.py` | 13 passed |
| UC-16 Startup self-test | repository root | `python -m pytest ui_stack/tests/test_uc16_self_test.py` | 4 passed |
| UC-17 Save the session and shut down safely | repository root | `python -m pytest ui_stack/tests/test_uc17_save_shutdown.py` | 3 passed |
| UC-18 Run an external tracking program | repository root | `python -m pytest ui_stack/tests/test_uc18_external_tracker.py` | 3 passed |
| UC-19 Review a recorded session outside AimBot | repository root | `python -m pytest ui_stack/tests/test_uc19_session_export.py` | 2 passed |
| UC-20 Warn before storage runs out | repository root | `python -m pytest ros2_ws/src/operator_stack/test_uc20_storage_monitor.py` | 3 passed |
| Stow (operator UI) | repository root | `python -m pytest ui_stack/tests/test_stow.py` | 11 passed |

To run everything from the repository root in one go (UC-10 to UC-20 and the operator UI's Stow;
78 tests, about 30 seconds):

```bash
python -m pytest ros2_ws/src/integration_stack/sensor_interface/test_camera_source.py ui_stack/tests ros2_ws/src/perception_stack/detection_tracking/test_uc15_manual_jog.py ros2_ws/src/operator_stack/test_uc20_storage_monitor.py
```

**Notes:**
- **UC-14 on Windows:** `test_halt_zeroes_commands_within_100_ms_and_motion_resumes_only_after_start`
  can fail with `motion resumed while halted`. The cause is the test's own timestamps, not the
  halt gate. On Windows, `time.monotonic()` advances in 15.6 ms steps, so a command sent just
  *before* Halt can get the same timestamp as the Halt press and be counted as "after" it. In 20
  repeated runs, the gate never sent a nonzero command after Halt, while the timestamp check
  flagged one in 15.
- **UC-07 and the prototype's Stow tests** open the prototype's GUI offscreen, so they need PyQt6 to
  load (see the Smart App Control note in [Running the prototype](#running-the-prototype)).
- The operator UI used by the UC-10 and Stow tests can be opened with
  `python ui_stack/run_ui.py --demo` (from the repository root, in the use-case venv). It shows
  simulated detections, a click-to-select target, Start/Stop tracking and a **STOW** button
  driving a simulated gimbal.

## Setting up a Python virtual environment

A virtual environment ("venv") keeps this project's Python packages separate from the rest of your computer, so different projects don't conflict. Each developer should create one locally after cloning the repo.

You need **Python 3.10 or newer**. Check your version with `python3 --version` (macOS/Linux) or `py --version` (Windows). If Python is not installed, download it from [python.org](https://www.python.org/downloads/).

All commands below are run from the root of the repository (the `target-tracking-demonstrator/` folder).

### macOS

```bash
# Create the environment (only needed once)
python3 -m venv .venv

# Activate it (needed every time you open a new terminal)
source .venv/bin/activate

# Upgrade pip
python -m pip install --upgrade pip
```

### Linux (Ubuntu / Jetson)

```bash
# On Ubuntu/Debian, install the venv module first if it is missing
sudo apt update && sudo apt install python3-venv

# Create the environment (only needed once)
python3 -m venv .venv

# Activate it (needed every time you open a new terminal)
source .venv/bin/activate

# Upgrade pip
python -m pip install --upgrade pip
```

> **ROS 2 note:** On the Jetson, ROS 2 Python packages (such as `rclpy`) are installed system-wide by ROS, not through pip. If you use a venv alongside ROS 2, create it with `python3 -m venv --system-site-packages .venv` so those packages remain visible, and source ROS (`source /opt/ros/<distro>/setup.bash`) before activating the venv.

### Windows

In **PowerShell**:

```powershell
# Create the environment (only needed once)
py -m venv .venv

# Activate it (needed every time you open a new terminal)
.venv\Scripts\Activate.ps1

# Upgrade pip
python -m pip install --upgrade pip
```

If PowerShell says running scripts is disabled, run this once and then try activating again:

```powershell
Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned
```

In **Command Prompt (cmd.exe)**, activate with `.venv\Scripts\activate.bat` instead.

### Using the environment

- When the venv is active, your terminal prompt starts with `(.venv)`. Any `pip install` now installs into this project only.
- There is no single `requirements.txt` at the repo root. Each part lists its own dependencies: `ui_stack/requirements.txt` for the operator UI, `aimbot_prototype/requirements.txt` for the prototype (in its own venv), and the RF-DETR install command under [Detection models](#detection-models).
- To leave the environment, run `deactivate`.
- The `.venv/` folder is specific to your machine and is already listed in `.gitignore`, so it won't be committed.
- In VS Code, open the Command Palette and choose **Python: Select Interpreter**, then pick the interpreter inside `.venv`.

## Detection models

The project has two drone detectors. They live in different folders and use **separate virtual environments**, because their dependencies conflict (the prototype uses PyQt6 and full `opencv-python`; `ui_stack` uses PySide6 and `opencv-python-headless`).

| | YOLO26n | RF-DETR Nano |
| --- | --- | --- |
| Code | [`aimbot_prototype/`](aimbot_prototype/) | [`rf_detr.py`](ros2_ws/src/perception_stack/detection_tracking/rf_detr.py) |
| Status | **Trained model included**: `aimbot_prototype/models/aimbot_yolo26n.pt` | Trained on the UAV dataset; the checkpoint is **not in the repository** (116 MB, `runs/` is ignored by Git) |
| Classes | drone, bird, airplane, helicopter | drone |
| Venv | `aimbot_prototype/.venv` (Python 3.11–3.13) | repo-root `.venv` (Python 3.10+) |
| Licence | Ultralytics YOLO: AGPL-3.0 | RF-DETR: Apache-2.0 |

### YOLO26 — AimBot prototype

A standalone prototype of the whole tracking pipeline (camera, YOLO26 detection, tracker, Kalman prediction, gimbal control, operator GUI, logging, simulator). Run everything from the `aimbot_prototype/` folder. Full details are in [`aimbot_prototype/README.md`](aimbot_prototype/README.md).

**Setup and run:** follow [Running the prototype](#running-the-prototype) above, or the [quick start](aimbot_prototype/README.md#quick-start-reproduce-the-prototype) in `aimbot_prototype/README.md`. In short, from `aimbot_prototype/` in its own venv: install PyTorch, then `pip install -r requirements.txt`, then `python -m aimbot` (simulator) or `python -m aimbot -c webcam --video ../Drone2.mp4 --target drone --auto-start` (trained YOLO26 on the included drone video).

**Retrain:** `python tools/train_yolo26.py --data <dataset.yaml>` (add `--quick` for a short pipeline check).

**Model metrics** (stored in the checkpoint; validation set, averaged over all four classes): precision 0.82, recall 0.70, mAP@50 0.83. On macOS the prototype runs YOLO on the CPU (about 110 ms per frame); on an NVIDIA GPU or the Jetson it uses CUDA.

### RF-DETR Nano — `rf_detr.py`

A drone detector based on RF-DETR Nano, with commands to check a dataset, train, and run predictions. Its `DroneDetector` class is what the operator UI in `ui_stack/` loads. Run these commands from the **repository root**.

**Setup (once)**, in the repo-root venv:

```bash
source .venv/bin/activate                # Windows: .venv\Scripts\activate

# NVIDIA GPU (Windows/Linux; RTX 50-series needs CUDA 12.8+):
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
# macOS or CPU only:
pip install torch torchvision

pip install "rfdetr[train]==1.11.2"
```

**Dataset.** The default dataset path is `uav_dataset/uav_dataset_release/visible` in the repo root (not stored in Git). Both YOLO format (`data.yaml` + `images/` and `labels/` folders) and Roboflow COCO exports (`train/`, `valid/`, `test/`, each with `_annotations.coco.json`) are accepted. Pass a different folder as the first argument to any command.

**Run** (`S` is shorthand for the script path):

```bash
S=ros2_ws/src/perception_stack/detection_tracking/rf_detr.py   # Windows PowerShell: $S = "..."

python $S check-data                             # validate the dataset before training
python $S make-subset --train 2000 --val 400 --test 400   # optional small subset → datasets/uav_subset
python $S train datasets/uav_subset --epochs 2   # quick smoke run
python $S train --epochs 20                      # full run → runs/rfdetr_nano/
python $S predict runs/rfdetr_nano/checkpoint_best_total.pth image.jpg
python $S make-dummy-data                        # tiny synthetic dataset, for testing the pipeline only
```

Training picks the best device automatically (CUDA, then Apple MPS, then CPU) and downloads the pretrained Nano weights (~100 MB) on first use. Datasets go in `datasets/` and training output in `runs/`; both are ignored by Git.

**Use the trained model in the operator UI:**

```bash
python -m pip install -r ui_stack/requirements.txt
python ui_stack/run_ui.py                                   # uses runs/rfdetr_nano/checkpoint_best_total.pth
python ui_stack/run_ui.py --model path/to/checkpoint.pth    # a specific checkpoint
python ui_stack/run_ui.py --demo                            # fake detections, no model needed
```

**Status:** the full train → checkpoint → predict pipeline has been tested on synthetic data (COCO format). Dataset checks and subset creation have been tested on YOLO format. A training run on the real UAV dataset was done on November 5, 2026 (`runs/rfdetr_nano/`, kept out of Git); its accuracy numbers are not written up here yet.

## Folder layout

```text
target-tracking-demonstrator/
├── ros2_ws/
│   └── src/
│       ├── operator_stack/
│       │   ├── operator_gateway/
│       │   └── session_target_manager/
│       ├── perception_stack/
│       │   ├── detection_tracking/
│       │   └── fusion_prediction/
│       ├── integration_stack/
│       │   ├── sensor_interface/
│       │   └── control_interface/
│       ├── data_stack/
│       │   └── logging_diagnostics/
│       ├── interfaces/
│       │   ├── msg/
│       │   ├── srv/
│       │   └── action/
│       └── bringup/
│           ├── launch/
│           └── config/
├── ui_stack/
│   └── src/
│       ├── display_gui/
│       ├── input_commands/
│       └── gateway_client/
├── firmware/
│   ├── arduino/
│   ├── src/
│   └── include/
└── aimbot_prototype/
    ├── aimbot/        # tracker, perception, control, gimbal drivers, GUI, simulator
    ├── config/        # settings for each setup
    ├── models/        # trained YOLO26 detector
    ├── tests/
    └── tools/         # training, label audit, run analysis
```

Placeholder files are omitted from the tree for readability.

## Jetson software — `ros2_ws/src/`

This is where the main software stacks running on the Jetson belong. ROS 2 provides communication between them; each stack groups related components by responsibility.

| Folder | What belongs here |
| --- | --- |
| `operator_stack/` | Coordination between the operator and the tracking system. `operator_gateway/` receives UI commands and sends video and status back to the workstation. `session_target_manager/` manages start/stop requests, target selection, and tracking state. |
| `perception_stack/` | Target detection and estimation. `detection_tracking/` detects, classifies, and visually tracks targets in camera frames. `fusion_prediction/` combines visual observations with LiDAR range measurements to estimate target motion. |
| `integration_stack/` | Connections to physical hardware. `sensor_interface/` acquires and publishes camera and LiDAR data. `control_interface/` sends tracking commands to the external controller and receives position and controller feedback. |
| `data_stack/` | Recording and system health. `logging_diagnostics/` records events and telemetry and reports diagnostic information. This folder holds the recording and diagnostic code; generated recordings are runtime output. |
| `interfaces/` | Shared ROS 2 communication definitions used across stacks: `msg/` for messages, `srv/` for request/response services, and `action/` for longer-running operations that need progress or cancellation, if required. |
| `bringup/` | System startup and configuration. `launch/` holds launch files that start the required components together. `config/` holds their runtime parameters and configuration. |

The Jetson coordinates tracking and exchanges commands with the controller. The controller firmware owns the real-time motor-control loop.

## Operator application — `ui_stack/`

This contains the application running on the operator's PC or laptop. It communicates with the Jetson through the operator gateway.

| Folder | What belongs here |
| --- | --- |
| `src/display_gui/` | Screens and visual components for live video, target overlays, and tracking status. |
| `src/input_commands/` | Handling operator actions such as starting or stopping tracking and selecting a target. |
| `src/gateway_client/` | The workstation side of the connection to the Jetson: sending commands and receiving video and status. |

## Controller firmware — `firmware/`

This contains code that runs on the external microcontroller or real-time controller. Its role is to receive commands from the Jetson, control the motors, and return position feedback.

| Folder | What belongs here |
| --- | --- |
| `arduino/` | Arduino sketches (`.ino`), if an Arduino-compatible platform is selected. |
| `src/` | Controller source files for motor control, command handling, and feedback. |
| `include/` | Header files and declarations used by the controller source code. |

The board and firmware framework are still to be selected. These folders reserve space for that work; they do not require separate Arduino and native firmware implementations.

## Planned Operator Workflow

The operator application is intended to provide a simple interface for monitoring and controlling the target tracking system. The planned workflow is:

1. Launch the operator application and establish a connection to the Jetson.
2. View the live camera feed and available target detections.
3. Select a target to begin tracking.
4. Monitor tracking status and system feedback through the interface.
5. Stop tracking or select a different target when needed.

This workflow represents the intended software behavior and may be updated as development progresses.

## UC-10 / PROJECT23-14: preliminary camera-swap testing

`ros2_ws/src/integration_stack/sensor_interface/camera_source.py` provides a shared
camera adapter for the existing operator UI. It converts decoded visible-color
or monochrome frames to the same `uint8` BGR format consumed by the existing
RF-DETR detector and HUD renderer. The UI's **Camera** source replaces the former
**Webcam** entry; Demo and Video file sources keep their existing behavior.

**Preliminary mock test only: real camera hardware and physical swapping are
untested.** The mock backend generates synthetic visible and SWIR-style frames;
it does not simulate SWIR optics or establish model accuracy. Tests reuse the
existing `DemoDetector`, target-selection logic, tracking states, and HUD renderer.
They do not run a trained RF-DETR model or a ROS ingestion node. The adapter can
later be used by a ROS node once that integration exists.

Install the existing UI dependencies and the test runner inside your venv:

```bash
python -m pip install -r ui_stack/requirements.txt pytest
```

Run the preliminary checks from the repository root:

```bash
python -m pytest ros2_ws/src/integration_stack/sensor_interface/test_camera_source.py ui_stack/tests/test_camera_swap.py -v -p no:cacheprovider
```

The tests inject camera frames and disconnection at the capture boundary. They
check visible and monochrome ingestion, 12-bit samples stored in `uint16`, device
release, missing cameras, invalid profiles, stale-frame removal, and successful
tracking after restarting with the replacement sensor. Qt runs offscreen; no
camera or GPU is opened.

**Recorded preliminary result (2026-11-06):** 28 tests passed, with no failures,
errors, or skips, on Windows with Python 3.11.0. The observed mock UI sequence was
visible feed **TRACKING**, injected disconnect **IDLE** with no stale detections,
then SWIR-style feed **TRACKING** after restart and target reselection. Real
hardware acceptance and trained-model accuracy remain untested.

To see the same path in the operator application, start either example:

```bash
python ui_stack/run_ui.py --demo --camera-config ros2_ws/src/bringup/config/camera_visible_mock.json
python ui_stack/run_ui.py --demo --camera-config ros2_ws/src/bringup/config/camera_swir_mock.json
```

For a restart demonstration in one window, use a temporary copy of either JSON
profile, pass that file with `--camera-config`, replace its contents with the other
profile, and press **Restart camera**. The UI reloads the file, releases the old
capture, validates a frame from the new sensor, and clears old target IDs and
selection. Select a target again and press **Start tracking**. Mock sources are
labeled **PRELIMINARY MOCK** on screen. A failed camera shows **Camera unavailable**
instead of silently substituting demo video.

For future hardware testing, change `backend` to `opencv` and set `device` to the
camera index or device path. `pixel_format` describes the decoded output:
`bgr8`, `mono8`, or `mono16`. For `mono16`, set `white_level` to the sensor's maximum
sample value, such as 4095 for unpacked, right-aligned 12-bit data. Scaling uses
that fixed range rather than changing with each frame. OpenCV backend support is
device-dependent; packed pixels, Bayer data, and vendor SDK transports need an
appropriate driver adapter. No SWIR camera driver is claimed to be validated.

Hardware acceptance remains: disconnect the visible camera, attach the SWIR
camera, update only the sensor configuration if needed, restart ingestion, and
verify live video and detector initialization with the actual devices and model.
