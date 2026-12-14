# UC-07 laser calibration tests — PROJECT23-11

**Preliminary mock tests only. Physical hardware, ROS 2 integration, and the real
laser (its switch is not chosen yet) have not been validated.** LiDAR has been removed
from the prototype; calibration now uses the aiming laser. The tests use the engine,
operator GUI, gimbal simulator and a simulated laser spot. They do not use a trained
detector or open a camera, serial port, or motor controller.

## Run

From `aimbot_prototype`, use its virtual environment (PyQt6, not the `ui_stack` PySide6 one):

```powershell
$env:QT_QPA_PLATFORM = 'offscreen'
python -m pytest tests/test_calibration.py tests/test_stow.py -q -o junit_family=legacy --junitxml=uc07.xml
```

The JUnit report records the aim-point error, encoder readback and each calibration step
as properties of `test_gui_laser_calibration_at_ten_feet`. Keep generated reports outside
the checkout. `uc07_preliminary_result.json` is the November 13, 2026 result of the former
LiDAR calibration and is kept only as a record.

For an interactive demonstration, unset `QT_QPA_PLATFORM` and run:

```powershell
Remove-Item Env:QT_QPA_PLATFORM -ErrorAction SilentlyContinue
python -m aimbot -c calibration_mock
```

Leave tracking stopped, set the board distance and click **Calibrate with laser**. The
gimbal stows (level, forward, pan unwound to zero), the encoders are zeroed there, the laser
switches on and the laser spot becomes the aim point. The spot is found automatically by
comparing a laser-off and a laser-on frame; if it cannot be found (for example
`laser.backend: none`, where the software cannot switch the laser), the video asks the
operator to click the spot. The laser is switched off at the end, pass or fail. Settings are
stored in the ignored `calibration_mock.json`.

## What is checked

- A GUI click starts the calibration from a nonzero gimbal pose with a deliberately wrong old
  aim point. Fresh feedback must confirm home and the software zero.
- The simulated laser spot sits 18 px right and 11 px up of the image centre; the new aim
  point must be within **1.5 px** of it (mock tolerance, not a hardware requirement).
- Without a switchable laser the GUI enters "click the laser spot" mode and the operator's
  click becomes the aim point.
- Settings survive reload. Invalid distances, busy states, stale or wrong encoder feedback,
  a laser that cannot be switched on, no click before the timeout, failed persistence, a stuck
  gimbal, Stop, Stow and E-stop cannot produce a successful calibration; failed runs keep the
  prior saved settings, and the laser is always off afterwards.

## Stow — tests/test_stow.py

Stow = stop tracking, laser off, gimbal to the level forward home position with pan unwound
fully back to zero. Checked in the simulator: the GUI **STOW** button while tracking with the
laser on; stow at startup (from a pose left wound at 120 deg) and at shutdown; a 300 deg wind
(soft limits widened) unwinds monotonically without taking the short way; multi-turn pan
counting across the encoder's +-180 deg wrap; E-stop switches the laser off and blocks stow
until reset; gimbal link loss switches the laser off at once and stows when the link returns
(FAULT stays latched); losing the remote operator link stows.

## Limits before the bench test

The simulated laser spot has no camera-laser parallax: on the rig the aim point is exact only
at the calibration board distance. `zero_here()` changes software offsets; these tests do not
prove a hardware encoder-reset command. Multi-turn pan is counted from the feedback since the
software started: a cable wound by hand while the software was not running cannot be seen by a
single-turn encoder. With the gimbal link down the gimbal cannot be driven safely, so the stow
waits for the link (the ESP32 / gimbal watchdog stops motion meanwhile).

## UC-09 search mode — PROJECT23-13

**Preliminary mock tests only. Physical hardware, a ROS 2 executor, DDS delivery,
and Jetson timing remain untested.** The tests reuse the existing engine, simulator,
tracker, state machine and ROS publisher code. The ROS API is replaced with message
spies; no trained model or hardware connection is used.

From this folder, using the same prototype virtual environment:

```powershell
python -m pytest tests/test_search_mode.py -q -o junit_family=legacy --junitxml=uc09.xml
python -m aimbot -c search_mock
```

For the interactive mock, press **Start tracking**. The drone is removed during
seconds 5–8 of each 12-second cycle, then returns. Watch the state switch from
TRACKING to SEARCHING while the gimbal holds position. The screen identifies the
scene as a preliminary mock. The detector's confirmation timeout is 0.25 seconds
in this config; the default application config retains its existing timeout.

The automated cases remove the rendered target, move it outside the image, or
occlude it with the simulator's pillar. They verify both angle and rate control:

- Loss detection leads to a SEARCHING message and a hold command, followed by
  continuing state heartbeats and a stationary simulated gimbal.
- State changes publish synchronously, without waiting for the heartbeat timer.
  The ROS bridge's heartbeat throttle must not suppress a changed state.
- A control command calculated before target loss cannot resume tracking motion
  after the hold. An old heartbeat cannot restore a stale TRACKING state.
- Target return allows reacquisition; a search timeout keeps holding, and E-stop
  remains latched when the target returns.

The default `search.coast_s` is now **0**, meaning hold on target loss. A positive
value explicitly enables the existing predictive coasting option. Simulator checks
allow 750 ms to detect removal (including confirmation, frame timing and host
scheduling), 50 ms from the loss transition to publication/hold, and less than
0.2 degrees drift after settling. These are mock regression budgets, not measured
hardware acceptance limits. Separate deterministic checks prove publication occurs
inside the transition callback even when the clock has not advanced.

The wire value for “Search Mode” is **`SEARCHING`**, preserving existing consumers.
The standalone ROS node publishes a plain `std_msgs/String` on `/aimbot/state`;
the prototype bridge publishes its existing JSON state payload on that topic.
They are alternative entry points: run the publisher used by your stack, rather
than starting both on the same topic. Both publication paths are covered by mocks.
The standalone node's real ROS tests skip when `rclpy` is unavailable.

Run the bench check with a real ROS subscriber, then physically obscure/remove a
tracked target and measure publication latency, motion settling, reacquisition and
E-stop behavior on the installed gimbal. Mock API calls do not establish DDS or
physical motion performance.

The recorded November 20, 2026 run passed **21/21 UC-09 checks**. The combined
prototype, ROS-node and travel-limit suite had **154 passes, 9 skips, and no
failures**. Skips cover unavailable ROS 2 and optional training dependencies.
Across the six rendered target-loss cases, detection took 131–250 ms; the mock
publisher received SEARCHING within 0.040 ms of the loss transition, and settled
gimbal drift stayed below 0.012 degrees. These are in-process simulator measurements,
not ROS transport or physical gimbal performance. See [the recorded result](uc09_preliminary_result.json)
for individual cases and untested integration limits.

## UC-23 camera-rate pointing errors — PROJECT23-61

**Preliminary mock tests. Physical cameras/gimbals, Jetson timing and real ROS 2
DDS delivery are untested.** Run from `aimbot_prototype` in its Python environment:

```powershell
python -m pytest tests/test_pointing_error_rate.py -q -o junit_family=legacy --junitxml=uc23.xml
```

The tests feed textured frames into the existing micro tracker, then exercise the
engine's Kalman filter, controller and ROS bridge. Deterministic 30/60/130 Hz cases
check one error per accepted frame, original capture timestamps, radians and
normalized coordinates (+right/+up). ROS API spies check the existing depth-one,
best-effort publishers; they do not simulate an executor or transport delivery.

Live simulator cases run 30/60 Hz cameras with the macro detector capped at 10 Hz,
in both angle and rate control. They measure capture and offset rates, require at
least 90% frame coverage and 80% of the requested rate, then stop the capture thread
and verify hold. Those tolerances allow host scheduling variation and are mock
regression checks, not hardware performance requirements. Rejected measurements or
overloaded processing can reduce output rate; the latest frame takes priority over
building a backlog. The controller keeps its separate 100 Hz prediction loop.

`control.max_measurement_age_s` defaults to **0.12 seconds**. The controller holds
when the last accepted measurement expires, even if external rate commands keep
arriving. Fresh accepted data allows tracking to resume. Duplicates, older frames,
future timestamps, non-finite inputs and outliers cannot refresh that deadline.
An external target referencing an evicted frame is discarded instead of receiving
a newer frame's timestamp. Commands are checked again before sending so a target
change or an expired/superseded measurement cannot send an old command.

The deadline must be tuned against measured camera/processing/transport latency on
the installed hardware. An external ROS controller must also enforce capture-age
and silence timeouts: best-effort publication does not guarantee receipt. Bench
acceptance should log frame IDs/capture stamps, subscriber arrival times and actual
gimbal commands under load and during camera disconnect/reconnect.

See [the recorded preliminary result](uc23_preliminary_result.json) for executed
cases, measured rates, validation scope and remaining integration gaps.
