# A2RL simulator validation

This report checks the 2025 Grand Challenge layout, the Mode 2 RC interface, firmware-in-the-loop takeoff, and acceleration against recorded competition flights.

| Check | Result | Scope |
| --- | --- | --- |
| MSP RC interface | Four 1000–2000 µs AETR channels round-trip to Mode 2 commands with 1 µs resolution | MSP v1 command framing, channel mapping, and checksum |
| Historical 2026 flow teacher screening | Nine clean two-lap runs with 24 passes each, 40.42–40.45 s, mean crossing speed 4.68 m/s | Both Ladder passes traveled southwest. The runs spent no time below 2 m/s after the first gate. |
| Elodin with Betaflight SITL, 2026 race reconstruction | Clean 24-gate run in 31.657 s, mean gate crossing speed 6.92 m/s | 1 kHz lockstep with 30 Hz synchronized RGB, IMU and Mode 2 commands. The dashboard shows this run. |
| MonoRace Log 8, late segment | Axial specific-force RMSE of 3.41 m/s², bias of +0.45 m/s², and peak error of 14.54 m/s² over 367 windows | Calibrated plant prediction using measured rotor speeds and estimated motion |
| MonoRace Log 5, held-out flight | 1.57 m/s² forward and 1.99 m/s² lateral specific-force RMSE over 897 windows | Horizontal drag prediction using independent flight data |
| MonoRace Log 7, held-out flight | 1.40 m/s² forward and 2.25 m/s² lateral specific-force RMSE over 881 windows | Horizontal drag prediction using independent flight data |

The acceleration tests use 20 ms windows. The early segment of Log 8 provides 319 fitting windows for the horizontal drag parameters. The late segment provides the held-out windows. [MonoRace paper](https://arxiv.org/html/2601.15222) · [4TU competition flight data](https://doi.org/10.4121/039abd82-094c-4c93-baa1-e7446f562e0e)

The 2026 reconstruction uses the horizontal gate centers and plane directions visible in FlyBy's real-flight overlay. It includes two double-aperture frames. The 13.2 cm frame depth comes from the X extent of Berkeley's public gate mesh with its stage set to one meter per unit. The FPV camera, Elodin preview, and collision tests all use that depth. Gate elevations, flight volume, and the launch spot are estimates. The paper's virtual route markers do not become physical gate frames. Venue fidelity still requires a measured layout and official gate CAD. [FlyBy Figures 2 and 5](https://www.imavs.org/pdf/imav.2026.1) · [Berkeley gate mesh](https://github.com/airobotics-ucberkeley/isaac_drone_racer_public/blob/66138b7621f051ce6d31dc418a57edf5027f8381/assets/gate/gate.usd)

The ordered track segments in FlyBy Figure 5 cross the Ladder plane toward the southwest twice. The public replay shows the lower crossings at 20.40 and 40.77 seconds from takeoff. The path goes around the west edge between crossings. The teacher's height profile through that loop is an estimate.

The 2026 teacher limits upward pitch near non-climbing gate approaches and leaves the pitch controller free on climbs. Across the recorded two laps, the highest pitch in the last eight control samples of any non-climbing gate approach was 2.3° below horizontal. This revision crosses gates faster on average than the earlier teacher (4.68 vs. 4.35 m/s) and takes about 1.3 s longer over two laps.

The 2026 simulation camera uses a 70° mount pitch. On the dashboard replay trajectory, the target gate center projects inside the image in 69.4% of sampled approach frames at 70° and all four aperture corners fit in 36.3%. At the old 45° pitch, the same poses give 100% center visibility and 69.2% full-aperture visibility. The projection uses 20 frames per gate at 30 Hz and excludes the last four frames before each crossing. The visibility rates describe geometric projection on this rollout. [KAIST camera setup and gate visibility study](https://onlinelibrary.wiley.com/doi/10.1002/rob.70371)

The dashboard run reached 12.36 m/s. Its body pitch reached 10.96° above horizontal in the last 0.267 s before gate ten on lap one. The flight exported 998 synchronized demonstration samples and a 1,021-frame video with one recorded RC sample per frame. Timing is measured from the first gate to the last. [SITL preset](../assets/a2rl-betaflight-sitl.cli) · [Elodin reproduction commands](../README.md#elodin-and-betaflight-flight-validation)

The dashboard run covered 208.20 m at a mean speed of 6.58 m/s. The first full circuit, measured from gate one on lap one to gate one on lap two, took 16.386 s. The upper-to-lower Ladder took about 2.39 s per lap, down from 2.59 s. The 2026 AI Speed Race runs two consecutive laps and A2RL reports a winning time of 12.032 s for TII Racing. [A2RL results](https://a2rl.io/news/45/A2RL-Drone-Championship-Sets-the-Pace-for-AI-in-Autonomous-Flight) · [FlyBy Speed Racing report](https://informatics.tuwien.ac.at/news/3102)

The new controller optimizes crossing positions and tangents on four open approaches, checks the resulting line against gate frames, and corrects predicted lateral error before the gate plane. The first geometry-only search made contact at gate two, so the accepted search fixes the gates with the least clearance in the measured reference flight. The selected setting improved the two-lap time from 32.999 to 31.657 s. Mean throttle from gate one to the finish was 23.5%. Throttle at or above 90% lasted 0.100 s (0.3% of the timed run).

### Predictive SITL teacher

The teacher previews the change in velocity along the line to compensate for attitude lag. It also estimates where the drone will cross the gate and limits excess lift when the predicted crossing is high. The takeoff and the lower Ladder use their dedicated approach. In the preliminary Rust sweep, 1,332 of 6,207 settings completed the course and the fastest scored 22.950 s. When the most aggressive settings moved to Elodin with Betaflight, the drone contacted the early gate frames.

A moderate setting cleared all 24 gates in 29.475 s with a 24.83% time-weighted receiver throttle and 0.133 s at or above 90% throttle. Its first full circuit took 15.291 s. The upper-to-lower Ladder still took 2.344 s and 2.340 s on the respective laps. A repeat with the same gains made contact on lap two before the third gate, so this run establishes a best observed time for that setting. After widening the third gate’s lateral prediction window and lowering that leg’s target speed, the reference start and a 3 cm lateral-offset start both cleared all 24 gates. They finished in 29.400 s and 29.468 s respectively, with mean receiver throttle of 24.94% and 24.86%. The best run spent 0.100 s at or above 90% throttle. The archived dashboard replay shows the 29.400 s run. The comparison uses reconstructed gate geometry and the state-driven teacher.

### Ladder trajectory search

The search evaluated 10,001 settings for the guide positions, tangents, and turn and braking limits between the upper and lower Ladder apertures. Eight screening states came from two prior Elodin flight exports. A 12% increase to the turn limit alone caused contact before the lower aperture in a full Elodin and Betaflight rollout.

The selected path moved the loop inward and aligned the descent sooner. The nominal and 3 cm offset starts cleared all 24 gates in 29.217 s and 29.267 s. The selected nominal run took 2.145 s and 2.137 s through the Ladder on its respective laps, compared with 2.336 s and 2.326 s on the previous best run. A more aggressive path reduced those splits to 2.057 s and 2.049 s, but cost time on the approach and finished in 29.349 s.

Keeping the original speed schedule on the approach and applying the revised path after the upper crossing reduced the best full run to 28.984 s. The 3 cm offset retest finished in 28.986 s. Both runs cleared 24 gates with zero contact. The nominal run crossed the Ladder in 2.091 s and 2.082 s and averaged 24.46% receiver throttle. An earlier run of this configuration disarmed after 22 crossings without reported contact. The release build repeated the result in 28.961 s, with 24.42% mean throttle and Ladder splits of 2.090 s and 2.079 s. The archived dashboard replay uses the release run.

### MCK stick-input reference

Using TII Racing v3 flights 13p, 14p and 15p on trackRATM, the time-weighted means of the logged throttle channels were 48.2%, 49.1% and 49.7%. Each flight reached 100%. The logs spent 2.6%, 3.6% and 4.9% of their respective observed airborne intervals at or above 90%. The calculation uses the interval between adjacent retained camera samples as its weight. These intervals cover 44.767, 44.501 and 34.701 seconds on trackRATM. The reported 11-second A2RL run needs its own synchronized transmitter trace to measure its throttle distribution. [TII Racing v3 logs](https://github.com/tii-racing/drone-racing-dataset/releases/tag/v3.0.0)

### 80% mean throttle experiment

In a deterministic Rust screening sweep, 169 of 1,201 variants completed the course. The highest time-sampled mean throttle among those finishers was 25.38%. Two coupled attitude-and-throttle candidates then completed all 24 crossings in Elodin + Betaflight SITL. Their measured means were 23.62% in 31.700 s and 23.63% in 31.483 s. Holding the receiver at 80% after the first crossing caused contact before the second gate. The 80% target remains unmet. The Elodin result sidecar calculates the time-weighted receiver throttle from the first crossing through the finish, including the portions of the first and last recorded control samples that lie inside that interval.

Betaflight SITL runs its Acro rate controller and mixer and supplies motor outputs to Elodin. The published measurements cover propulsion and drag under the recorded inputs. To establish controller fidelity on the intended airframe, compare firmware-in-the-loop command timing and body-rate response, then compare RPM, full trajectories, and gate clearances on held-out runs from that airframe. Report the learned pilot's completion rate separately from the state-driven teacher.

## Plant identification from flight logs

Two datasets, two jobs. The MonoRace logs (A2RL airframe: rotor speed, gyro, IMU, EKF) fix the airframe values.
The TII Racing v3 piloted flights (500 Hz motor outputs, battery voltage, mocap pose and velocity; a different 5-inch
quad) test the model structure end to end against open-loop rollouts.

### A2RL airframe from MonoRace logs

`tools/identify_rotor_moments.py` regresses 50 ms gyro changes on rotor speeds, body velocity and rate damping (Log 8
for fitting, Logs 5 and 7 held out). `tests/test_plant_profile.py` ties `assets/a2rl-2025-airframe.toml` to these fits
and to the Rust teacher's rotor limit.

| Quantity | Before | Now | Evidence |
| --- | --- | --- | --- |
| Full-throttle rotor speed | 3,100 rad/s | 3,400 rad/s | 3,300–3,480 rad/s in all three logs, sagging with the battery |
| Roll / pitch torque per rotor thrust | 4.37e-5 / 4.14e-5 | 3.78e-5 / 1.66e-5 (arm scale 0.87 / 0.40) | Held-out R2 0.77–0.81 roll, 0.61–0.80 pitch, slope 0.88–1.01 |
| Roll / pitch rate damping | 0.56 / 0.53 per s | 4.2 / 1.9 per s | Same fit. Without the damping and velocity terms the arm scales come out 0.61 / 0.37, biased low |
| Speed-dependent roll and pitch moments | none | body velocity and velocity x rotor speed terms | Roll R2 0.67 to 0.77–0.81 on the held-out logs |
| Yaw torque per rotor thrust | 0.016 m | 0.0016 m | Windowed fits 0.0016–0.0023 m. Predicting 300 ms of yaw rate from rotor speeds is 3–4x worse at 0.016 m than holding the rate |
| Rotor inertia (yaw reaction) | none | 1.2e-6 kg m² | 1.0–1.4e-6 across four segments |
| Motor time constant | 30 ms | 10 ms rising, 16 ms falling | The rotor-speed slew of the MonoRace logs bounds it from above (17–20 / 25–30 ms; no motor command in the logs). The TII race-flight fit gives 8 / 12.5 ms |

The yaw fits are weak (R2 0.2). Not modeled: battery sag within a run (`tools/make_airframe_variant.py` randomizes the
limit over 3,283–3,470 rad/s), the command-to-thrust curve of this airframe's Betaflight configuration (the logs hold
rotor speeds, not commands), and ground effect.

### Open-loop rollouts on TII Racing flights

`tools/fetch_tii_logs.py` extracts the 500 Hz columns of TII flights from the CC BY 4.0 release (about 25 MB each) and
`tools/identify_plant.py` fits motor lag, drive curve, battery exponent, thrust, drag, inflow, rotor torques and
speed-dependent moments by matching 0.3 s open-loop rollouts. The model sees only motor outputs and battery voltage
(plus the logged attitude for the translational part). Because the target is fast flight, the fit that counts trains on
the race-track flights 13p, 14p and 17p (up to 20 m/s) and is tested on 15p, 16p and 18p, binned by mean speed.
Errors are the norm over the three axes, averaged over windows, against holding the initial value:

| Mean speed | Windows | Velocity error, m/s | Initial velocity held | Body-rate error, rad/s | Initial rate held |
| --- | --- | --- | --- | --- | --- |
| 0–5 m/s | 31 | 0.31 | 1.42 | 1.18 | 0.78 |
| 5–10 m/s | 145 | 0.32 | 5.95 | 1.42 | 1.96 |
| 10–15 m/s | 118 | 0.38 | 5.06 | 1.87 | 4.84 |
| 15–20 m/s | 59 | 0.38 | 2.44 | 1.57 | 4.88 |

Velocity follows the log to about 0.3–0.4 m/s at every speed, a tenth to a sixth of the hold baseline at 5 m/s and
above. Body rates improve to a third of the baseline above 10 m/s, to 70% at 5–10 m/s and are worse than holding the
rate below 5 m/s, where the rates barely change. Fitting on the mixed set of race, ellipse and lemniscate flights gives
the same fast-bin errors (0.37–0.39 m/s, 1.62–1.91 rad/s), so the remaining body-rate error is a limit of the model
structure, not of the training mix. The identified time constants move between fits (rise 6.5–8.3 ms, fall 12.5–22.6 ms),
so they are not well determined. The plant does not reproduce the logged body rates exactly; treat them as approximate.

### Betaflight rate loop in the harness

Stick pulses of 0.25 on a hovering Elodin + Betaflight SITL (`A2RL_ELODIN_STEP_TEST=path.npy`, logged at 1 kHz) give a
body-rate response of 6.1–6.8 rad/s per unit stick. With the preset's PID (P 12, I 22, D 0) the roll rate reaches 63%
in 38–50 ms and the pitch rate in 63–95 ms. That is slower than a typical racing tune, and raising P, I and D
(25/35/8, 40/50/18, TII's 63–75/67–81/46–47) made the loop leave the arena a few seconds after take-off, with and
without the speed-dependent moments and with the original damping. The cause is not found. Until it is, treat the
preset's rate response as slow and the real Betaflight tune of the target drone as unknown.

### Teacher

The hand-tuned teacher and the Betaflight preset were built for the old yaw authority. On the identified plant the
teacher makes contact after 2–3 gates, and scaling the yaw PID (P 45–90, I 30–60) did not help.
`assets/a2rl-2025-airframe-teacher.toml` keeps yaw 0.016 m with symmetric 30 ms lag and every other change above.
With it, Elodin + Betaflight SITL on a CPU-only host cleared 24 gates with no contact from three starts (centre and
±3 cm): 29.597, 29.658 and 29.465 s. Demonstrations from that profile are optimistic in yaw.

## RGB-only gate perception and state estimation

The simulator's gate geometry labels and scores the detector. At run time the detector sees the 160 x 120 RGB frame only. The renderer has no video-link degradation, rolling shutter or motion blur; only exposure is varied.

| Stage | Result |
| --- | --- |
| Gate-frame mask (`training/gate_detector.py`, 16-32-64 channel U-Net) | Validation IoU 0.967 on 12,000 random poses around the course. IoU 0.948 averaged over the 959 frames of a full teacher flight |
| Corner heatmap (one channel, any corner; `tools/train_corner_detector.py --agnostic`) | 0.53 px mean error at 160 x 120. Precision 0.74 and recall 0.72 at threshold 0.3. A four-channel variant that names each corner reached precision 0.42 and recall 0.87 at the same threshold, because the id of a corner seen from behind or edge-on is ambiguous, so the shipped model does not name corners |
| Gate pose from corners (`training/gate_pose.py`) | Detections are matched to the nearest projected map corner of any id, then refined by a fisheye reprojection fit. From a start 0.52 m and 3 degrees off, the median error is 0.26 m and 1.9 degrees (p90 1.0 m and 6 degrees), with the worst frames showing one distant gate |
| Kalman filter (`training/state_estimator.py`) | IMU at 1 kHz, camera pose at 30 Hz with the fit's covariance |

`python -m tools.evaluate_state_estimation trace.npy` runs the detector, pose fit and filter over a recorded flight. On the two-lap teacher
flight (31 s, noisy simulated IMU, frames rendered from the true state):

| Condition | Position RMSE | Velocity RMSE | Attitude RMSE | Largest position error |
| --- | --- | --- | --- | --- |
| IMU only | 17.9 m | 1.60 m/s | 3.7 deg | 38.5 m |
| Camera and IMU | 0.05 m | 0.11 m/s | 0.80 deg | 0.24 m |
| Exposure 0.7 | 0.05 m | 0.09 m/s | 0.73 deg | 0.14 m |
| Exposure 1.3 | 0.06 m | 0.12 m/s | 0.81 deg | 0.22 m |

The believed gate map is the weak point. With the gate positions off by a random 0.1 m (and 1 degree of heading), four seeds give position RMSE of 0.21, 0.19, 0.33 and 0.18 m. At 0.2 m (2 degrees), three of four seeds diverge to 51–179 m and one holds at 0.50 m. The four-channel detector behaved the same way at 0.2 m (one of four held) and only half of its seeds held at 0.1 m. A single seed had looked better at 0.2 m, so the tolerance is about 0.1 m.

Limits. The detector is trained on the simulator's renderer only, and nothing here has seen a real camera. Camera latency is not
modeled. The filter assumes the gate map is known to about 0.1 m and usually loses track at 0.2 m, so a real course needs a
map-uncertainty-aware association, or an online map correction, before this estimate can feed a controller.

## Reproduce the measurements

```bash
cargo build --release --lib --no-default-features
python -m pip install Pillow
python -m tools.prepare_monorace_demos runs/validation/monorace --validation-logs
python -m tools.check_flight_log runs/validation/monorace/log8/imu.csv runs/validation/monorace/log8/ekf.csv
python -m tools.check_lateral_drag \
  --calibration runs/validation/monorace/log8/imu.csv runs/validation/monorace/log8/ekf.csv \
  --flight Log8-holdout runs/validation/monorace/log8/imu.csv runs/validation/monorace/log8/ekf.csv 62.4 69.8 \
  --flight Log5 runs/validation/monorace/log5/imu.csv runs/validation/monorace/log5/ekf.csv 10.85 30 \
  --flight Log7 runs/validation/monorace/log7/imu.csv runs/validation/monorace/log7/ekf.csv 26.45 44.5
```
