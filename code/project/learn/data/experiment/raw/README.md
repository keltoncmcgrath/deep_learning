# Raptor04 system-identification data, 3 Dec 2026

What this data is, how every column was produced, and what has to be handled before training a neural network to estimate the dynamics or its parameters.

## 1. Files

| File | Source log | Duration | Rows (250 Hz) | Conditions |
|---|---|---|---|---|
| `raptor04_flight_2026-12-03.csv` | `log_2_UnknownDate.ulg` (`sess100/log101`) | 176.6 s | 44,151 | Manual RC flight in STABILIZED; in air 1.4 s to 176.4 s |
| `raptor04_handtest_2026-12-03_1652.csv` | `log_0_2026-12-3-16-52-18.ulg` (`2026-12-03/23_50_52`) | 86.5 s | 21,626 | Planned as a props-off hand-carried check. **TO CONFIRM:** the data looks like props were on (see §8.1) |
| `ulg2csv.py` | | | | The script that produced both CSVs from the `.ulg` files |

The `.ulg` files are the primary data. The CSVs are a convenience resampling (§3). Keep the `.ulg` files; anything not in the CSVs (native timestamps, covariances, every estimator field) is only in them.

**Vehicle:** raptor04, a Lumenier LUX F765 NDAA flight controller (single ICM-42688P IMU, BMP280 barometer, no magnetometer) running PX4 v1.15.4 (Lumenier_stable build), a quad-X airframe (`SYS_AUTOSTART 4001`), 6S LiPo, 1400 KV motors, DShot motor protocol (`PWM_MAIN_TIM0 = -2`) with ESC telemetry on USART2.

**Data path:** MoCap at 100 Hz → `mocap_to_px4` (capped at 50 Hz, about 40 Hz in practice) → MAVROS → Wi-Fi / DroneBridge ESP32 → PX4 at about 36 Hz after roughly 10% uplink loss. Everything in the CSVs except the MoCap columns was logged on board, to the SD card, by the PX4 logger with `SDLOG_PROFILE = 32` and a custom `logger_topics.txt`.

## 2. Physical parameters

These are **not measured for raptor04**. Fill this table in before using a physics-structured model.

| Parameter | Value | Status |
|---|---|---|
| Mass $m$ (all-up, with battery) | TO FILL | raptor03 was 2.1 kg on 30 Nov; raptor04 not measured |
| Inertia $J = \mathrm{diag}(J_{xx}, J_{yy}, J_{zz})$ | TO FILL | Bifilar data exists for raptor03 only |
| Rotor positions (m, body FRD) | TO FILL | raptor03: ±91.5 mm and ±122.5 mm from centre. The PX4 allocation uses the normalised ratio 0.76 : 1 (§5) |
| Propeller | TO FILL | |
| Motor KV, pole count | 1400 KV, 14 poles (`MOT_POLE_COUNT`) | The pole count sets the RPM scaling and has not been verified (§8.4) |
| Battery | 6S LiPo | |

## 3. Time base and resampling (read this before anything else)

- `t_s` is seconds since the log started, on PX4's boot clock (the `.ulg` `timestamp` field, converted to seconds).
- Every column sits on a uniform **250 Hz grid (Δt = 4 ms)**, filled by **zero-order hold**: each cell is the most recent sample published at or before that grid time. Nothing is interpolated or filtered by the conversion.
- Each topic's native rate decides how many consecutive rows repeat the same value:

| Native rate | Columns | Rows per new sample | Extra staleness from the hold |
|---|---|---|---|
| ~249 Hz | `rate_*`, `ang_acc_*`, `torque_sp_*`, `thrust_sp_z`, `motor*_cmd` | 1 | 0–4 ms |
| ~200 Hz | `imu_acc_*`, `q*`, `roll/pitch/yaw_rad`, `rate_sp_*` | 1–2 | 0–5 ms |
| ~100 Hz | `ekf_*`, `motor*_rpm`, `esc_voltage_v`, `att_sp_*` | 2–3 | 0–10 ms |
| ~50 Hz | `battery_voltage_v_uncal` | 5 | 0–20 ms |
| ~40 Hz | `stick_*` | ~6 | 0–25 ms |
| ~36 Hz, gaps up to ~300 ms | `mocap_*` | ~7 | 0–28 ms typically |

Consequences for learning:

1. **Repeated rows aren't new information.** A network trained on 250 Hz rows sees duplicated 100 Hz targets and can learn the hold pattern. Either build windows from native timestamps out of the `.ulg`, or downsample everything to 100 Hz with an anti-alias filter, or add a "sample age" feature per signal.
2. **Each sample's timestamp is not when it was measured.** Every topic has sensor and filter delay in addition to the hold above. See §6 for the delay budget.
3. **`mocap_*` uses `timestamp_sample`**, but PX4 sets that equal to the arrival time (§6), so the roughly 24 ms transport delay is still in it.

## 4. Coordinate frames and sign conventions

| Symbol | Frame | Convention |
|---|---|---|
| World | **NED** | x north, y east, z **down**, origin at the EKF origin (the MoCap origin after fusion). Altitude above the origin is $-z$. |
| Body | **FRD** | x forward, y right, z **down** |
| `q0..q3` | Body → NED | Hamilton convention, scalar first: $q = [w, x, y, z]$ |
| `roll/pitch/yaw_rad` | Euler angles | Z-Y-X ($\psi, \theta, \phi$) computed from `q` during conversion |

Rotation and kinematics, with $R = R(q)$ mapping body to NED:

$$
\dot{p} = v, \qquad \dot{v} = g\,e_3 + R\,\frac{f_b}{m} \tag{1}
$$

$$
\dot{R} = R\,[\omega]_\times, \qquad J\dot{\omega} + \omega \times J\omega = \tau \tag{2}
$$

Here $e_3 = [0,0,1]^\top$ and $g = 9.81\ \mathrm{m/s^2}$ points down (+z in NED). $f_b$ is the total body force excluding gravity (thrust plus aerodynamic drag). $\omega$ is the body FRD angular rate and $\tau$ the body torque.

**Two acceleration channels, two definitions:**

- `ekf_ax/ay/az`: **kinematic** acceleration $\dot v$ in **NED**, gravity removed. About 0 in steady hover.
- `imu_acc_x/y/z_m_s2`: **specific force** in **body FRD**, gravity *included*, bias-corrected: $a_{sf} = R^\top(\dot v - g\,e_3) = f_b/m$. About $[0, 0, -9.81]$ in hover. The median in both logs while airborne is −9.9 m/s².

**Thrust and torque setpoints are normalised, not SI.** `thrust_sp_z` is in [−1, 0], with negative meaning upward thrust (FRD). `torque_sp_*` are dimensionless controller outputs in about [−1, 1]. Neither is N or N·m.

## 5. Control architecture and the signal chain

The flights were in **STABILIZED** (PX4 `nav_state 15`). The pilot's sticks command attitude and collective thrust; PX4 closes attitude and rate loops on board:

```
stick_*  ──►  att_sp_* (roll/pitch angle, yaw rate, thrust)
         ──►  [attitude P loop]  ──►  rate_sp_*
         ──►  [rate PID loop]    ──►  torque_sp_*, thrust_sp_z
         ──►  [control allocation, CA_METHOD 2] ──► motor*_cmd ∈ [0,1]
         ──►  DShot (109–1999) ──► ESC ──► motor ──► motor*_rpm (telemetry)
```

The relevant PX4 settings in these logs:

| Parameter | Value | Meaning for modelling |
|---|---|---|
| `MC_ROLL_P` / `MC_PITCH_P` / `MC_YAW_P` | 4.0 / 4.0 / 2.8 | Attitude loop gains |
| `MC_ROLLRATE_P/I/D` | 0.15 / 0.20 / 0.0048 | Roll rate PID (`_K` = 1, no feedforward) |
| `MC_PITCHRATE_P/I/D` | 0.15 / 0.20 / 0.003 | Pitch rate PID |
| `MC_YAWRATE_P/I` | 0.20 / 0.10 | Yaw rate PI |
| `MC_AIRMODE` | 0 | No airmode: at low throttle, attitude authority is clipped |
| `THR_MDL_FAC` | 0 | PX4 assumes **motor command is linear in thrust**. In reality thrust ∝ ω², so the command→thrust map is nonlinear and is something to identify. |
| `MC_BAT_SCALE_EN` | 0 | **No battery-voltage compensation**: the command→thrust gain falls as the battery sags. Use voltage as an input. |
| `MPC_MANTHR_MIN` | 0.08 | Minimum manual throttle; motor commands rarely go below 0.08 in flight |
| `DSHOT_MIN` | 0.055 | Idle: command 0 maps to DShot 109 |

**Motor numbering and layout** (from the PX4 allocation parameters `CA_ROTORn_*`):

| CSV motor | PX4 rotor | Position (normalised x, y in FRD) | `CA_ROTORn_KM` | Spin | ESC output |
|---|---|---|---|---|---|
| `motor1` | 0 | front-right (+0.76, +1) | +0.05 | CCW | 3 |
| `motor2` | 1 | rear-left (−0.76, −1) | +0.05 | CCW | 2 |
| `motor3` | 2 | front-left (+0.76, −1) | −0.05 | CW | 1 |
| `motor4` | 3 | rear-right (−0.76, +1) | −0.05 | CW | 4 |

All four `CA_ROTORn_CT` are 6.5. These are PX4's defaults for a generic quad-X; the positions are ratios, not metres. **Confirm the physical layout and spin directions on raptor04 before relying on this table.** The CSV's `motor*_rpm` columns have already been re-mapped from ESC-output order to motor number using each ESC report's `actuator_function` field.

**This is closed-loop data.** The motor commands are computed from the measured state by PX4's controllers, so plant inputs and outputs are correlated through feedback. For a *plant* model, use actuator-level inputs (`motor*_rpm` or `motor*_cmd` plus voltage), not setpoints. A network fed setpoints learns the closed-loop system, which includes PX4's controller.

## 6. Delay and filtering budget

| Signal | Processing before logging | Approximate group delay |
|---|---|---|
| `rate_*` | 2nd-order low-pass at 40 Hz (`IMU_GYRO_CUTOFF`) plus dynamic FFT notch (`IMU_GYRO_FFT_EN = 1`) | ~5.6 ms, plus a small contribution from the notch |
| `ang_acc_*` | Derivative of the gyro signal, 2nd-order low-pass at 20 Hz (`IMU_DGYRO_CUTOFF`) | ~11 ms |
| `imu_acc_*` | 2nd-order low-pass at 30 Hz (`IMU_ACCEL_CUTOFF`) | ~7.5 ms |
| `ekf_*` | EKF2 output predictor, 100 Hz updates (`EKF2_PREDICT_US = 10000`) | Small, at the IMU end |
| `mocap_*` | MoCap → Wi-Fi → PX4, with `EKF2_EV_DELAY = 0` (uncompensated) | ~24 ms (estimated, ±10 ms) |
| `motor*_rpm` | ESC telemetry, polled one ESC at a time (~2.5 ms each, ~10 ms per motor) | ≥ 10 ms, plus the ESC's own averaging (unknown) |
| `motor*_cmd` → RPM | Motor and rotor dynamics | **Unknown: this is something to identify** |

The filter delays use the low-frequency group delay of a 2nd-order Butterworth low-pass:

$$
\tau_{gd} \approx \frac{\sqrt{2}}{2\pi f_c} \tag{3}
$$

The ~24 ms MoCap delay was estimated by cross-correlating MoCap attitude rates against the gyro in the hand-test log. Per-axis correlations were 0.40–0.68 and per-axis lags 14–36 ms.

Either shift signals by these delays before pairing them, or give the network enough input history (≳ 50–100 ms) to absorb them.

## 7. Column dictionary

| Column | Units | Frame | Source (PX4 topic → field) | Notes |
|---|---|---|---|---|
| `t_s` | s | | (grid) | 250 Hz uniform grid |
| `ekf_x`, `ekf_y`, `ekf_z` | m | NED | `vehicle_local_position` → `x, y, z` | EKF fused with MoCap position and yaw, plus baro height |
| `ekf_vx`, `ekf_vy`, `ekf_vz` | m/s | NED | → `vx, vy, vz` | |
| `ekf_ax`, `ekf_ay`, `ekf_az` | m/s² | NED | → `ax, ay, az` | Kinematic $\dot v$, gravity removed |
| `ekf_xy_valid`, `ekf_z_valid` | 0/1 | | → `xy_valid, z_valid` | Both 1 throughout both logs |
| `q0`–`q3` | | Body → NED | `vehicle_attitude` → `q[0..3]` | Hamilton, $[w,x,y,z]$ |
| `roll_rad`, `pitch_rad`, `yaw_rad` | rad | | computed from `q` | Z-Y-X Euler |
| `rate_x_rad_s`, `rate_y_rad_s`, `rate_z_rad_s` | rad/s | Body FRD | `vehicle_angular_velocity` → `xyz[0..2]` | Bias-corrected, filtered (§6) |
| `ang_acc_x/y/z_rad_s2` | rad/s² | Body FRD | → `xyz_derivative[0..2]` | Filtered at 20 Hz (§6) |
| `imu_acc_x/y/z_m_s2` | m/s² | Body FRD | `vehicle_acceleration` → `xyz[0..2]` | Specific force, gravity included |
| `rate_sp_roll`, `rate_sp_pitch`, `rate_sp_yaw` | rad/s | Body FRD | `vehicle_rates_setpoint` → `roll, pitch, yaw` | Rate loop setpoint |
| `rate_sp_thrust_z` | normalised | Body FRD | → `thrust_body[2]` | Negative is up |
| `att_sp_roll_rad`, `att_sp_pitch_rad`, `att_sp_yaw_rad` | rad | | `vehicle_attitude_setpoint` → `q_d` (computed from) | Attitude loop setpoint |
| `att_sp_thrust_z` | normalised | Body FRD | → `thrust_body[2]` | |
| `thrust_sp_z` | normalised [−1, 0] | Body FRD | `vehicle_thrust_setpoint` → `xyz[2]` | Input to allocation |
| `torque_sp_x/y/z` | normalised | Body FRD | `vehicle_torque_setpoint` → `xyz[0..2]` | Input to allocation; not N·m |
| `motor1_cmd`–`motor4_cmd` | [0, 1] | | `actuator_motors` → `control[0..3]` | Per motor, by PX4 motor number |
| `motor1_rpm`–`motor4_rpm` | RPM (mechanical) | | `esc_status` → `esc[i].esc_rpm` | Re-mapped to motor number; quantised in steps of 14.29 RPM (§8.4) |
| `esc_voltage_v` | V | | `esc_status` → `esc[0].esc_voltage` | **Use this for battery voltage** |
| `battery_voltage_v_uncal` | V | | `battery_status` → `voltage_v` | Reads ~1 V high, with spikes (§8.3) |
| `stick_roll`, `stick_pitch`, `stick_yaw` | [−1, 1] | | `manual_control_setpoint` | Pilot inputs |
| `stick_throttle` | [−1, 1] | | → `throttle` | −1 = throttle low |
| `mocap_x_ned`, `mocap_y_ned`, `mocap_z_ned` | m | NED | `vehicle_visual_odometry` → `position` | MoCap as PX4 received it, after `mocap_to_px4` converted it to NED |
| `mocap_roll_rad`, `mocap_pitch_rad`, `mocap_yaw_rad` | rad | | → `q` (computed from) | Rigid-body attitude offset, see §8.5 |

Blank cells mean no sample of that topic had arrived yet at that time.

## 8. Known data issues

### 8.1 What the hand test actually was

The hand-test log was planned as a props-off check of MoCap fusion, with the drone carried by hand. The data doesn't fit that:

- PX4 flagged the vehicle in air from 3.7 s to 86.0 s.
- The EKF altitude reached 3.4 m above the origin.
- The motor command → RPM relationship matches the flight log almost exactly (command 0.15 → ~6,900 vs ~7,030 RPM; 0.20 → ~7,340 vs ~7,510 RPM).

**TO CONFIRM** whether props were on. If they were off, the RPM data reflects unloaded motors and must not be used for thrust or torque models. If they were on, the log is usable flight data.

### 8.2 Dropouts and gaps

| Log | Logger dropouts | Effect |
|---|---|---|
| Flight | 52 ms at t = 86.34 s; 270 ms at 176.6 s (file closing) | Remove a window of about ±0.1 s around 86.34 s, and the end of the log |
| Hand test | 245 ms at 86.22 s (file closing) | Trim the end of the log |

`mocap_*` also has gaps of up to ~300 ms from Wi-Fi loss. The hold fills these with the previous value; mask them out (detect via repeated values over more than ~30 ms) instead of training on held values.

### 8.3 Battery voltage

`battery_voltage_v_uncal` uses a voltage-divider setting (`BAT1_V_DIV = 11.19`) copied from another flight controller. It reads about 1 V above the ESCs' measurement and spikes up to ~29.5 V. **Use `esc_voltage_v` as the voltage input.** Over the flight it went from 24.1 V to 22.3 V, so the voltage-dependent thrust gain changes across the log (§5, `MC_BAT_SCALE_EN = 0`). ESC current was invalid (~107 A per ESC at idle) and is left out.

### 8.4 RPM resolution and scaling

- **Quantisation:** every reported RPM is a multiple of 100/7 ≈ 14.29 RPM. That's 100-eRPM steps divided by 7 pole pairs, about 0.2% of hover RPM.
- **Pole count:** RPM is computed from electrical RPM using `MOT_POLE_COUNT = 14`. If the motors actually have 12 poles, every RPM value is scaled by 14/12. Verify with a tachometer or the no-load KV check.
- **Timing:** the ESCs are polled round-robin, so each motor's RPM is refreshed about every 10 ms, and the four motors are sampled at staggered times about 2.5 ms apart.

### 8.5 MoCap rigid-body alignment

Median difference between MoCap attitude and PX4's attitude:

| Log | Roll | Pitch | Yaw |
|---|---|---|---|
| Hand test | +0.4° | −2.6° | +0.6° |
| Flight | −2.9° | −5.8° | +0.5° |

Yaw agrees, so EKF fusion (which takes only yaw from MoCap) is fine. The roll/pitch offsets suggest the raptor04 rigid body wasn't defined with the drone level. Don't use `mocap_roll/pitch` as ground truth without correcting for the offset.

### 8.6 Accelerometer bias and calibration

PX4 repeatedly reported "High Accelerometer Bias" during the flight. The automatic calibration (`SENS_IMU_AUTOCAL`) committed a new accelerometer offset of ~0.15–0.17 m/s² per axis at the end of the hand test. Expect a constant bias of that order in `imu_acc_*`, or include a bias term in the model.

### 8.7 Impacts and outliers

Both logs contain short spikes far outside flight dynamics: `imu_acc_z` down to −99 m/s² (~10 g) and `ang_acc_*` up to ±340 rad/s². These are from handling, take-off or landing. Remove or clip them; check against the in-air segments.

### 8.8 Excitation

| Quantity | Flight | Hand test |
|---|---|---|
| Hover motor command (median, airborne) | 0.166 | 0.173 |
| Hover RPM (median) | ~7,040 | ~7,020 |
| Motor command, 95th percentile / max | 0.232 / 0.435 | 0.21 / 0.247 |
| Roll / pitch / yaw rate standard deviation | 0.46 / 0.34 / 0.03 rad/s | 0.48 / 0.31 / 0.09 rad/s |
| Peak roll / pitch / yaw rate | 2.75 / 5.55 / 0.50 rad/s | 4.40 / 3.82 / 0.92 rad/s |
| Position range x / y / z | 4.0 / 3.7 / 4.8 m | 4.0 / 4.3 / 4.1 m |

About 83% of the flight's roll-rate energy is below 1 Hz, and only ~4% is between 3 and 30 Hz. Yaw is barely excited and high-throttle operation is rare. **A model trained on this data will be reliable near hover and at slow roll/pitch manoeuvres only.** It will not generalise to aggressive manoeuvres, large yaw rates or high thrust. Future flights should add sharp doublets per axis (including yaw), frequency sweeps up to ~10 Hz, and throttle steps.

## 9. Recommendations for training a neural-network model

### 9.1 Problem setup

Learn the continuous dynamics $\dot x = f(x, u)$ or a discrete map $x_{k+1} = F(x_k, u_k)$:

- **State:** $x = [v, q, \omega]$, with $v$ in NED or body frame. Position only enters through integration.
- **Input:** $u = [\Omega_1 \ldots \Omega_4, V_{batt}]$, with $\Omega_i = \tfrac{2\pi}{60}\,\mathrm{RPM}_i$ (rad/s) and $V_{batt}$ from `esc_voltage_v`. If you want the model to include the motors, use `motor*_cmd` in place of RPM.
- **Targets:** `imu_acc_*` (body specific force) and `ang_acc_*` (body angular acceleration). Alternatively, take finite differences of `ekf_v*` and `rate_*` at their native rates and filter them yourself; that avoids relying on PX4's 20 Hz derivative filter.

### 9.2 A physics-structured option

A grey-box model that keeps the rigid-body equations (1)–(2) and learns only the force and torque terms is usually far more data-efficient than a black-box network, given about 4 minutes of data:

$$
f_b = -\sum_{i=1}^{4} k_T\,\Omega_i^2\, e_3 \;-\; R^\top D R\, v \;+\; \mathrm{NN}_f(\cdot) \tag{4}
$$

$$
\tau = \sum_{i=1}^{4} r_i \times \left(-k_T \Omega_i^2 e_3\right) + \sum_{i=1}^{4} s_i k_Q \Omega_i^2 e_3 + \mathrm{NN}_\tau(\cdot)
= \begin{bmatrix} -\sum_i y_i\, k_T \Omega_i^2 \\ \sum_i x_i\, k_T \Omega_i^2 \\ \sum_i s_i\, k_Q \Omega_i^2 \end{bmatrix} + \mathrm{NN}_\tau(\cdot) \tag{5}
$$

- $r_i = (x_i, y_i, 0)$: rotor positions in body FRD (§2). Signs: more thrust on the right (y > 0) gives negative roll; more thrust at the front (x > 0) gives positive pitch (nose up).
- $s_i = +1$ for CCW and $-1$ for CW rotors, viewed from above. A CCW rotor's reaction torque on the body is clockwise viewed from above, which is $+z$ in FRD.
- $k_T$, $k_Q$: thrust and drag-torque coefficients.
- $D$: the rotor-drag matrix (as in Faessler et al., 2018, in the project files).
- $\mathrm{NN}_f$, $\mathrm{NN}_\tau$: residual networks for unmodelled effects (ground effect, interference, nonlinearity).

Dividing (4) by $m$ gives the specific force to match against `imu_acc_*`. Equation (5) with $J$ gives the angular acceleration to match against `ang_acc_*`.

### 9.3 Pre-processing checklist

1. **Keep only airborne data, away from the ground:** in air from 1.4 s to 176.4 s (flight), and more than ~0.3 m above the take-off height (`ekf_z < -0.3`) to exclude ground effect. Trim the first and last ~2 s of each in-air segment.
2. **Remove** the dropout windows (§8.2), MoCap gap periods, and impact spikes (§8.7).
3. **Fix the input voltage and RPM issues:** use `esc_voltage_v`; confirm or correct the pole count (§8.4).
4. **Handle the hold pattern:** build windows from the `.ulg` native timestamps, or downsample to 100 Hz with an anti-alias filter, or add a per-signal age feature (§3).
5. **Account for delays:** shift by the known delays (§6), or give the network ≥ 50–100 ms of input history.
6. **Normalise** each channel to zero mean and unit variance, using statistics from the training split only.
7. **Split by contiguous time blocks** (e.g., train on the first 70% of the flight, validate on the next 15%, test on the last 15%). Don't shuffle individual samples across the split: neighbouring 4 ms rows are nearly identical, and random splitting leaks test data into training.
8. **Use only the flight log for training** until §8.1 is resolved.

### 9.4 Identifiability caveats

- **Closed loop:** inputs and outputs are correlated through PX4's feedback (§5). Identify the plant from actuator-level inputs, and check the residuals aren't correlated with the setpoints.
- **Limited excitation** (§8.8): parameters tied to yaw, high thrust and fast dynamics will be poorly determined. Report parameter uncertainty, for example from an ensemble or from the Hessian of the fit.
- **Mass and inertia can't be separated from the thrust and torque coefficients** using this data alone, because only their ratios appear in the accelerations. Fix $m$ and $J$ from direct measurement (§2) and identify $k_T$, $k_Q$ and $D$.

## 10. Reproducing the CSVs

```bash
pip install pyulog numpy
python3 ulg2csv.py <log.ulg> <output.csv>
```

The script reads the `.ulg`, puts every topic on the 250 Hz zero-order-hold grid, converts quaternions to Z-Y-X Euler angles, and re-maps ESC telemetry to motor numbers using each ESC report's `actuator_function` field.
