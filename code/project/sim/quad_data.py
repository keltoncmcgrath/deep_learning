"""
Data preparation for learning quadcopter dynamics with the MDN ensemble.

The learned model has the same interface as simulateDynamics:
    (state[12], motor_speeds[4])  ->  next state[12]
    state = x, y, z, u, v, w, roll, pitch, yaw, p, q, r
Internally the network predicts the one-step CHANGE in state (standardized),
and the wrapper in final_project.py adds it back onto the current state.

This file is numpy/pandas only (no torch).
"""
import itertools

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view
from scipy.signal import savgol_filter, savgol_coeffs

from .quad_dynamics.quad_dynamics_function import simulateDynamics, m, g, K, l, b, Jx, Jy, Jz

DT = 0.01  # mocap rate (100 Hz); also the dt used for simulated data
STATE_NAMES = ["x", "y", "z", "u", "v", "w", "roll", "pitch", "yaw", "p", "q", "r"]
RPM_COLS = ["rpm0", "rpm1", "rpm2", "rpm3"]

# Default noise levels (per step, per state) used by the simulated-data version.
# process noise: added to the true state after each step (stochastic dynamics)
BASE_PROCESS_STD = np.array([1e-4] * 3 + [2e-3] * 3 + [5e-4] * 3 + [5e-3] * 3)
# measurement noise: added to what the "sensors" report (inputs AND targets are noisy).
# Calibrated so that -meas_noise_scale 1 roughly reproduces the noise in the real flight's one-step
# changes (the causal derivatives behind u,v,w,p,q,r are far noisier than the measured pose).
BASE_MEAS_STD = np.array([3e-4] * 3 + [0.028, 0.039, 0.028] + [3e-4] * 3 + [0.047, 0.049, 0.019])


def featurize(states, motors, prev_states=None, prev_motors=None):
    """
    Network inputs from simulateDynamics-style inputs.
    Absolute world x, y are dropped (dynamics don't depend on where the quad is);
    yaw enters as sin/cos (it is only needed to rotate body velocity into world x, y deltas).

    Optional history (most recent first): prev_states (N, H, 12), prev_motors (N, H, 4).
    Each previous step adds its motor command and the state change that led into the next step.
    """
    s = np.asarray(states, dtype=np.float64).reshape(-1, 12)
    mot = np.asarray(motors, dtype=np.float64).reshape(-1, 4)
    cols = [s[:, 2:3], s[:, 3:6], s[:, 6:8], np.sin(s[:, 8:9]), np.cos(s[:, 8:9]), s[:, 9:12], mot]
    if prev_states is not None and np.asarray(prev_states).shape[1] > 0:
        ps = np.asarray(prev_states, dtype=np.float64)
        pm = np.asarray(prev_motors, dtype=np.float64)
        cur = s
        for k in range(ps.shape[1]):
            older = ps[:, k]
            cols += [pm[:, k], cur[:, 2:] - older[:, 2:]]
            cur = older
    return np.concatenate(cols, axis=1)


class HistoryBuffer:
    """Keeps the previous `history` (state, motors) pairs so rollouts can build the same features."""
    def __init__(self, history):
        self.history, self.states, self.motors = history, [], []

    def reset(self, prev_states, prev_motors):
        """prev_*: the `history` steps BEFORE the first state you will pass in, oldest first."""
        if self.history == 0:
            return
        if len(prev_states) != self.history or len(prev_motors) != self.history:
            raise ValueError(f"need exactly {self.history} previous states and motor commands")
        self.states = [np.asarray(x, dtype=np.float64) for x in prev_states]
        self.motors = [np.asarray(x, dtype=np.float64) for x in prev_motors]

    def features(self, state, motors):
        state = np.asarray(state, dtype=np.float64).reshape(1, 12)
        motors = np.asarray(motors, dtype=np.float64).reshape(1, 4)
        if self.history == 0:
            return featurize(state, motors)
        if len(self.states) != self.history:
            raise RuntimeError("history > 0: call reset(prev_states, prev_motors) first")
        return featurize(state, motors, np.stack(self.states[::-1])[None], np.stack(self.motors[::-1])[None])

    def push(self, state, motors):
        if self.history == 0:
            return
        self.states.append(np.asarray(state, dtype=np.float64))
        self.motors.append(np.asarray(motors, dtype=np.float64))
        self.states, self.motors = self.states[-self.history:], self.motors[-self.history:]


def make_pairs(states, motors_h, idx, horizon, history):
    """
    states: (T,12); motors_h[i]: motor command applied over steps i..i+horizon-1 (their mean).
    Returns features, targets (state[t+horizon]-state[t]) and the history arrays for rows idx.
    """
    prev_s = prev_m = None
    if history > 0:
        prev_s = np.stack([states[idx - k * horizon] for k in range(1, history + 1)], axis=1)
        prev_m = np.stack([motors_h[idx - k * horizon] for k in range(1, history + 1)], axis=1)
    X = featurize(states[idx], motors_h[idx], prev_s, prev_m)
    Y = states[idx + horizon] - states[idx]
    return X, Y, prev_s, prev_m


def feature_names(history=0):
    names = ["z", "u", "v", "w", "roll", "pitch", "sin_yaw", "cos_yaw", "p", "q", "r",
             "motor0", "motor1", "motor2", "motor3"]
    for k in range(1, history + 1):
        names += [f"h{k}_motor{i}" for i in range(4)]
        names += [f"h{k}_d{n}" for n in ["z", "u", "v", "w", "roll", "pitch", "yaw", "p", "q", "r"]]
    return names


def rot_body_to_world(phi, theta, psi):
    """Same rotation that x_rate / y_rate / z_rate in quad_dynamics_function.py use."""
    cf, sf = np.cos(phi), np.sin(phi)
    ct, st = np.cos(theta), np.sin(theta)
    cp, sp = np.cos(psi), np.sin(psi)
    R = np.empty((len(phi), 3, 3))
    R[:, 0, 0] = ct * cp; R[:, 0, 1] = sf * st * cp - cf * sp; R[:, 0, 2] = cf * st * cp + sf * sp
    R[:, 1, 0] = ct * sp; R[:, 1, 1] = sf * st * sp + cf * cp; R[:, 1, 2] = cf * st * sp - sf * cp
    R[:, 2, 0] = -st;     R[:, 2, 1] = sf * ct;                R[:, 2, 2] = cf * ct
    return R


def euler_rates_to_body(roll, pitch, phi_d, theta_d, psi_d):
    """Euler angle rates -> body rates p, q, r (inverse of roll_rate/pitch_rate/yaw_rate in the simulator)."""
    p = phi_d - np.sin(pitch) * psi_d
    q = np.cos(roll) * theta_d + np.sin(roll) * np.cos(pitch) * psi_d
    r = -np.sin(roll) * theta_d + np.cos(roll) * np.cos(pitch) * psi_d
    return p, q, r


def _causal_coeffs(smooth_window):
    """Savitzky-Golay first-derivative filter that evaluates at the NEWEST sample of the window."""
    return savgol_coeffs(smooth_window, 2, deriv=1, delta=DT, pos=smooth_window - 1, use="conv")


def states_from_mocap(df, smooth_window=9, causal=True):
    """
    Build the 12-d simulateDynamics state from the merged CSV.
    Position and Euler angles are measured; body velocity (u,v,w) and body rates (p,q,r)
    are derived with a Savitzky-Golay derivative.
      causal=True : the value at row t uses rows t-smooth_window+1 .. t only (what a real quad has);
                    the first smooth_window-1 rows are not valid.
      causal=False: centered window, which also uses FUTURE rows (offline analysis only).
    """
    pos = df[["raptor03_x", "raptor03_y", "raptor03_z"]].to_numpy()
    roll = df["raptor03_roll"].to_numpy()
    pitch = df["raptor03_pitch"].to_numpy()
    yaw = np.unwrap(df["raptor03_yaw"].to_numpy())   # unwrapping only looks at the previous sample

    if causal:
        c = _causal_coeffs(smooth_window)
        def ddt(a):
            return np.convolve(a, c, mode="full")[:len(a)]
    else:
        def ddt(a):
            return savgol_filter(a, smooth_window, polyorder=2, deriv=1, delta=DT)

    vel_world = np.stack([ddt(pos[:, i]) for i in range(3)], axis=1)
    R = rot_body_to_world(roll, pitch, yaw)
    vel_body = np.einsum("nji,nj->ni", R, vel_world)          # R^T v_world
    p, q, r = euler_rates_to_body(roll, pitch, ddt(roll), ddt(pitch), ddt(yaw))
    return np.column_stack([pos, vel_body, roll, pitch, yaw, p, q, r])


class StreamingStateEstimator:
    """
    Real-time version of states_from_mocap(causal=True): feed it one mocap sample at a time
    (position, roll, pitch, yaw) and it returns the 12-d state, or None until enough samples
    have arrived. Gives the same numbers as the batch version.
    """
    def __init__(self, smooth_window=9):
        self.w = smooth_window
        self.c = _causal_coeffs(smooth_window)
        self.buf = []                       # rows of [x, y, z, roll, pitch, yaw_unwrapped]
        self.last_raw_yaw = None

    def update(self, pos, roll, pitch, yaw):
        if self.last_raw_yaw is None:
            yaw_u = yaw
        else:
            step = (yaw - self.last_raw_yaw + np.pi) % (2 * np.pi) - np.pi
            yaw_u = self.buf[-1][5] + step
        self.last_raw_yaw = yaw
        self.buf.append(np.array([*pos, roll, pitch, yaw_u], dtype=np.float64))
        self.buf = self.buf[-self.w:]
        if len(self.buf) < self.w:
            return None
        d = self.c @ np.array(self.buf)[::-1]               # newest sample first
        R = rot_body_to_world(np.array([roll]), np.array([pitch]), np.array([yaw_u]))[0]
        vel_body = R.T @ d[:3]
        p, q, r = euler_rates_to_body(roll, pitch, d[3], d[4], d[5])
        return np.array([*pos, *vel_body, roll, pitch, yaw_u, p, q, r])


def build_real_dataset(csv_path, max_esc_age=0.05, min_rpm=4000.0, smooth_window=9, rpm_scale=1.0,
                       horizon=1, history=0, causal=True, motor_perm=None):
    """
    Pairs (state_t, motors over t..t+horizon-1) -> state_{t+horizon} - state_t from the merged CSV.
    horizon: steps ahead to predict (1 step = 0.01 s). history: previous model steps (spaced by
    `horizon`) whose motors and state changes are added as inputs.
    Keeps only windows where every sample is consecutive 100 Hz, in flight (mean RPM > min_rpm)
    and has a fresh ESC reading (esc_age_s <= max_esc_age).
    rpm_scale multiplies the logged RPM to put it in simulateDynamics' units.
    motor_perm: optional reordering of the 4 logged motors, so column k of the motor input is
    logged motor motor_perm[k] (used to feed a simulator-trained model).
    """
    df = pd.read_csv(csv_path)
    t = df["t_s"].to_numpy()
    n = len(df)
    states = states_from_mocap(df, smooth_window, causal)
    raw_rpm = df[RPM_COLS].to_numpy()
    motors = raw_rpm * rpm_scale
    if motor_perm is not None:
        motors = motors[:, list(motor_perm)]

    ok_gap = (np.diff(t) > 0.5 * DT) & (np.diff(t) < 1.5 * DT)
    flying = raw_rpm.mean(axis=1) > min_rpm
    fresh = (df["esc_age_s"].to_numpy() <= max_esc_age) if "esc_age_s" in df else np.ones(n, bool)
    ok_row = flying & fresh
    if causal:                                   # first rows have no full window of PAST samples
        ok_row[:smooth_window - 1] = False
    else:                                        # centered window needs samples on both sides
        ok_row[:smooth_window // 2] = False
        ok_row[-(smooth_window // 2):] = False

    # a window of rows a..b is usable if it has no bad rows and no bad gaps
    cum_row = np.concatenate([[0], np.cumsum(~ok_row)])
    cum_gap = np.concatenate([[0], np.cumsum(~ok_gap)])
    cand = np.arange(history * horizon, n - horizon)
    a, b = cand - history * horizon, cand + horizon
    idx = cand[((cum_row[b + 1] - cum_row[a]) == 0) & ((cum_gap[b] - cum_gap[a]) == 0)]

    motors_h = sliding_window_view(motors, horizon, axis=0).mean(axis=-1)   # (n-horizon+1, 4)
    X, Y, prev_s, prev_m = make_pairs(states, motors_h, idx, horizon, history)

    thrust = (K * motors[flying] ** 2).sum(axis=1).mean()
    print(f"[real] {len(idx)} pairs from {len(df)} rows | horizon {horizon} step(s) "
          f"= {horizon * DT:.2f}s | history {history} | {X.shape[1]} input features")
    print(f"[real] velocities/rates: {'CAUSAL (past samples only)' if causal else 'CENTERED (uses future samples)'}"
          f" Savitzky-Golay, window {smooth_window}")
    print(f"[real] mean thrust with these RPMs in the simulator's model: {thrust:.1f} N "
          f"(weight is {m * g:.2f} N) -> rpm_scale of ~{np.sqrt(m * g / thrust) * rpm_scale:.3f} "
          f"would balance it")
    return {"X": X, "Y": Y, "states": states[idx], "motors": motors_h[idx], "t": t[idx],
            "prev_states": prev_s, "prev_motors": prev_m}


# ---- closed-loop excitation for simulated flights -------------------------------------------
# Real flights are flown by a controller, so the motors move ~5% around hover. Open-loop random
# motor commands can't do that without the quad flipping, so the simulated quad is flown by a
# simple attitude/altitude controller with random setpoints instead.
_MIX = np.array([[1, 1, 1, 1], [-1, 1, 1, -1], [-1, -1, 1, 1], [-1, 1, -1, 1]], dtype=np.float64)


def mix_to_motors(thrust, tau_roll, tau_pitch, tau_yaw):
    """Invert simulateDynamics' force/torque equations. Returns motor speeds in the order
    simulateDynamics takes them (it swaps inputs 1 and 2 internally)."""
    c = np.array([thrust / K, tau_roll / (K * l), tau_pitch / (K * l), tau_yaw / b])
    squared = _MIX.T @ c / 4.0                      # rows of _MIX are orthogonal, so A^-1 = A^T / 4
    v1, v2, v3, v4 = np.sqrt(np.clip(squared, 1.0, None))
    return np.array([v1, v3, v2, v4])


def flight_controller(s, roll_ref, pitch_ref, r_ref, z_ref,
                      kp=100.0, kd=14.0, kr=8.0, kz=6.0, kvz=4.0, kv=0.15):
    x, y, z, u, v, w, roll, pitch, yaw, p, q, r = s
    vz = -np.sin(pitch) * u + np.sin(roll) * np.cos(pitch) * v + np.cos(roll) * np.cos(pitch) * w
    thrust = m * (g + kz * (z_ref - z) - kvz * vz) / max(np.cos(roll) * np.cos(pitch), 0.5)
    roll_des = np.clip(roll_ref + kv * v, -0.5, 0.5)       # v_dot = -g*roll  -> damp lateral velocity
    pitch_des = np.clip(pitch_ref - kv * u, -0.5, 0.5)     # u_dot = +g*pitch -> damp forward velocity
    tau_roll = Jx * (kp * (roll_des - roll) - kd * p)
    tau_pitch = Jy * (kp * (pitch_des - pitch) - kd * q)
    tau_yaw = Jz * kr * (r_ref - r)
    return mix_to_motors(thrust, tau_roll, tau_pitch, tau_yaw)


def build_sim_dataset(n_episodes=400, steps=150, process_scale=1.0, meas_scale=0.0,
                      act_std=0.003, seed=0, horizon=1, history=0,
                      excitation="closed_loop", excitation_scale=1.0):
    """
    Roll out simulateDynamics from many random initial states with smooth random motor
    commands around hover, inject noise, and return pairs (same horizon/history options as real).
      process noise: s_{t+1} = simulateDynamics(s_t, u_t) + N(0, process_std^2)   (real stochasticity)
      measurement noise: the dataset sees o_t = s_t + N(0, meas_std^2)            (sensor noise)
    excitation: 'closed_loop' flies the simulated quad with a simple attitude/altitude controller and
    random setpoints (motors vary ~5% like a real flight; excitation_scale scales the setpoint
    randomness). 'open_loop' uses small random motor wiggles (act_std) with no feedback.
    """
    if steps < (history + 1) * horizon + 1:
        raise ValueError("episode_steps too short for this horizon/history")
    rng = np.random.default_rng(seed)
    process_std = BASE_PROCESS_STD * process_scale
    meas_std = BASE_MEAS_STD * meas_scale
    hover = np.sqrt(m * g / (4 * K))            # ~1700 RPM in the simulator's units
    rho = 0.95                                   # command smoothness (~0.2 s correlation time)
    inno = np.sqrt(1 - rho ** 2)

    X, Y, ep_id, motors_all, states_all, prev_s_all, prev_m_all = [], [], [], [], [], [], []
    kept = 0
    for e in range(n_episodes):
        s = np.array([rng.uniform(-1, 1), rng.uniform(-1, 1), rng.uniform(1.0, 3.0),
                      *rng.normal(0, 0.2, 3),
                      *rng.normal(0, 0.05, 2), rng.uniform(-np.pi, np.pi),
                      *rng.normal(0, 0.1, 3)])
        a, c = np.zeros(4), 0.0
        z0 = s[2]
        ou = np.zeros(4)                          # roll_ref, pitch_ref, r_ref, z_ref offset
        ou_std = excitation_scale * np.array([0.08, 0.08, 0.15, 0.3])
        ou_rho = np.array([0.97, 0.97, 0.95, 0.99])
        true_states, cmds = [s], []
        for _ in range(steps):
            if excitation == "closed_loop":
                ou = ou_rho * ou + np.sqrt(1 - ou_rho ** 2) * ou_std * rng.standard_normal(4)
                cmd = flight_controller(s, ou[0], ou[1], ou[2], z0 + ou[3])
            else:
                a = rho * a + inno * act_std * rng.standard_normal(4)
                c = rho * c + inno * act_std * rng.standard_normal()
                cmd = hover * (1.0 + c + a)
            s = np.array(simulateDynamics(s, cmd, DT)) + process_std * rng.standard_normal(12)
            true_states.append(s)
            cmds.append(cmd)
        true_states = np.array(true_states)
        if true_states[:, 2].min() < 0.05:       # skip episodes that touched the simulated floor
            continue
        obs = true_states + meas_std * rng.standard_normal(true_states.shape)
        motors_h = sliding_window_view(np.array(cmds), horizon, axis=0).mean(axis=-1)
        idx = np.arange(history * horizon, steps - horizon + 1)
        Xe, Ye, ps, pm = make_pairs(obs, motors_h, idx, horizon, history)
        X.append(Xe); Y.append(Ye)
        states_all.append(obs[idx]); motors_all.append(motors_h[idx])
        if history > 0:
            prev_s_all.append(ps); prev_m_all.append(pm)
        ep_id.append(np.full(len(idx), kept)); kept += 1

    print(f"[sim] {kept}/{n_episodes} episodes kept, {sum(len(x) for x in X)} pairs | {excitation} | "
          f"horizon {horizon} | history {history} | process_scale={process_scale}, meas_scale={meas_scale}")
    return {"X": np.concatenate(X), "Y": np.concatenate(Y), "episode": np.concatenate(ep_id),
            "states": np.concatenate(states_all), "motors": np.concatenate(motors_all),
            "prev_states": np.concatenate(prev_s_all) if history > 0 else None,
            "prev_motors": np.concatenate(prev_m_all) if history > 0 else None,
            "process_std": process_std, "meas_std": meas_std}


def split_indices(data, args):
    """
    Train/test indices. args needs: mode, split ('time' | 'blocks'), test_frac, block_seconds,
    holdout_every, gap, history, horizon.
      time:   hold out the END of the flight (real) / the LAST episodes (sim)
      blocks: hold out every `holdout_every`-th block of `block_seconds` (real) / episode (sim),
              so train and test cover the same kind of flying.
    Train samples within `gap` samples of a test sample are dropped to avoid leakage.
    """
    n = len(data["X"])
    gap = max(args.gap, (args.history + 1) * args.horizon)
    if args.split == "blocks" and args.holdout_every < 2:
        raise ValueError("holdout_every must be at least 2")
    if args.mode == "sim":
        ep = data["episode"]
        if args.split == "time":
            cut = int((ep.max() + 1) * (1 - args.test_frac))
            test = ep >= cut
        else:
            test = (ep % args.holdout_every) == args.holdout_every - 1
        return np.flatnonzero(~test), np.flatnonzero(test)
    if args.split == "time":
        cut = int(n * (1 - args.test_frac))
        test = np.arange(n) >= cut
    else:
        t = data["t"]
        block = np.floor((t - t[0]) / args.block_seconds).astype(int)
        test = (block % args.holdout_every) == args.holdout_every - 1
    near = np.convolve(test.astype(int), np.ones(2 * gap + 1, dtype=int), mode="same") > 0
    return np.flatnonzero(~near), np.flatnonzero(test)


def physics_delta(s, u, horizon):
    """Noise-free simulateDynamics change over `horizon` steps with the motors held constant."""
    nxt = np.asarray(s, dtype=np.float64)
    for _ in range(horizon):
        nxt = np.array(simulateDynamics(nxt, u, DT))
    return nxt - s


def fit_physics_baseline(data, train_idx, test_idx, horizon, motor_perm="auto", rpm_scale=0.0, n_fit=1000):
    """
    Predict the real flight's state changes with simulateDynamics itself (no learning).
    Two things have to be matched to the real quad, and both are chosen on TRAINING rows only:
      rpm_scale : logged RPM -> simulator RPM units. 0 = auto: mean flight thrust equals weight.
      motor_perm: which logged motor feeds which simulator input. 'auto' tries all 24 orders and
                  keeps the one with the lowest standardized error; or pass e.g. '0,1,2,3'.
    Returns predicted changes for test_idx, the scale, the permutation and its training score.
    """
    states, motors, Y = data["states"], data["motors"], data["Y"]
    if rpm_scale > 0:
        scale = rpm_scale
    else:
        thrust = (K * motors[train_idx] ** 2).sum(axis=1).mean()
        scale = float(np.sqrt(m * g / thrust))
    ystd = Y[train_idx].std(axis=0)
    sub = train_idx[np.linspace(0, len(train_idx) - 1, min(n_fit, len(train_idx))).astype(int)]
    if motor_perm == "auto":
        candidates = list(itertools.permutations(range(4)))
    else:
        candidates = [tuple(int(c) for c in motor_perm.split(","))]

    def predict(perm, idxs):
        return np.array([physics_delta(states[i], (motors[i] * scale)[list(perm)], horizon) for i in idxs])

    best_perm, best_score = None, np.inf
    for perm in candidates:
        score = float(np.mean(((predict(perm, sub) - Y[sub]) / ystd) ** 2))
        if score < best_score:
            best_perm, best_score = perm, score
    return predict(best_perm, test_idx), scale, best_perm, best_score
