# Probabilistic quadcopter dynamics learning

## Objective and scope

Learn continuous-time quadcopter dynamics with a probabilistic neural network that can replace the deterministic plant in the existing simulation. Preserve the custom position controller, PX4-style attitude and rate controllers, actuator path, analytical kinematics, and state integration. Keep the deterministic physics model available as the baseline. The project owner reports prior experimental validation of that model. The present reference is based on source inspection and does not constitute a fresh validation.

This project is rooted at `deep_learning/code/project`. Paths below are relative to that root. The initial deliverable is this reference only. Implementation stages require separate authorization.

## Current repository and simulation

| Location | Current role |
|---|---|
| `sim/simulation_script.py` | `main()` selects the deterministic plant, starts at `z = 0.05115 m` with all other states zero, and constructs `QuadController`. Defaults to a takeoff ramp followed by altitude, X, Y, and yaw steps, with rendering and flight-data overlays disabled. The controller still plots results. |
| `sim/quad_dynamics_deterministic.py` | NumPy rigid-body plant. `DeterministicQuadDynamics(x_prev, motor_speeds, dt)` computes rates and returns the next 12-state tuple, despite its `-> None` annotation. `eulerMethod()` implements explicit Euler integration. |
| `sim/quad_cloop_model.py` | `QuadController` takes an injectable plant callable. Construction runs `simulate_control()`, which schedules controllers, advances the plant, records histories, and handles plotting and optional rendering. |
| `sim/quad_data.py` | Legacy NumPy/pandas/SciPy dataset and state-estimation helpers. The active tree lacks the relative `.quad_dynamics.quad_dynamics_function` import target. `featurize()` includes altitude, sine/cosine of yaw, raw motor speeds and optional history. `make_pairs()` targets fixed-horizon 12-state deltas at a base data interval of 0.01 s. These are legacy conventions, separate from the design below. |
| `sim/trajectories/`, `sim/flight_data/` | Reference trajectories and recorded flight data. `read_trajectory()` reads time, XYZ, and optional yaw for interpolation. `readFlightData()` supports comparison plots. |
| `sim/quad_viz/`, `sim/viditizer.py`, `sim/test_*_script.py` | PyBullet model/assets, video support, and rendering/video scripts. |
| `sim/thrust_analysis.py` | Legacy logarithmic speed-fit analysis with a machine-specific data path and a rad/s plot label. |

The active entry point selects deterministic dynamics by default. Pass `--learned` to use `sim/quad_dynamics_learned.py` and the mean from `learn/mlp/training/sim_3layer_128nodes.pth`. Both plants share the same analytical kinematics, explicit Euler integration, and floor handling. The simulator uses NumPy arrays or tuples at the plant boundary, radians internally, and local script imports. Existing controller methods generally use camelCase.

Run the existing baseline from the project root using the simulator's local Python environment:

```bash
source .venv/bin/activate
(cd sim && python simulation_script.py)
# To run the same simulation with the trained MLP mean
(cd sim && python simulation_script.py --learned)
```

Open the project root in VS Code to use the root `.vscode` settings and `.venv`. The VS Code terminal and debugger put `sim` and `learn` on `PYTHONPATH`. The simulator imports plotting and rendering dependencies even with `render=False`. Run it from `sim` because its data and asset paths are relative to the working directory. The root environment can also access the installed PyTorch and PyYAML packages used by `learn/mlp/main.py`.

### State, frames, and kinematics

| State indices | Components | Frame and units |
|---|---|---|
| 0–2 | `x, y, z` | Inertial/world, simulator FLU convention, m |
| 3–5 | `u, v, w` | Body FLU, m/s |
| 6–8 | `roll, pitch, yaw` or `φ, θ, ψ` | Body attitude relative to the inertial frame, ZYX Euler angles in rad |
| 9–11 | `p, q, r` | Body FLU angular velocity, rad/s |

FLU is forward-left-up. The controller uses the simulator's FRD (forward-right-down) convention for its PX4-style stages. `rotateFrame()` uses `diag(1, -1, -1)` on the position, body velocity, Euler component, body rate, and raw rate-derivative vectors. The plant and saved state histories use FLU. Treat this conversion as the existing code convention and verify it with frame and sign checks during Stage 1.

The active `x_rate()`, `y_rate()`, and `z_rate()` correspond to `R_body_to_world = Rz(ψ) @ Ry(θ) @ Rx(φ)` acting on column vectors. Its transpose maps world vectors into the body frame. The standalone `transform()` helper instead multiplies `Rx @ Ry @ Rz`. It is outside the active propagation path and disagrees for combined rotations. `quad_data.rot_body_to_world()` expresses the active ordering.

The exact Euler rate map implemented by `roll_rate()`, `pitch_rate()`, and `yaw_rate()` is:

```text
T(φ, θ) = [[1, sin(φ) tan(θ), cos(φ) tan(θ)],
           [0, cos(φ),       -sin(φ)      ],
           [0, sin(φ)/cos(θ), cos(φ)/cos(θ)]]

[φ_dot, θ_dot, ψ_dot] = T(φ, θ) @ [p, q, r]
```

The state retains Euler angles for the intended near-level PID-controlled regime. Body angular velocities and Euler angle rates are distinct. The exact map is singular at pitch ±π/2. Internal controller quaternions do not change the plant state representation.

### Plant, motors, and controller timing

- The active Orange Pi parameter block supplies gravity, mass, arm length, lift and reaction-torque coefficients, and diagonal inertia. The plant computes collective thrust and signed motor torques from squared motor speeds. Its derivative helpers include gravity, rotating-frame translational terms, and gyroscopic coupling. It has no explicit translational aerodynamic drag or wind model.
- At the plant boundary, retain the four incoming motor slots in their original order. Internally, `DeterministicQuadDynamics()` assigns `(v1, v2, v3, v4) = motor_speeds[[0, 2, 1, 3]]` conceptually, rounding each speed to five decimals. Confirm physical motor numbering, rotation signs, and mapping to the allocator and logged `rpm0` through `rpm3` before preparing labels. Avoid applying the internal permutation twice.
- `allocate()` uses an effectiveness matrix and normalized pseudoinverse, mixes with airmode disabled, handles yaw separately, and clips the four actuator setpoints. `convertActuatorSetpoint()` maps them to simulated shaft speeds via an instantaneous logarithmic fit, with no explicit motor-lag state. The plant labels its inputs RPM, while the conversion and the fit-analysis script label speeds rad/s. The effective units and coefficient calibration require verification. Preserve baseline behavior pending that check.
- `positionController()` uses XYZ PID errors, projects horizontal commands using yaw, clips desired roll and pitch, and supplies a negative FRD thrust-Z setpoint. `attitudeController()` uses reduced quaternion attitude error, weighted yaw, and rate limits to generate desired body rates. `rateController()` uses proportional rate error, a saturation-aware integral term, and derivative-on-measurement feedback.
- Nominal position, attitude, and rate frequencies are 50, 250, and 1000 Hz, respectively. The loop advances a 0.001 s base clock and compares floating-point elapsed times to schedule updates. The plant receives the measured `rate_dt` for the rate iteration. `update_dynamic_vars()` currently differences body rates against the most recent logged sample and divides by fixed `delta_t`. Verify the denominator on iterations where scheduling makes those intervals differ.
- On a rate iteration, the controller consumes the previous raw angular acceleration after FLU-to-FRD conversion. It uses `filtered = 0.16 * raw + 0.84 * previous_filtered` and subtracts the gain-weighted result from the torque command. The mixer then computes motor commands, the plant advances in FLU, and the new raw derivative is stored for the next rate update. The FRD filter history stays in the rate controller's frame.
- Explicit Euler uses derivatives evaluated at the same previous state. The plant applies an analytical floor rule when the proposed altitude is negative and descending, resetting altitude, body `w`, and its update. Exclude contact effects from the free-flight regression targets and confirm how to share the floor handling in Stage 1.

## Agreed network inputs and prediction targets

```text
features = [u, v, w, p, q, r, roll, pitch, rpm1², rpm2², rpm3², rpm4²]
targets  = [u_dot, v_dot, w_dot, p_dot, q_dot, r_dot]
```

The 12 features use body linear and angular velocities for flight dynamics and frame coupling, roll and pitch for gravity in body coordinates, and squared shaft speeds for approximate thrust and torque scaling. The RPM subscripts index the four agreed input slots once the convention is verified. Use actual shaft RPM when available and simulated effective shaft speed for deterministic training after unit verification. Square speeds before standardizing. Squaring is feature engineering, with the network free to learn the relationship.

Exclude absolute position under spatial invariance, yaw under heading-invariant free-flight dynamics, and `dt` because the targets are continuous-time derivatives. Keep yaw in the state for kinematics and controller feedback. If a later design needs yaw as input, use sine and cosine.

The three translational targets are derivatives of rotating body-frame velocity components. With `v_b = [u, v, w]`, `ω_b = [p, q, r]`, and `R_wb` the world-to-body rotation:

```text
a_b       = R_wb @ d(v_world)/dt
d(v_b)/dt = a_b - cross(ω_b, v_b)
          = F_net_body / mass - cross(ω_b, v_b)
d(ω_b)/dt = inv(J) @ (torque_body - cross(ω_b, J @ ω_b))
```

Here net force includes gravity. Predict all six derivatives directly, including the effects of thrust, torque, gravity, aerodynamic effects present in the data, and translational and rotational coupling. The initial model has no separate gravity, force, torque, or specific-force output.

## Gaussian regression and initial architecture

Use a conditional six-dimensional Gaussian, `y | z ~ Normal(μ(z), diag(variance(z)))`, where `z` is the feature vector here. The six mean outputs and six variance outputs follow the target order above. A diagonal covariance is the agreed initial simplification. Architecture and optimizer settings are starting choices subject to evaluation.

```text
12 inputs -> standardize
          -> Linear(12, 128) + SiLU
          -> Linear(128, 128) + SiLU
          -> Linear(128, 128) + SiLU
                 ├─ Linear(128, 6)                 -> mean
                 └─ Linear(128, 6) -> Softplus + ε -> variance
```

SiLU is smooth and does not saturate for positive inputs. Smooth derivatives may help future linearization, MPC, and trajectory optimization. Use Adam and Gaussian negative log-likelihood on standardized targets. For one example, omitting the additive Gaussian constant:

```text
NLL = 0.5 * sum(log(variance_i) + (target_i - mean_i)^2 / variance_i)
```

Use a strictly positive variance floor `ε` and monitor stability when variance is small. Fit feature and target means and standard deviations only on the training split. Handle zero or near-zero scales explicitly, use the same transformations in training and inference, and save normalization statistics with the checkpoint. Restore physical units before integration or reporting:

```text
mean_physical     = mean_normalized * target_std + target_mean
variance_physical = variance_normalized * target_std²
```

## Propagation and closed-loop integration

```text
XYZ and yaw references
  -> position PID -> PX4-style attitude and rate control
  -> allocation -> effective shaft speeds
  -> learned velocity derivatives + analytical kinematics
  -> explicit Euler integration -> updated state -> controller feedback
```

Evaluate the full coupled derivative at the current state and advance the whole state together:

```text
position_dot = R_body_to_world(attitude) @ v_b
v_b_dot      = model_linear_derivative
attitude_dot = T(roll, pitch) @ ω_b
ω_b_dot      = model_angular_derivative
next_state   = state + dt * concat(position_dot, v_b_dot, attitude_dot, ω_b_dot)
```

Keep rotations, Euler rate conversion, numerical integration, and contact handling analytical. Retain existing control, allocation, and actuator behavior. The learned plant should eventually support the current `dyn(state, motor_speeds, dt) -> next_state` contract. Decide during interface verification how to expose raw angular acceleration for the rate controller while keeping the deterministic baseline selectable. When provided directly, use the prior completed plant evaluation in physical units, transform it to FRD, and apply the existing filter at the scheduled rate update. Do not feed acceleration computed from the current torque command back into that same command.

## Data, validation, and uncertainty

Start with the deterministic model in free flight. The six target derivatives are computed internally as `u_dot, v_dot, w_dot, p_dot, q_dot, r_dot` before Euler integration. The present public callable returns only next state. Prefer labels from those equations at the same state and motor input, prior to any floor clamp. Confirm frame, units, and motor ordering against source before reusing data helpers. A legacy 12-state delta or a rotated inertial accelerometer quantity is a different target.

Cover hover, translational and rotational maneuvers, and transients. Vary body speeds, rates, roll, pitch, and motor combinations. Include sufficiently exciting trajectories beyond steady or nominal closed-loop flight. Split by complete episode or flight so adjacent and overlapping windows cannot leak across train, validation, and test. Inspect coverage and physical consistency. Use fixed seeds where appropriate and record configuration.

For identical inputs in a deterministic free-flight model, ideal conditional variance approaches zero. A variance floor or model fit error may leave nonzero predictions. Aleatoric uncertainty concerns inherent or unobserved variability. Epistemic uncertainty concerns incomplete knowledge or limited training coverage and is not independently or reliably captured by this Gaussian regressor. Future studies can introduce wind, disturbances, parameter randomization, unmodeled aerodynamics, and experimental data. Consider full covariance or other distributions only after evaluating the initial model.

Validate derivatives and use mean-based rollouts first. Independently sampling derivative noise every step can make trajectories dependent on the integration step and ignore temporal correlation. Decide on a stochastic process and test calibration and time-step sensitivity before treating sampled rollouts as physically meaningful.

## Assumptions and Stage 1 questions

| Assumption | Evidence or verification needed |
|---|---|
| Near-level flight | An explicit operating assumption consistent with the controller design. Confirm the expected attitude range, especially for transient data. |
| Rigid body | Confirmed as the baseline formulation with fixed diagonal inertia. Its adequacy for flight data remains an empirical question. |
| Actual RPM available | Legacy loaders expect ESC RPM columns. Confirm actual telemetry availability, units, freshness, alignment and motor order for each dataset. The closed-loop simulator uses a fitted speed estimate. |
| Spatial invariance | Free-flight derivative helpers omit position. The altitude-dependent floor rule and possible real ground effects limit the assumption. |
| Heading invariance | The free-flight body derivative helpers omit yaw. Test the assumption for real wind or heading-dependent disturbances. Yaw remains part of kinematics. |
| Direct derivative labels | All six are computed internally. Confirm an interface for reading them without changing baseline state evolution. |
| Learned plant fits the control loop | The plant callable is already injectable. Verify return shape, timing, frame conversion, floor behavior, and derivative-feedback timing. |
| Diagonal Gaussian sufficient initially | Agreed simplification. Evaluate per-axis calibration and residual cross-axis correlation before extending it. |

Resolve the active rotation-helper mismatch, motor units and permutation, and fixed-vs-elapsed derivative timing before depending on them in a learned rollout. Review remaining legacy import and configuration issues only as part of an authorized stage.

## Provisional development stages

| Stage | Scope |
|---|---|
| 1. Simulation and dynamics interface | Confirm state, coordinate, unit, and motor conventions. Verify deterministic outputs, define labels, and establish the learned interface. |
| 2. Training data generation | Generate representative episodes and extract features and derivative labels. Define data storage and visualization. Verify coverage and physics. |
| 3. Deterministic neural baseline | Implement and train the six-output mean MLP. Evaluate prediction accuracy and establish the baseline. |
| 4. Probabilistic neural network | Add the variance head and Gaussian NLL. Train, evaluate, and investigate variance behavior. |
| 5. Open-loop evaluation | Measure single-step derivative accuracy and multi-step propagation. Compare trajectories and quantify accumulated error. |
| 6. Closed-loop integration | Integrate the learned plant with a selectable deterministic baseline. Measure position and attitude tracking, stability, and control behavior. |
| 7. Probabilistic evaluation | Introduce controlled uncertainty, assess calibration, study stochastic propagation, and compare with deterministic predictions. |
| 8. Experimental validation | Prepare flight data, evaluate sim-to-real generalization, train or fine-tune as appropriate, and compare with the experimentally validated physical baseline. |

## Development workflow

- Implement only the explicitly requested stage or task. After each stage, report changes, tests, results, assumptions, limitations, discrepancies, and outstanding questions. Stop for explicit approval before starting another stage.
- Preserve working functionality and reuse existing simulator infrastructure where appropriate. Keep learned dynamics separate from controller implementations and avoid unnecessary architectural complexity.
- Keep units, frames, conventions, and naming consistent. Make significant training and simulation parameters configurable, use reproducible seeds where appropriate, and add relevant tests and validation plots during implementation.
- Do not silently revise an agreed design choice. Record proposed changes and resolve material discrepancies before implementing dependent work. This roadmap may change with future instructions.
