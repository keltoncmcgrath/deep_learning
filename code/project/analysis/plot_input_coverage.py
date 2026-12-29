"""Compare flight data with inputs from a fresh closed-loop MLP run."""

from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np


######################
# Analysis parameters
######################
CHECKPOINT = "/home/kelton/deep_learning/code/project/learn/checkpoints/mlp/sim_3layer_128nodes_500epochs.pth"
TRAJECTORY = "/home/kelton/deep_learning/code/project/sim/trajectories/circle.txt"
OUTPUT_DIR = "/home/kelton/deep_learning/code/project/analysis/figures/sim"
FLIGHT_FILES = (
    # "/home/kelton/deep_learning/code/project/learn/data/experiment/processed/raptor04_flight_2026-12-03.npz",
    # "/home/kelton/deep_learning/code/project/learn/data/experiment/processed/raptor04_flight2_2026-12-04.npz",
    # "/home/kelton/deep_learning/code/project/learn/data/experiment/processed/raptor04_flight4_2026-12-04.npz",
    # "/home/kelton/deep_learning/code/project/learn/data/experiment/processed/raptor04_flight5_2026-12-07.npz",#not used
    # "/home/kelton/deep_learning/code/project/learn/data/experiment/processed/raptor04_flight6_2026-12-07.npz",#not used
    # "/home/kelton/deep_learning/code/project/learn/data/experiment/processed/raptor04_flight8_2026-12-08.npz",#not used
    "/home/kelton/deep_learning/code/project/learn/data/sim/training_data_noisy.npz",
)

# Initial state: x, y, z, u, v, w, roll, pitch, yaw, p, q, r.
INITIAL_STATE = (0, 0, 0.05115, 0, 0, 0, 0, 0, 0, 0, 0, 0)
STEP_YAW_TIME_S = 30.0
SIM_SAMPLE_RATE_HZ = 100
FILTER_NEAR_HOVER = False         # Apply the same filter to flight and simulator inputs.
MAX_BODY_SPEED = 0.30            # m/s
MAX_TILT_DEG = 5.0
HOVER_MOTOR_SPEED = 734.0         # rad/s
MOTOR_SPEED_TOLERANCE = 75.0      # rad/s

# The flight and simulator samples use the same bins in each panel.
MOTOR_DIFFERENTIAL_BIN = 5.0      # equivalent rad/s
ANGULAR_RATE_BIN = 0.15           # rad/s
TILT_BIN = 0.25                  # degrees
BODY_VELOCITY_BIN = 0.015         # m/s
MEAN_MOTOR_SPEED_BIN_RPM = 100.0


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "sim"))
from quad_cloop_model import QuadController
from quad_dynamics_deterministic import K, b, l, torque_pitch, torque_roll, torque_yaw
from quad_dynamics_learned import LearnedQuadDynamics, make_dynamics_inputs

INPUT_NAMES = ("u", "v", "w", "p", "q", "r", "roll", "pitch", "motor_0", "motor_1", "motor_2", "motor_3")
MOTOR_ORDER = ("front_right", "rear_left", "front_left", "rear_right")


class CoverageController(QuadController):
    def simulate_control(self) -> None:
        """Capture the actual pre-step inputs passed to the learned plant."""
        dynamics = self.dynamics
        self.input_times = []
        self.input_rows = []

        def record_step(state, motor_speeds, dt):
            self.input_times.append(self.t)
            self.input_rows.append(make_dynamics_inputs(state, motor_speeds))
            return dynamics(state, motor_speeds, dt)

        self.dynamics = record_step
        try:
            super().simulate_control()
        finally:
            self.dynamics = dynamics


def select_inputs(inputs):
    """Keep finite inputs and optionally restrict them to near hover."""
    inputs = inputs[np.isfinite(inputs).all(axis=1)]
    if not FILTER_NEAR_HOVER:
        return inputs

    speed = np.linalg.norm(inputs[:, :3], axis=1)
    tilt = np.max(np.abs(np.rad2deg(inputs[:, 6:8])), axis=1)
    mean_motor_speed = np.mean(inputs[:, 8:], axis=1)
    return inputs[
        (speed < MAX_BODY_SPEED)
        & (tilt < MAX_TILT_DEG)
        & (np.abs(mean_motor_speed - HOVER_MOTOR_SPEED) < MOTOR_SPEED_TOLERANCE)
    ]


def load_flight_inputs(paths):
    """Load compatible NPZ files containing unsquared motor speeds in rad/s."""
    if not paths:
        raise ValueError("Provide at least one NPZ in FLIGHT_FILES.")

    flights = []
    for path in paths:
        with np.load(path) as data:
            inputs = data["inputs"]
            if inputs.ndim != 2 or inputs.shape[1] != len(INPUT_NAMES):
                raise ValueError(f"{path}: expected 12 input columns.")
            if "input_names" in data and tuple(data["input_names"]) != INPUT_NAMES:
                raise ValueError(f"{path}: input names do not match the MLP feature order.")
            if "motor_order" in data and tuple(data["motor_order"]) != MOTOR_ORDER:
                raise ValueError(f"{path}: motor order does not match the simulator.")
            if "input_units" in data and tuple(data["input_units"][-4:]) != ("rad/s",) * 4:
                raise ValueError(f"{path}: expected motor speeds in rad/s.")
        flights.append(select_inputs(inputs))
    return np.concatenate(flights)


def simulate_inputs():
    """Sample the last actual plant input at or before each analysis tick."""
    controller = CoverageController(
        LearnedQuadDynamics(CHECKPOINT), INITIAL_STATE, traj_path=TRAJECTORY,
        render=False, plot=False,
    )
    end_time = STEP_YAW_TIME_S if TRAJECTORY is None else controller.t_traj[-1]
    # Put both clocks on the same precision before comparing nominally equal times.
    sample_times = np.round(np.arange(0.0, end_time, 1.0 / SIM_SAMPLE_RATE_HZ), 9)
    call_times = np.round(controller.input_times, 9)
    indices = np.searchsorted(call_times, sample_times, side="right") - 1
    inputs = select_inputs(np.asarray(controller.input_rows)[indices])
    if not len(inputs):
        raise ValueError("No simulator inputs met the sample selection criteria for this run.")
    if not FILTER_NEAR_HOVER and len(inputs) < len(sample_times):
        print(f"Included {len(inputs):,} of {len(sample_times):,} simulator samples. "
              "The remaining inputs were non-finite.")
    return inputs


def projection_values(inputs):
    """Build the six two-variable views in simulator FLU conventions."""
    u, v, w, p, q, r, roll, pitch, motor_0, motor_1, motor_2, motor_3 = inputs.T
    motors = (motor_0, motor_2, motor_1, motor_3)  # allocator order to plant order
    scale = 8 * HOVER_MOTOR_SPEED
    mean_motor_rpm = inputs[:, 8:].mean(axis=1) * (60 / (2 * np.pi))
    return (
        (torque_roll(*motors) / (K * l * scale), p),
        (torque_pitch(*motors) / (K * l * scale), q),
        (torque_yaw(*motors) / (b * scale), r),
        (np.rad2deg(roll), v),
        (np.rad2deg(pitch), u),
        (mean_motor_rpm, w),
    )


def bin_edges(values, width, center_zero=False):
    """Build aligned edges that cover both datasets and the simulator."""
    origin = -width / 2 if center_zero else 0
    first = int(np.floor((values.min() - origin) / width))
    last = int(np.floor((values.max() - origin) / width)) + 1
    edges = origin + width * np.arange(first, last + 1)
    if edges[-1] < values.max():
        edges = np.append(edges, edges[-1] + width)
    if edges[0] > values.min():
        edges = np.insert(edges, 0, edges[0] - width)
    return edges


def fade_simulator_overlay(rgba, _dpi):
    """Fade the composited dots so dense overlaps still show the bins below."""
    rgba[:, :, 3] *= 0.80
    return rgba, 0, 0


def plot_coverage(labels, bins, datasets, reference, flight_count):
    """Plot rotational and translational coverage on a shared color scale."""
    empty_color = "#eef2f6"
    sim_color = "#c55200"
    rows = []
    for (flight, sim), (x_width, y_width, center_zero) in zip(datasets, bins):
        # With hover filtering off, unstable runs can produce extreme values.
        # Use flight-data limits and count inputs beyond them as uncovered.
        if FILTER_NEAR_HOVER:
            x_values, y_values = (np.concatenate(values) for values in zip(flight, sim))
        else:
            x_values, y_values = flight
        edges = (bin_edges(x_values, x_width, center_zero),
                 bin_edges(y_values, y_width, center_zero))
        flight_counts, sim_counts = (
            np.histogram2d(*points, bins=edges)[0] for points in (flight, sim)
        )
        rows.append((edges, flight_counts, sim, sim_counts))

    largest_bin = max(counts.max() for _, counts, _, _ in rows)
    norm = LogNorm(vmin=1, vmax=max(2, largest_bin))
    fig = plt.figure(figsize=(16, 9))
    grid = fig.add_gridspec(2, 4, width_ratios=(1, 1, 1, 0.045), left=0.08, right=0.925,
                            top=0.75, bottom=0.085, wspace=0.36, hspace=0.69)
    title = "Near-hover input coverage" if FILTER_NEAR_HOVER else "Input coverage"
    fig.text(0.08, 0.963, title, fontsize=24, weight="bold", va="top")
    fig.text(0.08, 0.91, f"{reference}   |   MLP: {Path(CHECKPOINT).stem}", fontsize=12.5)
    sample_label = "near-hover" if FILTER_NEAR_HOVER else "finite"
    fig.text(0.08, 0.884, f"{flight_count:,} {sample_label} samples from {len(FLIGHT_FILES)} flight files",
             fontsize=12.5)
    handles = (
        Line2D([], [], color=sim_color, marker="o", linestyle="none", label="NN input"),
        Patch(facecolor="#4d89b8", label="Training samples (darker = more)"),
        Patch(facecolor=empty_color, edgecolor="#aeb9c6", label="No training samples"),
    )
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.076, 0.871),
               frameon=False, ncol=len(handles), fontsize=13)

    for index, ((xlabel, ylabel), (edges, counts, sim, sim_counts)) in enumerate(zip(labels, rows)):
        row, col = divmod(index, 3)
        ax = fig.add_subplot(grid[row, col])
        if col == 0:
            bounds = ax.get_position()
            heading = ("Rotational coverage", "Translational coverage")[row]
            fig.text(bounds.x0, bounds.y1 + 0.055, heading, fontsize=16, weight="bold")
        ax.set_facecolor(empty_color)
        mesh = ax.pcolormesh(*edges, np.ma.masked_equal(counts.T, 0), cmap="Blues", norm=norm)
        ax.axhline(0, color="#aeb9c6", linewidth=0.7, zorder=1)
        x, y = sim
        x_min, x_max = edges[0][0], edges[0][-1]
        y_min, y_max = edges[1][0], edges[1][-1]
        within = (x_min <= x) & (x <= x_max) & (y_min <= y) & (y <= y_max)
        ax.scatter(x[within], y[within], s=5, color=sim_color, alpha=0.65, linewidths=0,
                   agg_filter=fade_simulator_overlay, zorder=2)
        ax.set(xlim=(x_min, x_max), ylim=(y_min, y_max))
        ax.set_xlabel(xlabel, fontsize=12.5)
        ax.set_ylabel(ylabel, fontsize=12.5)
        ax.tick_params(labelsize=11.5)
        ax.spines[["right", "top"]].set_visible(False)
        covered = int(sim_counts[counts > 0].sum())
        total = len(sim[0])
        percentage = rf"$\mathbf{{({100 * covered / total:.1f}\%)}}$"
        ax.set_title(f"{covered:,} / {total:,} NN inputs covered {percentage}",
                     fontsize=12.5, weight="normal", pad=8)

    cbar = fig.colorbar(mesh, cax=fig.add_subplot(grid[:, 3]))
    cbar.set_label("Training samples per bin (log scale)", fontsize=13)
    cbar.ax.tick_params(labelsize=11.5)
    output_path = Path(OUTPUT_DIR) / "input_coverage.png"
    fig.savefig(output_path, dpi=200)
    plt.close(fig)
    print(f"Saved {output_path}")


def main() -> None:
    flights = load_flight_inputs(FLIGHT_FILES)
    if not FILTER_NEAR_HOVER and not len(flights):
        raise ValueError("The selected flight files contain no finite inputs.")
    sim = simulate_inputs()
    views = list(zip(projection_values(flights), projection_values(sim)))
    reference = "Default step sequence before the yaw command" if TRAJECTORY is None else Path(TRAJECTORY).name
    reference = f"{reference} at {SIM_SAMPLE_RATE_HZ:g} Hz"
    Path(OUTPUT_DIR).mkdir(parents=True, exist_ok=True)

    angular_labels = tuple(
        (f"{axis} motor differential (equivalent rad/s)", f"Body {axis.lower()} rate {rate} (rad/s)")
        for axis, rate in (("Roll", "p"), ("Pitch", "q"), ("Yaw", "r"))
    )
    # FLU body velocity is positive forward (u), left (v), and up (w).
    translation_labels = (
        ("Roll angle (°)", "Sideways body velocity v (m/s)"),
        ("Pitch angle (°)", "Forward body velocity u (m/s)"),
        ("Mean motor speed (RPM)", "Vertical body velocity w (m/s)"),
    )
    bins = (
        [(MOTOR_DIFFERENTIAL_BIN, ANGULAR_RATE_BIN, True)] * 3
        + [(TILT_BIN, BODY_VELOCITY_BIN, False)] * 2
        + [(MEAN_MOTOR_SPEED_BIN_RPM, BODY_VELOCITY_BIN, False)]
    )
    plot_coverage(angular_labels + translation_labels, bins, views, reference, len(flights))


if __name__ == "__main__":
    main()
