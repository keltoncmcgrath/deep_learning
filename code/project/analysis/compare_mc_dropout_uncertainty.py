"""Compare experimental and simulation MC Dropout uncertainty in closed loop."""

from pathlib import Path
import sys

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import LogFormatterMathtext, LogLocator
import numpy as np
import torch

# Find the project modules when running this file directly.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(PROJECT_ROOT / "sim"), str(PROJECT_ROOT / "learn")]

from mc_dropout.validation.predict import MCDropoutPredictor
from quad_cloop_model import QuadController
from quad_dynamics_learned import make_dynamics_inputs, make_mc_mean_dynamics


#########################
# Comparison parameters
#########################
EXPERIMENT_CHECKPOINT = "/home/kelton/deep_learning/code/project/learn/checkpoints/mc_dropout/exp_3layer_128nodes_500epochs.pth"
SIMULATION_CHECKPOINT = "/home/kelton/deep_learning/code/project/learn/checkpoints/mc_dropout/sim_3layer_128nodes_500epochs.pth"
TRAJECTORY_PATH = "/home/kelton/deep_learning/code/project/sim/trajectories/circle.txt"
OUTPUT_DIR = "/home/kelton/deep_learning/code/project/analysis/figures/real"
# Initial state: x, y, z, u, v, w, roll, pitch, yaw, p, q, r.
INITIAL_STATE = (0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0.)

MC_SEED = 0
ROLLOUT_MC_SAMPLES = 32       # draws for each nominal mean rollout
DERIVATIVE_MC_SAMPLES = 100  # draws per recorded input for derivative uncertainty
DERIVATIVE_STRIDE = 20       # record every twentieth dynamics call

COMPONENTS = ("aleatoric", "epistemic", "total")
ACCELERATIONS = ("u̇", "v̇", "ẇ", "ṗ (roll)", "q̇ (pitch)", "ṙ (yaw)")
MODELS = ("Experimental", "Simulation-trained")
MODEL_COLORS = ("#216aa6", "#c66624")


class FiniteRollout(QuadController):
    """Stop the rollout after the first non-finite state."""

    stop_reason = None

    def saveData(self):
        if not np.isfinite(self.state).all():
            self.stop_reason = "non-finite"
            self.sim_done = True
        else:
            super().saveData()


def nominal_derivative_uncertainty(checkpoint, trajectory_path):
    """Evaluate derivative uncertainty along a checkpoint's own mean rollout."""
    predictor = MCDropoutPredictor(checkpoint)
    dynamics = make_mc_mean_dynamics(predictor, ROLLOUT_MC_SAMPLES, MC_SEED)
    inputs, times = [], []
    elapsed = 0.
    calls = 0

    def record_step(state, speeds, dt):
        nonlocal calls, elapsed
        if calls:
            elapsed += dt
        if calls % DERIVATIVE_STRIDE == 0:
            inputs.append(make_dynamics_inputs(state, speeds))
            times.append(elapsed)
        calls += 1
        return dynamics(state, speeds, dt)

    with torch.random.fork_rng(devices=[]):
        rollout = FiniteRollout(record_step, INITIAL_STATE, traj_path=trajectory_path,
                                render=False, plot=False)
        torch.manual_seed(MC_SEED)
        prediction = predictor.predict(np.asarray(inputs), num_samples=DERIVATIVE_MC_SAMPLES,
                                       batch_size=128)
    return np.asarray(times), prediction, rollout.stop_reason


def common_acceleration_deviations(histories):
    """Match rollout times and stack standard deviations by model and component."""
    length = min(len(times) for times, _, _ in histories)
    time = histories[0][0][:length]
    if any(not np.array_equal(times[:length], time) for times, _, _ in histories):
        raise RuntimeError("Acceleration uncertainty histories do not share the same time grid.")
    variances = np.stack([
        np.stack([prediction[f"{name}_variance"][:length] for name in COMPONENTS])
        for _, prediction, _ in histories
    ])
    invalid = ~np.isfinite(variances).all(axis=(0, 1, 3))
    if invalid.any():
        length = np.flatnonzero(invalid)[0]
    if length < 2:
        raise RuntimeError("The rollouts share fewer than two finite acceleration samples.")
    truncated = invalid.any() or any(stop is not None for _, _, stop in histories)
    return time[:length], np.sqrt(variances[:, :, :length]), truncated


def plot_acceleration_boxes(deviations, trajectory_path):
    """Summarize acceleration uncertainty in a 16:9 presentation figure."""
    ink, muted, grid = "#102b43", "#506679", "#dce6ed"
    component_colors = ("#2169a6", "#ba561f", "#713e8a")
    fills = ("#89b7dc", "#f0ae83", "#bea0d5")
    use_log = np.all(deviations > 0)
    trajectory = "Default steps"
    if trajectory_path is not None:
        trajectory = Path(trajectory_path).stem.replace("_", " ").capitalize()

    style = {
        "font.family": "DejaVu Sans", "font.size": 12, "text.color": ink,
        "axes.labelcolor": ink, "axes.edgecolor": "#a0b1bf", "xtick.color": muted,
        "ytick.color": muted, "figure.facecolor": "white", "axes.facecolor": "white",
    }
    with plt.rc_context(style):
        fig, axes = plt.subplots(2, 3, figsize=(16, 9), sharey="row")
        fig.subplots_adjust(left=0.105, right=0.955, top=0.715, bottom=0.09, wspace=0.21, hspace=0.57)
        fig.text(0.065, 0.954, "Predicted acceleration uncertainty", fontsize=33, weight="bold", va="top")
        fig.text(0.065, 0.892, f"MC Dropout checkpoints  ·  {trajectory}  ·  Closed-loop rollouts",
                 fontsize=15, color=muted, va="top")
        handles = [
            Patch(facecolor=fill, edgecolor=color, label=component.capitalize(), linewidth=1.3)
            for fill, color, component in zip(fills, component_colors, COMPONENTS)
        ]
        fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.06, 0.849),
                   frameon=False, ncol=len(COMPONENTS), fontsize=16, handlelength=1.4, columnspacing=2.2)

        centers = np.arange(len(MODELS))
        titles = ("Forward · u̇", "Sideways · v̇", "Vertical · ẇ", "Roll · ṗ", "Pitch · q̇", "Yaw · ṙ")
        for i, (ax, title) in enumerate(zip(axes.flat, titles)):
            for component, (color, fill, offset) in enumerate(zip(component_colors, fills, (-0.23, 0., 0.23))):
                values = deviations[:, component, :, i].T
                ax.boxplot(values, positions=centers + offset, widths=0.19,
                           whis=(5, 95), showfliers=False, patch_artist=True, manage_ticks=False,
                           boxprops={"facecolor": fill, "edgecolor": color, "linewidth": 1.45},
                           medianprops={"color": ink, "linewidth": 1.6},
                           whiskerprops={"color": color, "linewidth": 1.3},
                           capprops={"color": color, "linewidth": 1.3})
            ax.set_title(title, loc="left", fontsize=17, weight="bold", pad=8)
            ax.set_xticks(centers, ("Experimental Data", "Simulated Data"))
            ax.set_xlim(-0.47, 1.47)
            if use_log:
                ax.set_yscale("log")
                ax.yaxis.set_major_locator(LogLocator(base=10, numticks=6))
                ax.yaxis.set_major_formatter(LogFormatterMathtext(base=10))
            else:
                ax.set_ylim(bottom=0)
            ax.tick_params(labelsize=14, length=3, width=0.65, pad=4)
            ax.spines[["top", "right"]].set_visible(False)
            ax.grid(axis="y", which="major", color=grid, linewidth=0.85)
            ax.set_axisbelow(True)

        for ax, group, units in (
            (axes[0, 0], "Translational accelerations", "m/s²"),
            (axes[1, 0], "Rotational accelerations", "rad/s²"),
        ):
            fig.text(0.065, ax.get_position().y1 + 0.064, group, fontsize=18, weight="bold", va="center")
            ax.set_ylabel(f"Std. dev. ({units})", fontsize=15, labelpad=9)
    return fig


def plot_derivative_uncertainty(time, deviations, truncated):
    """Plot the derivative standard deviations along each model's nominal trajectory."""
    fig, axes = plt.subplots(3, 2, figsize=(14, 8), layout="constrained", sharex=True)
    fig.get_layout_engine().set(rect=(0, 0, 1, 0.875))
    fig.text(0.5, 0.981, "MC Dropout derivative uncertainty along each nominal rollout",
             ha="center", va="top", fontsize=17)
    styles = ("-", "--", ":")
    for i, (ax, name) in enumerate(zip(axes.T.flat, ACCELERATIONS)):
        for values, color in zip(deviations, MODEL_COLORS):
            for deviation, style in zip(values[:, :, i], styles):
                ax.plot(time, deviation, linestyle=style, color=color)
        ax.set_title(name, fontsize=14.5)
        ax.set_ylabel("Std. dev. (m/s²)" if i < 3 else "Std. dev. (rad/s²)", fontsize=13)
        ax.tick_params(labelsize=11.5)
        ax.grid(alpha=0.25)
    handles = [Line2D([], [], color=color, label=label) for color, label in zip(MODEL_COLORS, MODELS)]
    handles += [Line2D([], [], linestyle=style, color="0.25", label=label.capitalize())
                for style, label in zip(styles, COMPONENTS)]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.948),
               ncol=5, frameon=False, fontsize=13.5)
    for ax in axes[-1]:
        ax.set_xlabel("Time (s)", fontsize=13)
    if truncated:
        fig.supxlabel(f"Common recorded window through {time[-1]:.2f} s", fontsize=10)
    return fig


def main() -> None:
    checkpoints = (Path(EXPERIMENT_CHECKPOINT), Path(SIMULATION_CHECKPOINT))
    paths = checkpoints if TRAJECTORY_PATH is None else checkpoints + (Path(TRAJECTORY_PATH),)
    for path in paths:
        if not path.is_file():
            raise SystemExit(f"File not found: {path}")
    if min(ROLLOUT_MC_SAMPLES, DERIVATIVE_MC_SAMPLES) < 2 or DERIVATIVE_STRIDE < 1:
        raise ValueError("MC sample counts must be at least two and the derivative stride must be positive.")

    torch.set_num_threads(1)
    histories = []
    for label, checkpoint in zip(MODELS, checkpoints):
        print(f"Running {label} nominal rollout: {checkpoint}")
        histories.append(nominal_derivative_uncertainty(checkpoint, TRAJECTORY_PATH))
    time, deviations, truncated = common_acceleration_deviations(histories)
    derivatives = plot_derivative_uncertainty(time, deviations, truncated)
    boxes = plot_acceleration_boxes(deviations, TRAJECTORY_PATH)

    if OUTPUT_DIR is not None:
        output = Path(OUTPUT_DIR)
        output.mkdir(parents=True, exist_ok=True)
        derivatives.savefig(output / "mc_dropout_derivative_uncertainty.png", dpi=170)
        boxes.savefig(output / "mc_dropout_acceleration_uncertainty_boxplots.png", dpi=200)
        print(f"Saved figures to {output}")
    plt.show()


if __name__ == "__main__":
    main()
