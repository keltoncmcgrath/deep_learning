"""Compare one learned quadcopter checkpoint with the deterministic simulator."""

from pathlib import Path
import sys

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FormatStrFormatter, MaxNLocator
import numpy as np
import torch

# Find the project modules when running this file directly.
project_root = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(project_root / "sim"), str(project_root / "learn")]

from mc_dropout.validation.predict import MCDropoutPredictor
from quad_cloop_model import QuadController
from quad_dynamics_deterministic import DeterministicQuadDynamics
from quad_dynamics_learned import LearnedQuadDynamics, make_mc_mean_dynamics


#########################
# Comparison parameters
#########################
CHECKPOINT = "/home/kelton/deep_learning/code/project/learn/checkpoints/mlp/exp_3layer_128nodes_500epochs.pth"
TRAJECTORY_PATH = "/home/kelton/deep_learning/code/project/sim/trajectories/circle.txt"
OUTPUT_PATH = "/home/kelton/deep_learning/code/project/analysis/figures/real/closed_loop_tracking.png"

# Initial state: x, y, z, u, v, w, roll, pitch, yaw, p, q, r.
INITIAL_STATE = (0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0.)
ROLLOUT_MC_SAMPLES = 32
MC_SEED = 0
TORCH_THREADS = 1


def load_learned_dynamics(checkpoint_path):
    """Choose the rollout function using the checkpoint's saved model type."""
    model_type = torch.load(checkpoint_path, map_location="cpu", weights_only=True).get("model_type")
    if model_type == "gaussian":
        return LearnedQuadDynamics(checkpoint_path), "Gaussian MLP"
    if model_type == "mc_dropout":
        predictor = MCDropoutPredictor(checkpoint_path)
        dynamics = make_mc_mean_dynamics(predictor, ROLLOUT_MC_SAMPLES, MC_SEED)
        return dynamics, "MC Dropout"
    raise ValueError(f"Unsupported model type {model_type!r} in {checkpoint_path}")


def pose_rmse(deterministic_run, learned_run):
    """Return full-run pose RMSE in centimeters and degrees."""
    names = ("x", "y", "z", "roll", "pitch", "yaw")
    deterministic, learned = (
        np.column_stack([getattr(run, f"{name}_data") for name in names])
        for run in (deterministic_run, learned_run)
    )
    if deterministic.shape != learned.shape or deterministic_run.delta_t != learned_run.delta_t:
        raise RuntimeError("The two rollouts do not share the same time grid")
    valid = (np.isfinite(deterministic) & np.isfinite(learned)).all(axis=0)
    difference = np.zeros_like(learned)
    np.subtract(learned, deterministic, out=difference, where=valid)
    difference[:, :3] *= 100
    angles = difference[:, 3:]
    difference[:, 3:] = np.rad2deg((angles + np.pi) % (2 * np.pi) - np.pi)
    rmse = np.sqrt(np.mean(difference**2, axis=0))
    rmse[~valid] = np.nan
    return rmse


def format_rmse(value, units):
    return f"{value:.3g}{units}" if np.isfinite(value) else "N/A"


def plot_comparison(deterministic_run, learned_run, label, trajectory_path):
    """Create a slide-sized trajectory and attitude comparison."""
    rmse = pose_rmse(deterministic_run, learned_run)
    time = np.arange(len(learned_run.x_data)) * learned_run.delta_t
    desired = np.column_stack((learned_run.x_des_data, learned_run.y_des_data,
                               learned_run.z_des_data))[1:]
    runs = (learned_run, deterministic_run)
    # Draw the desired curve last and above both responses.
    learned_style = dict(color="#1261a5", linewidth=2.4, alpha=0.9, zorder=3)
    deterministic_style = dict(color="#bd4e17", linestyle=(0, (6, 4)), linewidth=2.0,
                                alpha=0.9, zorder=4)
    desired_style = dict(color="#20242b", linestyle=(0, (1.3, 2.7)), linewidth=2.2, zorder=5)
    response_styles = (learned_style, deterministic_style)
    ink, muted = "#102b43", "#536779"
    style = {
        "font.family": "DejaVu Sans", "font.size": 12, "text.color": ink,
        "axes.labelcolor": ink, "axes.edgecolor": "#9cabb9",
        "xtick.color": muted, "ytick.color": muted,
        "figure.facecolor": "white", "axes.facecolor": "white",
    }
    trajectory_name = "Default step sequence"
    if trajectory_path is not None:
        trajectory_name = Path(trajectory_path).stem.replace("_", " ").capitalize() + " trajectory"

    with plt.rc_context(style):
        fig = plt.figure(figsize=(16, 9))
        fig.text(0.06, 0.955, "Closed-loop tracking", fontsize=33, weight="bold", va="top")
        fig.text(0.06, 0.888, f"{label} vs. deterministic dynamics  ·  {trajectory_name}",
                 fontsize=15, color=muted, va="top")
        legend = [
            Line2D([], [], label="Desired", **desired_style),
            Line2D([], [], label="Deterministic", **deterministic_style),
            Line2D([], [], label=label, **learned_style),
        ]
        fig.legend(handles=legend, loc="upper left", bbox_to_anchor=(0.056, 0.84),
                   ncol=3, frameon=False, fontsize=15.5, handlelength=2.65, columnspacing=2)
        fig.text(0.955, 0.815, "RMSE compares deterministic and learned dynamics.",
                 fontsize=14, color=muted, ha="right", va="center")

        path = fig.add_axes((0.052, 0.135, 0.457, 0.635), projection="3d", computed_zorder=False)
        path.view_init(elev=28, azim=-56)
        for run, line_style in zip(runs, response_styles):
            path.plot(run.x_data, run.y_data, run.z_data, **line_style)
        path.plot(*desired.T, **desired_style)
        path.set_aspect("equal", adjustable="box")
        path.set_box_aspect(path.get_box_aspect(), zoom=0.97)
        path.set_xlabel("X (m)", fontsize=15, labelpad=15)
        path.set_ylabel("Y (m)", fontsize=15, labelpad=12)
        path.set_zlabel("Z (m)", fontsize=15, labelpad=8)
        for axis in (path.xaxis, path.yaxis, path.zaxis):
            axis.set_major_locator(MaxNLocator(nbins=5))
            axis.set_pane_color((0.95, 0.97, 0.99, 0.76))
        path.tick_params(labelsize=12, pad=1)
        fig.text(0.06, 0.746, "3D trajectory", fontsize=18, weight="bold", va="top")
        fig.text(0.06, 0.106, "Position RMSE", fontsize=13, weight="bold", color=muted, va="center")
        for x, name, value in zip((0.06, 0.205, 0.35), "XYZ", rmse[:3]):
            fig.text(x, 0.062, f"{name}  {format_rmse(value, ' cm')}",
                     fontsize=21, weight="bold", va="center")

        attitude = fig.add_gridspec(3, 1, left=0.57, right=0.955, bottom=0.117, top=0.710, hspace=0.65)
        for i, (name, error) in enumerate(zip(("roll", "pitch", "yaw"), rmse[3:])):
            ax = fig.add_subplot(attitude[i, 0])
            for run, line_style in zip(runs, response_styles):
                ax.plot(time, np.rad2deg(getattr(run, f"{name}_data")), **line_style)
            command = getattr(learned_run, f"{name}_des_data")
            ax.plot(time[1:], np.rad2deg(command[1:]), **desired_style)
            ax.set_title(f"{name.capitalize()} (°)", loc="left", fontsize=18, weight="bold", pad=10)
            ax.set_title(f"RMSE  {format_rmse(error, '°')}", loc="right", fontsize=16,
                         weight="semibold", pad=10)
            ax.set_xlim(0, time[-1])
            ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
            ax.yaxis.set_major_formatter(FormatStrFormatter("%.3g"))
            ax.tick_params(labelsize=13, labelbottom=(name == "yaw"), length=3, width=0.7)
            ax.grid(alpha=0.83, color="#d9e2ec", linewidth=0.7)
            ax.spines[["top", "right"]].set_visible(False)
            if name == "yaw":
                ax.set_xlabel("Time (s)", fontsize=14.5)
    return fig


def main() -> None:
    checkpoint_path = Path(CHECKPOINT)
    if not checkpoint_path.is_file():
        raise SystemExit(f"Checkpoint not found: {checkpoint_path}")
    if TRAJECTORY_PATH is not None and not Path(TRAJECTORY_PATH).is_file():
        raise SystemExit(f"Trajectory file not found: {TRAJECTORY_PATH}")

    ######################
    # Closed-loop runs
    ######################
    torch.set_num_threads(TORCH_THREADS)
    learned, label = load_learned_dynamics(checkpoint_path)
    options = {"traj_path": TRAJECTORY_PATH, "render": False, "plot": False}
    print("Running deterministic dynamics")
    deterministic_run = QuadController(DeterministicQuadDynamics, INITIAL_STATE, **options)
    print(f"Running {label}")
    with torch.random.fork_rng(devices=[]):
        learned_run = QuadController(learned, INITIAL_STATE, **options)

    ######################
    # Trajectory and attitude
    ######################
    fig = plot_comparison(deterministic_run, learned_run, label, TRAJECTORY_PATH)

    if OUTPUT_PATH is not None:
        output = Path(OUTPUT_PATH)
        output.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output, dpi=200)
        print(f"Saved {output}")
    plt.show()


if __name__ == "__main__":
    main()
