import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from quad_cloop_model import QuadController
from quad_dynamics_deterministic import DeterministicQuadDynamics
from quad_dynamics_learned import LearnedQuadDynamics


########################
# Validation parameters
########################
# initial conditions: x, y, z, u, v, w, roll, pitch, yaw, p, q, r
INITIAL_STATE = (0, 0, 0.05115, 0, 0, 0, 0, 0, 0, 0, 0, 0)
CHECKPOINT = "/home/kelton/deep_learning/code/project/learn/mlp/training/sim_3layer_128nodes.pth"
STATE_GROUPS = (
    ("World position", ("x", "y", "z"), "m"),
    ("Body velocity", ("u", "v", "w"), "m/s"),
    ("Attitude", ("roll", "pitch", "yaw"), "rad"),
    ("Body angular rate", ("p", "q", "r"), "rad/s"),
)


def state_errors(deterministic, learned):
    """
    Subtract the deterministic history and wrap Euler-angle errors to [-pi, pi).
    """
    errors = learned - deterministic
    errors[:, 6:9] = (errors[:, 6:9] + np.pi) % (2 * np.pi) - np.pi
    return errors


def plot_comparison(time, deterministic, learned):
    """
    Plot the state histories and their differences in four groups.
    """
    errors = state_errors(deterministic, learned)
    for group, (title, names, units) in enumerate(STATE_GROUPS):
        fig, axes = plt.subplots(3, 2, sharex=True, figsize=(11, 7), layout="constrained")
        fig.suptitle(f"{title} — closed-loop comparison")
        axes[0, 0].set_title("State histories")
        axes[0, 1].set_title("Learned − deterministic" + (" (wrapped)" if group == 2 else ""))
        for row, name in enumerate(names):
            col = 3 * group + row
            overlay, error = axes[row]
            overlay.plot(time, deterministic[:, col], label="Deterministic")
            overlay.plot(time, learned[:, col], "--", label="Learned")
            overlay.set_ylabel(f"{name} [{units}]")
            error.axhline(0, color="0.65", linewidth=0.8)
            error.plot(time, errors[:, col], color="tab:red")
            error.set_ylabel(f"Δ{name} [{units}]")
            overlay.grid(alpha=0.25)
            error.grid(alpha=0.25)
        axes[0, 0].legend()
        for ax in axes[-1]:
            ax.set_xlabel("Time [s]")


def main() -> None:
    # an omitted trajectory uses the controller's built-in step sequence
    parser = argparse.ArgumentParser(description="Compare learned and deterministic closed-loop dynamics")
    parser.add_argument("--trajectory", type=Path, help="reference file with time, XYZ, and optional yaw")
    args = parser.parse_args()
    if args.trajectory is not None and not args.trajectory.is_file():
        parser.error(f"trajectory file not found: {args.trajectory}")

    ############################
    # Run independent controllers
    ############################
    options = {"traj_path": args.trajectory, "render": False, "plot": False}
    print("Running deterministic dynamics")
    deterministic_run = QuadController(DeterministicQuadDynamics, INITIAL_STATE, **options)
    print("Running learned dynamics")
    learned_run = QuadController(LearnedQuadDynamics(Path(CHECKPOINT)), INITIAL_STATE, **options)

    ######################
    # Compare saved states
    ######################
    names = [name for _, group_names, _ in STATE_GROUPS for name in group_names]
    deterministic = np.column_stack([getattr(deterministic_run, f"{name}_data") for name in names])
    learned = np.column_stack([getattr(learned_run, f"{name}_data") for name in names])
    if deterministic.shape != learned.shape or deterministic_run.delta_t != learned_run.delta_t:
        raise RuntimeError("The closed-loop runs were logged on different time grids")
    # histories start with the initial state, then log once per base time step
    time = np.arange(len(deterministic)) * deterministic_run.delta_t
    plot_comparison(time, deterministic, learned)
    plt.show()


if __name__ == "__main__":
    main()
