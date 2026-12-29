"""Sample free-flight inputs uniformly and add noise to derivative labels.

Each .npz row pairs a raw 12-column input with a six-column derivative target
and a regime label. Bounds and column metadata are stored alongside the data.
Motor speeds are stored in rad/s in allocator order. Square them before
standardizing model inputs, and fit normalization on the training split.
"""

import argparse
from pathlib import Path

import numpy as np

from quad_dynamics_deterministic import K, g, m, velocity_derivatives


######################
# Dataset parameters
######################
# output file path (relative to the working directory unless absolute)
OUTPUT_PATH = "/home/kelton/deep_learning/code/project/learn/data/sim/training_data_noisy.npz"
# total sample count (even so the regimes have equal counts)
NUM_SAMPLES = 100000
# random seed for sampling and shuffling
SEED = 0
# measurement noise standard deviations in target order (set to zero for clean data)
NOISE_STD = (0.10, 0.10, 0.10, 0.20, 0.20, 0.20)  # [m/s^2] x3, [rad/s^2] x3
# broad flight envelope, with (min, max) bounds per input group
BROAD_BOUNDS = {
    "uv": (-3.0, 3.0),                # body u and v [m/s]
    "w": (-2.0, 2.0),                 # body w [m/s]
    "rates": (-2.0, 2.0),             # body p, q, r [rad/s]
    "tilt-deg": (-30.0, 30.0),        # roll and pitch [deg]
    "motor-fraction": (0.50, 1.50),   # each motor [fraction of hover speed]
}
# near-hover envelope, in the same units
HOVER_BOUNDS = {
    "uv": (-0.3, 0.3),
    "w": (-0.2, 0.2),
    "rates": (-0.2, 0.2),
    "tilt-deg": (-5.0, 5.0),
    "motor-fraction": (0.95, 1.05),
}


##################
# Dataset columns
##################
REGIMES = ("broad", "near_hover")
INPUT_NAMES = (
    "u", "v", "w", "p", "q", "r", "roll", "pitch",
    "motor_0", "motor_1", "motor_2", "motor_3",
)
INPUT_UNITS = ("m/s",) * 3 + ("rad/s",) * 3 + ("rad",) * 2 + ("rad/s",) * 4
TARGET_NAMES = ("u_dot", "v_dot", "w_dot", "p_dot", "q_dot", "r_dot")
TARGET_UNITS = ("m/s^2",) * 3 + ("rad/s^2",) * 3
MOTOR_ORDER = ("front_right", "rear_left", "front_left", "rear_right")
HOVER_SPEED = np.sqrt(m * g / (4 * K))

# Each group's min and max apply independently to each column in that group.
BOUND_GROUPS = (
    ("uv", 2, "u and v in m/s"),
    ("w", 1, "w in m/s"),
    ("rates", 3, "p, q and r in rad/s"),
    ("tilt-deg", 2, "roll and pitch in degrees"),
    ("motor-fraction", 4, "each motor speed as a fraction of hover"),
)


def parse_args(output_path, num_samples, seed, broad_bounds, hover_bounds):
    """
    Read optional command-line overrides and validate the dataset settings.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, default=output_path,
        help="new .npz file (default: %(default)s)",
    )
    parser.add_argument(
        "--samples", type=int, default=num_samples,
        help="total sample count, a positive even number (default: %(default)s)",
    )
    parser.add_argument("--seed", type=int, default=seed, help="random seed (default: %(default)s)")
    parser.add_argument(
        "--noise-std", nargs=6, type=float, default=NOISE_STD,
        metavar=("U", "V", "W", "P", "Q", "R"),
        help="per-axis derivative noise standard deviations (default: %(default)s)",
    )
    for prefix, defaults in (("broad", broad_bounds), ("hover", hover_bounds)):
        for group, _, units in BOUND_GROUPS:
            parser.add_argument(
                f"--{prefix}-{group}", nargs=2, type=float, metavar=("MIN", "MAX"),
                default=defaults[group], help=f"uniform bounds for {units} (default: %(default)s)",
            )
    args = parser.parse_args()
    if args.samples <= 0 or args.samples % 2:
        parser.error("--samples must be a positive even number")
    if args.seed < 0:
        parser.error("--seed must be nonnegative")
    if args.output.suffix != ".npz":
        parser.error("--output must end in .npz")
    args.noise_std = np.asarray(args.noise_std, dtype=float)
    if (args.noise_std.shape != (6,) or not np.isfinite(args.noise_std).all()
            or (args.noise_std < 0).any()):
        parser.error("--noise-std requires six finite, nonnegative standard deviations")
    try:
        bounds = np.stack([input_bounds(args, "broad"), input_bounds(args, "hover")])
    except ValueError as error:
        parser.error(str(error))
    return parser, args, bounds


def input_bounds(args, prefix):
    """
    Expand the sampling bounds into one pair per input column in stored units.
    """
    columns = []
    for group, width, _ in BOUND_GROUPS:
        low, high = getattr(args, f"{prefix}_{group.replace('-', '_')}")
        option = f"--{prefix}-{group}"
        if not np.isfinite([low, high]).all() or low >= high:
            raise ValueError(f"{option} requires finite bounds with MIN < MAX")
        if group == "tilt-deg":
            low, high = np.deg2rad([low, high])
        elif group == "motor-fraction":
            if low < 0:
                raise ValueError(f"{option} cannot include negative motor speeds")
            low, high = HOVER_SPEED * np.array([low, high])
        if not np.isfinite([low, high]).all():
            raise ValueError(f"{option} bounds must be finite in stored units")
        columns.extend([(low, high)] * width)
    return np.array(columns)


def main() -> None:
    # apply any command-line overrides
    parser, args, bounds = parse_args(OUTPUT_PATH, NUM_SAMPLES, SEED, BROAD_BOUNDS, HOVER_BOUNDS)
    ##################
    # Sample inputs
    ##################
    rng = np.random.default_rng(args.seed)
    per_regime = args.samples // 2
    inputs = np.concatenate([
        rng.uniform(low, high, size=(per_regime, len(INPUT_NAMES)))
        for low, high in bounds.transpose(0, 2, 1)
    ])
    #####################
    # Calculate labels
    #####################
    # evaluate the deterministic body derivatives before integration
    clean_targets = np.column_stack(velocity_derivatives(
        inputs[:, :3], inputs[:, 3:6], inputs[:, 6], inputs[:, 7], inputs[:, 8:]
    ))
    # keep each input, target, and regime aligned when shuffling
    regime = np.repeat(REGIMES, per_regime)
    order = rng.permutation(args.samples)
    # add independent, zero-mean measurement noise to each derivative label
    clean_targets = clean_targets[order]
    targets = clean_targets + rng.normal(scale=args.noise_std, size=clean_targets.shape)
    if not np.isfinite(targets).all():
        parser.error("the selected bounds or noise produced nonfinite derivative labels")
    #################
    # Save dataset
    #################
    try:
        with args.output.open("xb") as output:
            np.savez_compressed(
                output,
                inputs=inputs[order],
                targets=targets,
                clean_targets=clean_targets,
                noise_std=args.noise_std,
                regime=regime[order],
                input_names=INPUT_NAMES,
                input_units=INPUT_UNITS,
                target_names=TARGET_NAMES,
                target_units=TARGET_UNITS,
                motor_order=MOTOR_ORDER,
                bound_regimes=REGIMES,
                input_bounds=bounds,
                hover_speed_rad_s=HOVER_SPEED,
                seed=str(args.seed),
            )
    except OSError as error:
        parser.error(str(error))
    print(f"Saved {args.samples:,} samples to {args.output} ({per_regime:,} per regime)")


if __name__ == "__main__":
    main()
