"""Convert the Raptor04 flight CSV to the Gaussian MLP's raw .npz format."""

from pathlib import Path

import numpy as np
from scipy.signal import butter, sosfiltfilt
import warnings


############################
# Preprocessing parameters
############################
# absolute input CSV and output NPZ paths; add one pair for each flight to process
# output files must not already exist; all flights use the settings below
FLIGHT_FILES = [
    # (
    #     '/home/kelton/deep_learning/code/project/learn/data/experiment/raw/raptor04_flight_2026-12-03_1652.csv',
    #     '/home/kelton/deep_learning/code/project/learn/data/experiment/processed/raptor04_flight_2026-12-03_1652.npz'
    # ),
    # (
    #     '/home/kelton/deep_learning/code/project/learn/data/experiment/raw/raptor04_flight_2026-12-03.csv',
    #     '/home/kelton/deep_learning/code/project/learn/data/experiment/processed/raptor04_flight_2026-12-03.npz'
    # ),
    # (
    #     '/home/kelton/deep_learning/code/project/learn/data/experiment/raw/raptor04_flight2_2026-12-04.csv',
    #     '/home/kelton/deep_learning/code/project/learn/data/experiment/processed/raptor04_flight2_2026-12-04.npz'
    # ),
    # (
    #     '/home/kelton/deep_learning/code/project/learn/data/experiment/raw/raptor04_flight4_2026-12-04.csv',
    #     '/home/kelton/deep_learning/code/project/learn/data/experiment/processed/raptor04_flight4_2026-12-04.npz'
    # ),
    # (
    #     '/home/kelton/deep_learning/code/project/learn/data/experiment/raw/raptor04_flight5_2026-12-07.csv',
    #     '/home/kelton/deep_learning/code/project/learn/data/experiment/processed/raptor04_flight5_2026-12-07.npz'
    # ),
    # (
    #     '/home/kelton/deep_learning/code/project/learn/data/experiment/raw/raptor04_flight6_2026-12-07.csv',
    #     '/home/kelton/deep_learning/code/project/learn/data/experiment/processed/raptor04_flight6_2026-12-07.npz'
    # ),
    # (
    #     '/home/kelton/deep_learning/code/project/learn/data/experiment/raw/raptor04_flight7_2026-12-07.csv',
    #     '/home/kelton/deep_learning/code/project/learn/data/experiment/processed/raptor04_flight7_2026-12-07.npz'
    # ),
    (
        '/home/kelton/deep_learning/code/project/learn/data/experiment/raw/raptor04_flight8_2026-12-08.csv',
        '/home/kelton/deep_learning/code/project/learn/data/experiment/processed/raptor04_flight8_2026-12-08.npz'
    )
]

# infer airborne intervals from EKF height relative to the initial ground level
GROUND_REFERENCE_S = 0.5       # seconds after the first valid altitude used to estimate ground level; assumes the vehicle is on the ground
AIRBORNE_HEIGHT_M = 0.0        # height above the ground reference used to detect an airborne interval [m]
MAX_AIRBORNE_GAP_S = 0.0       # join airborne intervals separated by at most this many seconds
MIN_AIRBORNE_DURATION_S = 0.0  # discard inferred airborne intervals shorter than this duration [s]
TAKEOFF_TRIM_S = 0.0           # discard this many seconds from the start of each inferred interval
LANDING_TRIM_S = 0.0           # discard this many seconds from the end of each inferred interval
MIN_HEIGHT_M = 0.3             # retain training samples only above this height from the ground reference [m]
EXCLUDED_INTERVALS_S = ()      # optional (start, end) time pairs to exclude known dropouts [s]; empty means none

# a positive offset compensates for latency by reading the signal at t + offset
ATTITUDE_OFFSET_S = 0.0              # quaternion alignment offset [s]
VELOCITY_OFFSET_S = 0.0              # EKF velocity alignment offset [s]
ACCELERATION_OFFSET_S = 0.0          # EKF acceleration alignment offset [s]
RATE_OFFSET_S = 0.0                  # body angular velocity alignment offset [s]
ANGULAR_ACCELERATION_OFFSET_S = 0.0  # body angular acceleration alignment offset [s]
MOTOR_OFFSETS_S = (0., 0., 0., 0.)  # individual RPM alignment offsets for CSV motor1 through motor4 [s]

# centered low-pass filter on the source grid, then sample the 100 Hz grid
SOURCE_RATE_HZ = 250  # expected raw CSV sample rate [Hz]
OUTPUT_RATE_HZ = 100  # resampled dataset rate [Hz]
CUTOFF_HZ = 40.0      # low-pass cutoff before resampling [Hz]; must be below output Nyquist frequency
FILTER_TAPS = 121     # odd number of FIR filter coefficients; longer filters discard more segment-edge samples

# optional additional smoothing, applied independently within each output segment
SMOOTH_INPUTS = False                          # enable or disable additional input smoothing
SMOOTH_INPUT_NAMES = ('p', 'q', 'r')          # input columns to smooth; other inputs are unchanged
SMOOTH_TARGETS = False                         # enable or disable additional target smoothing
SMOOTH_TARGET_NAMES = ('p_dot', 'q_dot', 'r_dot')  # derivative targets to smooth; other columns are unchanged
SMOOTH_CUTOFF_HZ = 5.0                        # Butterworth cutoff [Hz], below output Nyquist frequency
SMOOTH_FILTER_ORDER = 3                       # order of the Butterworth filter


##################
# Dataset columns
##################
QUATERNION_COLUMNS = ("q0", "q1", "q2", "q3")
VELOCITY_COLUMNS = ("ekf_vx", "ekf_vy", "ekf_vz")
ACCELERATION_COLUMNS = ("ekf_ax", "ekf_ay", "ekf_az")
RATE_COLUMNS = tuple(f"rate_{axis}_rad_s" for axis in "xyz")
ANGULAR_ACCELERATION_COLUMNS = tuple(f"ang_acc_{axis}_rad_s2" for axis in "xyz")
MOTOR_COLUMNS = tuple(f"motor{i}_rpm" for i in range(1, 5))
SIGNAL_COLUMNS = (
    QUATERNION_COLUMNS + VELOCITY_COLUMNS + ACCELERATION_COLUMNS + RATE_COLUMNS
    + ANGULAR_ACCELERATION_COLUMNS + MOTOR_COLUMNS
)
QUALITY_COLUMNS = ("ekf_z", "ekf_xy_valid", "ekf_z_valid")
INPUT_NAMES = ("u", "v", "w", "p", "q", "r", "roll", "pitch",
               "motor_0", "motor_1", "motor_2", "motor_3")
INPUT_UNITS = ("m/s",) * 3 + ("rad/s",) * 3 + ("rad",) * 2 + ("rad/s",) * 4
TARGET_NAMES = ("u_dot", "v_dot", "w_dot", "p_dot", "q_dot", "r_dot")
TARGET_UNITS = ("m/s^2",) * 3 + ("rad/s^2",) * 3
FRD_TO_FLU = np.array([1.0, -1.0, -1.0])


def timestamp_gaps(time):
    """
    Validate the source time grid and mark boundaries where ticks are missing.
    """
    if len(time) < 2 or not np.isfinite(time).all():
        raise ValueError("The flight CSV must have at least two finite timestamps")

    # allow missing ticks, while rejecting off-grid, duplicate, or backwards timestamps
    relative_time = time - time[0]
    ticks = np.rint(relative_time * SOURCE_RATE_HZ)
    tick_steps = np.diff(ticks)
    if np.any(tick_steps <= 0) or not np.allclose(
        relative_time, ticks / SOURCE_RATE_HZ, rtol=0, atol=1e-8
    ):
        raise ValueError(f"The flight CSV timestamps must be increasing and lie on a {SOURCE_RATE_HZ} Hz grid")

    gaps = np.zeros(len(time) + 1, dtype=bool)
    gaps[1:-1] = tick_steps > 1
    return gaps


def contiguous_intervals(keep, gaps):
    """
    Return half-open row intervals split by rejected rows or missing timestamps.
    """
    before = np.r_[False, keep]
    after = np.r_[keep, False]
    starts = np.flatnonzero(after & (~before | gaps))
    ends = np.flatnonzero(before & (~after | gaps))
    return np.column_stack((starts, ends))


def infer_airborne_intervals(time, z_ned, z_valid, gaps):
    """
    Estimate ground level and airborne intervals from valid EKF height.

    The initial valid altitude is assumed to be measured while on the ground.
    Short dips below the airborne threshold can be joined within a continuous log segment.
    """
    valid = (z_valid == 1) & np.isfinite(z_ned)
    if not valid.any():
        raise ValueError("No valid EKF altitude to infer airborne intervals")
    first_valid_time = time[np.flatnonzero(valid)[0]]
    ground = valid & (time < first_valid_time + GROUND_REFERENCE_S)
    if ground.sum() < SOURCE_RATE_HZ * GROUND_REFERENCE_S * 0.5:
        raise ValueError("Not enough valid initial ground altitude to infer takeoff")
    takeoff_z = np.median(z_ned[ground])
    # detect heights above the ground reference and join short gaps
    airborne = valid & (takeoff_z - z_ned > AIRBORNE_HEIGHT_M)
    intervals = []
    for start, end in contiguous_intervals(airborne, gaps):
        previous_end = intervals[-1][1] if intervals else None
        if (previous_end is not None
                and time[start] - time[previous_end - 1] <= MAX_AIRBORNE_GAP_S
                and not gaps[previous_end:start + 1].any()):
            intervals[-1][1] = end
        else:
            intervals.append([start, end])
    intervals = [(start, end) for start, end in intervals
                 if time[end - 1] - time[start] >= MIN_AIRBORNE_DURATION_S]
    if not intervals:
        raise ValueError("No airborne intervals found from EKF height; check the ground reference and thresholds")
    return intervals, takeoff_z


def flight_segments(time, signals, quality, gaps):
    """
    Find contiguous, usable flight intervals on the original 250 Hz grid.
    """
    # infer flight intervals and estimate the initial ground height
    z_ned, xy_valid, z_valid = quality
    intervals, takeoff_z = infer_airborne_intervals(time, z_ned, z_valid, gaps)
    # trim each inferred takeoff and landing
    trimmed = np.zeros(len(time), dtype=bool)
    for start, end in intervals:
        print(f"Inferred airborne interval: {time[start]:.2f} to {time[end - 1]:.2f} s")
        trimmed[start:end] = ((time[start:end] >= time[start] + TAKEOFF_TRIM_S) &
                              (time[start:end] <= time[end - 1] - LANDING_TRIM_S))

    # reject invalid rows, too-low flight, and the known logger dropout windows
    keep = (
        np.isfinite(signals).all(axis=1)
        & (np.linalg.norm(signals[:, :4], axis=1) > 0)
        & (xy_valid == 1)
        & (z_valid == 1)
        & (takeoff_z - z_ned > MIN_HEIGHT_M)
        & trimmed
    )
    for start, end in EXCLUDED_INTERVALS_S:
        keep &= (time < start) | (time > end)

    # never align, filter, or resample through missing data
    return contiguous_intervals(keep, gaps), takeoff_z


def make_training_columns(signals):
    """
    Form raw FLU inputs and their six measured derivative labels.
    """
    # q maps body FRD to world NED; its conjugate applies the inverse rotation
    q = signals[:, :4]
    q = q / np.linalg.norm(q, axis=1, keepdims=True)
    qw, qx, qy, qz = q.T
    world_vectors = signals[:, 4:10].reshape(-1, 2, 3)
    q_inverse_xyz = -q[:, None, 1:]
    rotated_twice = 2 * np.cross(q_inverse_xyz, world_vectors)
    body_vectors = (
        world_vectors + q[:, :1, None] * rotated_twice + np.cross(q_inverse_xyz, rotated_twice)
    ) * FRD_TO_FLU
    velocity_body = body_vectors[:, 0]
    acceleration_body = body_vectors[:, 1]
    body_rates = signals[:, 10:13] * FRD_TO_FLU

    # convert ZYX attitude to the simulator's FLU convention
    roll = np.arctan2(2 * (qw * qx + qy * qz), 1 - 2 * (qx**2 + qy**2))
    pitch = -np.arcsin(np.clip(2 * (qw * qy - qz * qx), -1.0, 1.0))
    motor_speeds = signals[:, 16:20] * (2 * np.pi / 60)

    # correct for the rotating body axes; gyro derivatives only need the frame flip
    velocity_derivatives = acceleration_body - np.cross(body_rates, velocity_body)
    angular_derivatives = signals[:, 13:16] * FRD_TO_FLU
    return np.column_stack((
        velocity_body, body_rates, roll, pitch, motor_speeds,
        velocity_derivatives, angular_derivatives,
    ))


def resample_segments(time, signals, segments, offsets):
    """
    Align the signals, low-pass each valid segment, and sample a common time grid.
    """
    if FILTER_TAPS < 3 or FILTER_TAPS % 2 != 1:
        raise ValueError("FILTER_TAPS must be an odd number of at least three")
    if not 0 < CUTOFF_HZ < OUTPUT_RATE_HZ / 2 < SOURCE_RATE_HZ / 2:
        raise ValueError("Cutoff and sample rates must allow anti-alias filtering")
    half_width = FILTER_TAPS // 2
    # windowed sinc FIR with unity gain at DC
    n = np.arange(-half_width, half_width + 1)
    normalized_cutoff = 2 * CUTOFF_HZ / SOURCE_RATE_HZ
    kernel = normalized_cutoff * np.sinc(normalized_cutoff * n) * np.hamming(FILTER_TAPS)
    kernel /= kernel.sum()

    blocks, time_blocks, segment_ids = [], [], []
    for start, end in segments:
        segment_time = time[start:end]
        values = signals[start:end].copy()
        # remove sign jumps before interpolating equivalent quaternions q and -q
        flips = np.sum(values[1:, :4] * values[:-1, :4], axis=1) < 0
        values[:, :4] *= np.r_[1, np.cumprod(np.where(flips, -1, 1))][:, None]

        # only keep alignment queries whose source rows are in this segment
        common_time = segment_time[
            (segment_time + offsets.min() >= segment_time[0])
            & (segment_time + offsets.max() <= segment_time[-1])
        ]
        if len(common_time) < FILTER_TAPS:
            continue
        aligned = np.column_stack([
            np.interp(common_time + offset, segment_time, column)
            for offset, column in zip(offsets, values.T)
        ])
        columns = make_training_columns(aligned)

        # retain only centers with full filter support, then interpolate onto 10 ms ticks
        filtered = np.column_stack([np.convolve(col, kernel, mode="valid") for col in columns.T])
        filtered_time = common_time[half_width:-half_width]
        first_tick = int(np.ceil(filtered_time[0] * OUTPUT_RATE_HZ - 1e-9))
        last_tick = int(np.floor(filtered_time[-1] * OUTPUT_RATE_HZ + 1e-9))
        output_time = np.arange(first_tick, last_tick + 1) / OUTPUT_RATE_HZ
        if not len(output_time):
            continue
        segment_ids.append(np.full(len(output_time), len(blocks), dtype=int))
        time_blocks.append(output_time)
        blocks.append(np.column_stack([
            np.interp(output_time, filtered_time, col) for col in filtered.T
        ]))
    if not blocks:
        raise ValueError("No flight segments survived preprocessing")
    return np.concatenate(blocks), np.concatenate(time_blocks), np.concatenate(segment_ids)


def smooth_data(arrays, segment_ids):
    """
    Smooth selected inputs and targets separately within each resampled segment.

    A forward-backward filter avoids a one-way phase delay. It uses future samples
    and can be affected by edge padding, so the smoothed data is for offline use.
    """
    if not SMOOTH_INPUTS and not SMOOTH_TARGETS:
        return arrays
    if not 0 < SMOOTH_CUTOFF_HZ < OUTPUT_RATE_HZ/2:
        raise ValueError("SMOOTH_CUTOFF_HZ must be positive and below the output Nyquist frequency")
    if not isinstance(SMOOTH_FILTER_ORDER, int) or isinstance(SMOOTH_FILTER_ORDER, bool) or SMOOTH_FILTER_ORDER < 1:
        raise ValueError("SMOOTH_FILTER_ORDER must be a positive integer")
    if SMOOTH_INPUTS and (not SMOOTH_INPUT_NAMES or any(name not in INPUT_NAMES for name in SMOOTH_INPUT_NAMES)):
        raise ValueError("SMOOTH_INPUT_NAMES must contain valid input names")
    if SMOOTH_TARGETS and (not SMOOTH_TARGET_NAMES or any(name not in TARGET_NAMES for name in SMOOTH_TARGET_NAMES)):
        raise ValueError("SMOOTH_TARGET_NAMES must contain valid derivative target names")
    # select input and target columns and create the low-pass filter
    columns = [INPUT_NAMES.index(name) for name in SMOOTH_INPUT_NAMES] if SMOOTH_INPUTS else []
    if SMOOTH_TARGETS:
        columns += [len(INPUT_NAMES) + TARGET_NAMES.index(name) for name in SMOOTH_TARGET_NAMES]
    sos = butter(SMOOTH_FILTER_ORDER, SMOOTH_CUTOFF_HZ, fs=OUTPUT_RATE_HZ, output="sos")
    padlen = 3 * (2*len(sos) + 1 - min((sos[:, 2] == 0).sum(), (sos[:, 5] == 0).sum()))
    smoothed = arrays.copy()
    # keep filter windows within each contiguous flight segment
    for segment in np.unique(segment_ids):
        indices = np.flatnonzero(segment_ids == segment)
        if len(indices) <= padlen:
            warnings.warn(f"Segment {segment} has {len(indices)} samples; smoothing requires more than {padlen}")
            continue
        smoothed[np.ix_(indices, columns)] = sosfiltfilt(sos, arrays[np.ix_(indices, columns)], axis=0)
    return smoothed


def process_flight(csv_path, output_path):
    """
    Process one flight CSV and save its training data to a new NPZ file.
    """
    ##################
    # Load flight data
    ##################
    columns = ("t_s",) + QUALITY_COLUMNS + SIGNAL_COLUMNS
    data = np.genfromtxt(csv_path, delimiter=",", names=True, usecols=columns, ndmin=1)
    time = data["t_s"]
    gaps = timestamp_gaps(time)
    if gaps.any():
        print(f"Found {gaps.sum()} timestamp gaps. Processing each continuous segment independently.")
    signals = np.column_stack([data[name] for name in SIGNAL_COLUMNS])
    offsets = np.array(
        (ATTITUDE_OFFSET_S,) * 4 + (VELOCITY_OFFSET_S,) * 3 + (ACCELERATION_OFFSET_S,) * 3
        + (RATE_OFFSET_S,) * 3 + (ANGULAR_ACCELERATION_OFFSET_S,) * 3 + MOTOR_OFFSETS_S
    )
    if offsets.shape != (len(SIGNAL_COLUMNS),) or not np.isfinite(offsets).all():
        raise ValueError("The alignment offsets must be finite, with one per signal column")

    ########################
    # Process and save data
    ########################
    segments, takeoff_z = flight_segments(time, signals, [data[name] for name in QUALITY_COLUMNS], gaps)
    arrays, output_time, segment_id = resample_segments(time, signals, segments, offsets)
    arrays = smooth_data(arrays, segment_id)
    if not np.isfinite(arrays).all():
        raise ValueError("Preprocessing produced nonfinite inputs or targets")
    # keep motor speeds unsquared; the MLP loader squares them before normalization
    try:
        with output_path.open("xb") as output:
            np.savez_compressed(
                output,
                inputs=arrays[:, :12], targets=arrays[:, 12:], t_s=output_time,
                segment_id=segment_id, sample_rate_hz=OUTPUT_RATE_HZ, takeoff_z_ned_m=takeoff_z,
                input_names=INPUT_NAMES, input_units=INPUT_UNITS,
                target_names=TARGET_NAMES, target_units=TARGET_UNITS,
                motor_order=("front_right", "rear_left", "front_left", "rear_right"),
                signal_names=SIGNAL_COLUMNS, signal_offsets_s=offsets, source_csv=csv_path.name,
                smoothing_enabled=SMOOTH_INPUTS or SMOOTH_TARGETS,
                smoothing_inputs_enabled=SMOOTH_INPUTS, smoothing_input_names=SMOOTH_INPUT_NAMES if SMOOTH_INPUTS else (),
                smoothing_targets_enabled=SMOOTH_TARGETS, smoothing_target_names=SMOOTH_TARGET_NAMES if SMOOTH_TARGETS else (),
                smoothing_cutoff_hz=SMOOTH_CUTOFF_HZ, smoothing_filter_order=SMOOTH_FILTER_ORDER,
            )
    except FileExistsError:
        raise FileExistsError(f"Output already exists: {output_path}") from None
    print(f"Saved {len(arrays):,} samples at {OUTPUT_RATE_HZ} Hz across {segment_id[-1] + 1} segments")
    print(output_path)


def main() -> None:
    # check all paths before processing so an existing output is never overwritten
    if not FLIGHT_FILES:
        raise ValueError("Add at least one input and output pair to FLIGHT_FILES")
    files = [(Path(csv).expanduser().resolve(), Path(output).expanduser().resolve()) for csv, output in FLIGHT_FILES]
    output_paths = [output for _, output in files]
    if len(set(output_paths)) != len(output_paths):
        raise ValueError("Each flight must have a different output path")
    for csv_path, output_path in files:
        if not csv_path.is_file():
            raise FileNotFoundError(f"Input flight not found: {csv_path}")
        if output_path.exists():
            raise FileExistsError(f"Output already exists: {output_path}")
        if not output_path.parent.is_dir():
            raise FileNotFoundError(f"Output directory not found: {output_path.parent}")
    # process each flight independently with the same configured settings
    for csv_path, output_path in files:
        print(f"\nProcessing flight: {csv_path}")
        process_flight(csv_path, output_path)


if __name__ == "__main__":
    main()
