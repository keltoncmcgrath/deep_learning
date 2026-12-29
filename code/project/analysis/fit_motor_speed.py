import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from scipy.optimize import curve_fit
from scipy.ndimage import maximum_filter1d, minimum_filter1d


#########################################################################################################################
# FIT MOTOR COMMAND TO MOTOR SPEED
#########################################################################################################################
#-------------------- Data Paths ----------------------------------------------------------------------------------------
# absolute paths for each raw flight and its processed NPZ
flights = [
    (Path('/home/kelton/deep_learning/code/project/learn/data/experiment/raw/raptor04_flight_2026-12-03.csv'),
     Path('/home/kelton/deep_learning/code/project/learn/data/experiment/processed/raptor04_flight_2026-12-03_mlp.npz')),
    (Path('/home/kelton/deep_learning/code/project/learn/data/experiment/raw/raptor04_flight_2026-12-03_1652.csv'),
     Path('/home/kelton/deep_learning/code/project/learn/data/experiment/processed/raptor04_flight_2026-12-03_1652_mlp.npz')),
    (Path('/home/kelton/deep_learning/code/project/learn/data/experiment/raw/raptor04_flight2_2026-12-04.csv'),
     Path('/home/kelton/deep_learning/code/project/learn/data/experiment/processed/raptor04_flight2_2026-12-04_mlp.npz'))
]
#-------------------- Steady-State Filter -------------------------------------------------------------------------------
window_seconds = 0.2       # centered window used to detect transients
max_command_range = 0.04   # maximum command change within the window
max_speed_range = 80.0     # maximum speed change within the window [rad/s]


def steady_mask(commands, speeds, times, segment_ids, sample_rate):
    '''
    Select samples whose command and speed remain steady throughout a complete window
    '''
    window = max(3, int(round(window_seconds*sample_rate)))
    if window % 2 == 0:
        window += 1
    half_window = window//2
    steady = np.zeros(commands.shape, dtype=bool)
    # filter each continuous segment independently, without crossing gaps
    breaks = np.flatnonzero((segment_ids[1:] != segment_ids[:-1]) |
                            (np.abs(np.diff(times) - 1/sample_rate) > 1e-6)) + 1
    for indices in np.split(np.arange(len(times)), breaks):
        if len(indices) < window:
            continue
        for motor in range(commands.shape[1]):
            command = commands[indices, motor]
            speed = speeds[indices, motor]
            valid = np.isfinite(command) & np.isfinite(speed) & (command > 0) & (command <= 1) & (speed > 0)
            # invalid samples invalidate every window containing them
            invalid = maximum_filter1d((~valid).astype(int), size=window, mode='constant', cval=1)
            command = np.where(valid, command, 0)
            speed = np.where(valid, speed, 0)
            command_range = maximum_filter1d(command, size=window) - minimum_filter1d(command, size=window)
            speed_range = maximum_filter1d(speed, size=window) - minimum_filter1d(speed, size=window)
            keep = (invalid == 0) & (command_range <= max_command_range) & (speed_range <= max_speed_range)
            keep[:half_window] = False
            keep[-half_window:] = False
            steady[indices, motor] = keep
    return steady


def motor_speed(command, a, c):
    '''
    Motor command to speed curve, constrained to zero speed at zero command

    Args:
        command: normalized motor command
        a, c: fitted curve parameters

    Returns:
        speed: motor speed in rad/s
    '''
    return a*np.log1p(command/c)


def load_flight(csv_path, processed_path):
    '''
    Load command and RPM pairs at the selected airborne timestamps

    Args:
        csv_path: raw flight CSV path
        processed_path: processed flight file containing selected timestamps

    Returns:
        commands: pooled motor commands
        speeds: paired motor speeds in rad/s
    '''
    # load raw timestamps, motor commands, and measured speeds
    names = ['t_s'] + [f'motor{i}_cmd' for i in range(1, 5)] + [f'motor{i}_rpm' for i in range(1, 5)]
    data = np.genfromtxt(csv_path, delimiter=',', names=True, usecols=names)
    with np.load(processed_path, allow_pickle=False) as processed:
        selected_time = processed['t_s']
        segment_ids = processed['segment_id']
        sample_rate = float(processed['sample_rate_hz'])
        source_csv = str(processed['source_csv'])
    if source_csv != csv_path.name:
        raise ValueError(f'Processed timestamps do not belong to {csv_path.name}')
    # interpolate the raw 250 Hz grid at the selected 100 Hz timestamps
    raw_time = data['t_s']
    if np.any(np.diff(raw_time) <= 0) or np.any(selected_time < raw_time[0]) or np.any(selected_time > raw_time[-1]):
        raise ValueError(f'Invalid timestamps in {csv_path.name}')
    # pair each motor command with its corresponding motor speed
    commands = np.column_stack([np.interp(selected_time, raw_time, data[f'motor{i}_cmd']) for i in range(1, 5)])
    speeds = np.column_stack([np.interp(selected_time, raw_time, data[f'motor{i}_rpm']) for i in range(1, 5)])*2*np.pi/60
    # keep only steady command and speed windows
    steady = steady_mask(commands, speeds, selected_time, segment_ids, sample_rate)
    print(f'{csv_path.name}: retained {steady.sum()} of {steady.size} motor samples')
    return commands[steady], speeds[steady]


def main():
    #-------------------- Load and Fit Flight Data ----------------------------------------------------------------------
    commands = []
    speeds = []
    for csv_path, processed_path in flights:
        flight_commands, flight_speeds = load_flight(csv_path, processed_path)
        commands.append(flight_commands)
        speeds.append(flight_speeds)
    commands = np.concatenate(commands)
    speeds = np.concatenate(speeds)
    if len(commands) < 2:
        raise ValueError('Not enough valid motor samples to fit the curve')
    # fix b=1 and constrain d so that the speed at zero command is zero
    params, _ = curve_fit(motor_speed, commands, speeds, p0=[500, 0.05],
                          bounds=([0, 1e-8], [np.inf, np.inf]), maxfev=50000)
    a, c = params
    d = -a*np.log(c)
    residuals = speeds - motor_speed(commands, *params)
    print(f'fit_a = {a:.10g}\nfit_b = 1.0\nfit_c = {c:.10g}\nfit_d = {d:.10g}')
    print(f'Command range: {commands.min():.6f} to {commands.max():.6f}')
    print(f'RMSE: {np.sqrt(np.mean(residuals**2)):.3f} rad/s')
    #-------------------- Plot Flight Data and Fitted Curve -------------------------------------------------------------
    command_range = np.linspace(0, commands.max(), 500)
    plt.figure()
    plt.scatter(commands, speeds, s=2, alpha=0.08, label='steady airborne motor data')
    plt.plot(command_range, motor_speed(command_range, *params), color='red', linewidth=2, label='logarithmic fit')
    plt.xlabel('motor command')
    plt.ylabel('motor speed [rad/s]')
    plt.title('Motor Command to Speed Fit')
    plt.legend()
    plt.show()


if __name__ == '__main__':
    main()
