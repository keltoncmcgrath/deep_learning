#!/usr/bin/env python3

import numpy as np
import matplotlib.pyplot as plt

def make_trajectory():
    """
    Creates the trajectory
    """
    # variables
    n_traj = 100             # number of trajectory points
    n_takeoff = 50      # number of takeoff points
    half_length = 1.5   # half half_length in x direction
    half_width = 0.75   # half_width in y direction
    height = 0.5        # full height in z direction
    x0 = [0, 0, 0.75]   # starting point of trajectory
    t_takeoff = 10      # time to launch to desired height
    t_wait = 0          # time between takeoff and traj
    t_traj = 20         # time to travel trajectory
    dec = 12
    ###############
    ### TAKEOFF ###
    ###############
    t1 = np.round(np.linspace(0, t_takeoff, n_takeoff+1), decimals=dec)
    x1 = np.zeros_like(t1)
    y1 = np.zeros_like(t1)
    z1 = np.round(np.linspace(0, x0[-1], n_takeoff+1), decimals=dec)
    yaw1 = np.zeros_like(t1)
    ##################
    ### TRAJECTORY ###
    ##################
    # create time vector
    t2 = np.round(np.linspace(t_takeoff+t_wait, t_takeoff+t_traj, n_traj), decimals=dec)
    # define position x, y, z
    theta = np.linspace(0, 2*np.pi, n_traj)
    x2 = np.round(half_length * np.sin(theta) + x0[0], decimals=dec)
    y2 = np.round(half_width * np.sin(2*theta) + x0[1], decimals=dec)
    z2 = np.round(height * (1/2 - (1/2*np.cos(2*theta))) + x0[2], decimals=dec)
    # z = np.ones_like(x)*x0[2]
    # find heading vector and euler angles
    roll = np.zeros_like(x2)
    pitch = np.zeros_like(x2)
    yaw2 = np.zeros_like(x2)
    for i in range(len(x2)):
        # forward difference
        if i == 0:
            dx = x2[i+1] - x2[i]
            dy = y2[i+1] - y2[i]
            dz = z2[i+1] - z2[i]
        # backward difference
        if i == len(x2)-1:
            dx = x2[i] - x2[i-1]
            dy = y2[i] - y2[i-1]
            dz = z2[i] - z2[i-1]
        # middle difference
        else:
            dx = x2[i+1] - x2[i-1]
            dy = y2[i+1] - y2[i-1]
            dz = z2[i+1] - z2[i-1]
        # set heading, yaw, and pitch, negative yaw for pixhawk
        yaw2[i] = -np.round(np.arctan2(dy, dx), decimals=dec)
        # pitch[i] = np.round(np.arctan2(dz, dx), decimals=dec)
        # roll = np.round(something?, decimals=dec)
    # combine takeoff and trajectory and return
    t = np.append(t1[0:-1], t2)
    x = np.append(x1[0:-1], x2)
    y = np.append(y1[0:-1], y2)
    z = np.append(z1[0:-1], z2)
    yaw = np.append(yaw1[0:-1], yaw2)
    return t, x, y, z, roll, pitch, yaw

def save_trajectory(t, x, y, z, roll=None, pitch=None, yaw=None) -> None:
    """
    Save the created trajectory to a txt file
    """
    # file variables
    file_path = '/home/kelton/deep_learning/code/project/sim/trajectories/'
    file_name = "figure8.txt"
    line_fmt = "%15s\t"
    # remove desired euler angles from file
    save_roll = False if np.array_equal(roll, None) else True
    save_pitch = False if np.array_equal(pitch, None) else True
    save_yaw = False if np.array_equal(yaw, None) else True
    # create header
    header = ['t', 'x', 'y', 'z']
    if save_roll: header.append('roll')
    if save_pitch: header.append('pitch')
    if save_yaw: header.append('yaw')
    # save to a text file
    with open(file_path+file_name, 'w') as file:
        file.write(f"{line_fmt*len(header) % tuple(header)}")
        for i in range(len(t)):
            data = [t[i], x[i], y[i], z[i]]
            if save_roll: data.append(roll[i])
            if save_pitch: data.append(pitch[i])
            if save_yaw: data.append(yaw[i])
            file.write(f'\n{line_fmt*len(data) % tuple(data)}')
    print(f'File saved to: {file_path+file_name}')
    
def plot_trajectory(x, y, z, roll, pitch, yaw, plot_euler=True) -> None:
    """
    Plots the trajectory data from make_trajectory()
    """
    # initialize the plot
    fig = plt.figure()
    ax = fig.add_subplot(projection='3d')
    # plot the x y z trajectory data
    ax.plot(x, y, z)
    # plot the euler angles, negative yaw for pixhawk to mocap
    # if plot_euler:
    #     dx = np.cos(-yaw)
    #     dy = np.sin(-yaw)
    #     dz = np.sin(pitch)
    #     ax.quiver(
    #         x, y, z, 
    #         dx, dy, dz,
    #         arrow_length_ratio=0.5,
    #         length=0.75,
    #         normalize=True,
    #         colors='k',
    #         zorder=3)
    # set title, limits, labels, then show
    plt.title('Trajectory')
    ax.set_xlim(-1.5, 1.5)
    ax.set_ylim(-1.5, 1.5)
    ax.set_zlim(0, 2*1.5)
    ax.set_xlabel('x[m]')
    ax.set_ylabel('y[m]')
    ax.set_zlabel('z[m]')
    plt.show()

def main() -> None:
    # make trajectory
    t, x, y, z, roll, pitch, yaw = make_trajectory()
    # plot trajectory
    plot_trajectory(x, y, z, roll, pitch, yaw)
    # save trajectory
    save_trajectory(t, x, y, z, yaw=yaw)


if __name__ == '__main__':
    main()
