#!/usr/bin/python3

import numpy as np
import os

def main() -> None:
    '''
    Build trajectory
    '''
    # initialize varibles
    z_step = 0.5                # step value in z
    t_max = 1                   # max flight time
    N = 100                     # number of discrete points in trajectory
    dec = 9                     # number of decimals to round to
    file_name = 'z_step.txt'
    file_path = '/home/kelton/deep_learning/code/project/sim/trajectories/'
    # create time vector
    t = np.round(np.linspace(0, t_max, N), dec)
    # create x trajectory
    x = np.round(np.zeros(N), dec)
    # create y trajectory
    y = np.round(np.zeros(N), dec)
    # create z trajectory
    z = np.round(np.ones(N) * z_step, dec)
    # save to a text file
    line_fmt = "%12s\t%12s\t%12s\t%12s"
    with open(file_path+file_name, 'w') as file:
        file.write(f"{line_fmt % ('t', 'x', 'y', 'z')}")
        for i in range(len(t)):
            file.write(f'\n{line_fmt % (t[i], x[i], y[i], z[i])}')
    print(f'File saved to: {file_path+file_name}')
    

if __name__ == '__main__':
    main()
