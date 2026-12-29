import numpy as np
from scipy.optimize import curve_fit
import matplotlib.pyplot as plt

def main() -> None:
    # open file and extract data
    flight_data = np.loadtxt('C:/Users/kelto/OneDrive - University of Utah/DARC/darc_fly/Modeling/Simulation/flight_data/single_motor_speed_thrust_data.txt')
    t = flight_data[:,0] - flight_data[0,0]
    thrust = flight_data[:,19]
    m1_speed = flight_data[:,25]
    # fit curve
    fun = lambda x, a, b, c, d: a*np.log(b*(x+c)) + d
    popt = curve_fit(fun, thrust, m1_speed)[0]
    print(popt)
    # get data for plotting error bars
    thrust_vals = sorted(list(set(thrust)))
    speed_mean = []
    speed_std = []
    for val in thrust_vals:
        speeds = m1_speed[thrust==val]
        speed_mean.append(np.mean(speeds))
        speed_std.append(np.std(speeds))
    # plot data
    plt.figure()
    plt.errorbar(thrust_vals, speed_mean, np.array(speed_std)*3, fmt='rx', alpha=0.7, label='3 std')
    plt.plot(thrust, fun(thrust, *popt), 'g', label='fit')
    plt.xlabel('thrust')
    plt.ylabel('m1 speed [rad/s]')
    plt.legend()
    plt.figure()
    plt.plot(thrust, m1_speed, '.', label='data')
    plt.plot(thrust, fun(thrust, *popt), 'g', label='fit')
    plt.xlabel('thrust')
    plt.ylabel('m1 speed [rad/s]')
    plt.legend()
    plt.figure()
    plt.plot(t, m1_speed)
    plt.xlabel('time')
    plt.ylabel('thrust')
    plt.show()


if __name__ == '__main__':
    main()