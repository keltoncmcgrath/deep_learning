import numpy as np

# system parameters
'''raptor'''
g = 9.81                        # gravity [m/s^2]
m = 0.721                       # mass [kg]
l = 0.052                       # length from motor to COG [m]
K = 3.301e-6                    # lift constant
b = K / 20                      # drag constant
Jx = 0.002868                   # moment of inertia about x axis [kg*m^2] esimated with bifilar pendulm
Jy = 0.003413                   # moment of inertia about y axis [kg*m^2]
Jz = 0.005182                   # moment of inertia about z axis [kg*m^2]

'''opi
g = 9.81                        # gravity [m/s^2]
m = 0.991                       # mass [kg] (orange pi drones)
l = 0.075                       # length from motor to COG [m]
K = 8.408e-7                    # lift constant [N/(rad/s)^2]
b = K / 20                      # drag constant
Jx = 0.002868                   # moment of inertia about x axis [kg*m^2] esimated with bifilar pendulm
Jy = 0.003413                   # moment of inertia about y axis [kg*m^2]
Jz = 0.005182                   # moment of inertia about z axis [kg*m^2]
'''
# motor generated force and moment equations
force_zb = lambda v1, v2, v3, v4: K * (v1**2 + v2**2 + v3**2 + v4**2)
torque_roll = lambda v1, v2, v3, v4: K*l * (-v1**2 + v2**2 + v3**2 - v4**2)
torque_pitch = lambda v1, v2, v3, v4: K*l * (-v1**2 - v2**2 + v3**2 + v4**2)
torque_yaw = lambda v1, v2, v3, v4: b * (-v1**2 + v2**2 - v3**2 + v4**2)
# body orientation accelerations
p_rate = lambda q, r, tp: ((Jy-Jz)/Jx)*q*r + (1/Jx)*tp
q_rate = lambda p, r, tq: ((Jz-Jx)/Jy)*p*r + (1/Jy)*tq
r_rate = lambda p, q, tr: ((Jx-Jy)/Jz)*p*q + (1/Jz)*tr
# intertial orientation rates
roll_rate = lambda phi, theta, p, q, r: p + np.sin(phi)*np.tan(theta)*q + np.cos(phi)*np.tan(theta)*r
pitch_rate = lambda phi, q, r: np.cos(phi)*q - np.sin(phi)*r
yaw_rate = lambda phi, theta, q, r: np.sin(phi)*(1/np.cos(theta))*q + np.cos(phi)*(1/np.cos(theta))*r
# body positional acceleration
body_u_rate = lambda v, w, q, r, theta: r*v-q*w + np.sin(theta)*g
body_v_rate = lambda u, w, p, r, phi, theta: p*w-r*u - np.sin(phi)*np.cos(theta)*g
body_w_rate = lambda u, v, p, q, phi, theta, fzb: q*u-p*v + (1/m)*fzb - np.cos(phi)*np.cos(theta)*g
# intertial positional rates
x_rate = lambda u, v, w, phi, theta, psi: np.cos(theta)*np.cos(psi)*u + (np.sin(phi)*np.sin(theta)*np.cos(psi)-np.cos(phi)*np.sin(psi))*v + (np.cos(phi)*np.sin(theta)*np.cos(psi)+np.sin(phi)*np.sin(psi))*w
y_rate = lambda u, v, w, phi, theta, psi: np.cos(theta)*np.sin(psi)*u + (np.sin(phi)*np.sin(theta)*np.sin(psi)+np.cos(phi)*np.cos(psi))*v + (np.cos(phi)*np.sin(theta)*np.sin(psi)-np.sin(phi)*np.cos(psi))*w
z_rate = lambda u, v, w, phi, theta: -np.sin(theta)*u + np.sin(phi)*np.cos(theta)*v + np.cos(phi)*np.cos(theta)*w
# rotation matrices from body frame to inertial frame
R_yaw = lambda psi: [[np.cos(psi), -np.sin(psi), 0],
                            [np.sin(psi),  np.cos(psi), 0],
                            [          0,            0, 1]]
R_pitch = lambda theta: [[ np.cos(theta), 0,  np.sin(theta)],
                                [             0, 1,              0],
                                [-np.sin(theta), 0,  np.cos(theta)]]
R_roll = lambda phi: [[1,            0,            0],
                            [0,  np.cos(phi), -np.sin(phi)],
                            [0,  np.sin(phi),  np.cos(phi)]]
transform = lambda phi, theta, psi: np.matmul(R_roll(phi), np.matmul(R_pitch(theta), R_yaw(psi)))


def velocity_derivatives(body_velocity, body_rates, roll, pitch, motor_speeds):
    """Return free-flight (u_dot, v_dot, w_dot, p_dot, q_dot, r_dot) in body FLU.

    Motor speeds are in rad/s and in allocator order. Vector inputs can have
    leading batch dimensions.
    """
    u, v, w = np.moveaxis(body_velocity, -1, 0)
    p, q, r = np.moveaxis(body_rates, -1, 0)
    speed_0, speed_1, speed_2, speed_3 = np.moveaxis(np.round(motor_speeds, 5), -1, 0)
    v1, v2, v3, v4 = speed_0, speed_2, speed_1, speed_3
    fzb = force_zb(v1, v2, v3, v4)
    tau_phi = torque_roll(v1, v2, v3, v4)
    tau_theta = torque_pitch(v1, v2, v3, v4)
    tau_psi = torque_yaw(v1, v2, v3, v4)
    return (
        body_u_rate(v, w, q, r, pitch),
        body_v_rate(u, w, p, r, roll, pitch),
        body_w_rate(u, v, p, q, roll, pitch, fzb),
        p_rate(q, r, tau_phi),
        q_rate(p, r, tau_theta),
        r_rate(p, q, tau_psi),
    )


def DeterministicQuadDynamics(x_prev, motor_speeds, dt):
    """
    Simulate the drone using the given motor speeds
    Inputs:
        - previous state 
        - motor speeds (rad/s, allocator order)
    Outputs:
        - x, y, z (global, FLU)
        - u, v, w (body, FLU)
        - roll, pitch, yaw (global, FLU)
        - p, q, r (body, FLU)
    """
    # get previous state from input
    _, _, _, u, v, w, roll, pitch, _, p, q, r = x_prev
    #################
    # Calculate Rates
    #################
    derivatives = velocity_derivatives(
        (u, v, w), (p, q, r), roll, pitch, motor_speeds
    )
    return integrate_state(x_prev, derivatives, dt)


def integrate_state(x_prev, derivatives, dt):
    """
    Advance the FLU state with analytical kinematics and body velocity derivatives.
    """
    # get previous state and body derivatives
    x, y, z, u, v, w, roll, pitch, yaw, p, q, r = x_prev
    u_dot, v_dot, w_dot, p_dot, q_dot, r_dot = derivatives
    #################
    # Calculate Rates
    #################
    # calculate inertial orientation rates
    phi_dot = roll_rate(roll, pitch, p, q, r)
    theta_dot = pitch_rate(roll, q, r)
    psi_dot = yaw_rate(roll, pitch, q, r)
    # calculate inertial positional rates
    x_dot = x_rate(u, v, w, roll, pitch, yaw)
    y_dot = y_rate(u, v, w, roll, pitch, yaw)
    z_dot = z_rate(u, v, w, roll, pitch)
    ######################
    # Calculate i+1 Values
    ######################
    # inertial position
    x = eulerMethod(x, x_dot, dt)
    y = eulerMethod(y, y_dot, dt)
    z = eulerMethod(z, z_dot, dt)
    # simulate floor
    if z < 0 and z_dot < 0:
        z = 0
        z_dot = 0
        w = 0
        w_dot = 0
    # body positional rates
    u = eulerMethod(u, u_dot, dt)
    v = eulerMethod(v, v_dot, dt)
    w = eulerMethod(w, w_dot, dt)
    # inertial orientation
    roll = eulerMethod(roll, phi_dot, dt)
    pitch = eulerMethod(pitch, theta_dot, dt)
    yaw = eulerMethod(yaw, psi_dot, dt)
    # body orientation rates
    p = eulerMethod(p, p_dot, dt)
    q = eulerMethod(q, q_dot, dt)
    r = eulerMethod(r, r_dot, dt)
    # return next state
    return x, y, z, u, v, w, roll, pitch, yaw, p, q, r

def eulerMethod(x, x_prime, h):
    """
    Performs eulers method given a function value, it's derivative, and a step size
    """
    return x + h*x_prime
