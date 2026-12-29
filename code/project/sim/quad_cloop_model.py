import os
import sys
import cv2
import time
import math
import numpy as np
import pybullet_data
import pybullet as p
import matplotlib.pyplot as plt
from viditizer import viditizer


class QuadController:
    def __init__(self, dynamics, init_cond, traj_path=None, flight_data_paths=None,
                 save_render_imgs=False, render=True, *, plot=True, render_trajectories=False) -> None:
        ######################
        # Initialize Variables
        ######################
        # controller frequencies
        self.position_controller_freq = 50
        self.attitude_controller_freq = 250
        self.rate_controller_freq = 1000
        # roll and pitch setpoint limits (degrees and degrees per second)
        self.max_tilt_deg = 30.0
        self.max_tilt_rate_deg_s = 120.0
        # position controller
        '''raptor'''
        self.kp_x = 0.11
        self.ki_x = 0.0
        self.kd_x = 0.065
        self.kp_y = 0.075
        self.ki_y = 0.0
        self.kd_y = 0.06
        self.kp_z = 0.125
        self.ki_z = 0.0
        self.kd_z = 0.048
        '''opi
        self.kp_z = 0.9
        self.kd_z = 0.2
        self.ki_z = 0.225
        self.kp_xy = 0.9
        self.kd_xy = 0.45
        self.ki_xy = 0.275
        '''
        # set initial conditions and simulator
        self.dynamics = dynamics
        self.x = self.x0 = init_cond[0]
        self.y = self.y0 = init_cond[1]
        self.z = self.z0 = init_cond[2]
        self.u = self.u0 = init_cond[3]
        self.v = self.v0 = init_cond[4]
        self.w = self.w0 = init_cond[5]
        self.roll = self.roll0 = init_cond[6]
        self.pitch = self.pitch0 = init_cond[7]
        self.yaw = self.yaw0 = init_cond[8]
        self.p = self.p0 = init_cond[9]
        self.q = self.q0 = init_cond[10]
        self.r = self.r0 = init_cond[11]
        self.state = np.array([self.x, self.y, self.z, self.u, self.v, self.w, self.roll, self.pitch, self.yaw, self.p, self.q, self.r])
        # initialize data containers
        self.x_data = [self.x]
        self.y_data = [self.y]
        self.z_data = [self.z]
        self.u_data = [self.u]
        self.v_data = [self.v]
        self.w_data = [self.w]
        self.roll_data = [self.roll]
        self.pitch_data = [self.pitch]
        self.yaw_data = [self.yaw]
        self.p_data = [self.p]
        self.q_data = [self.q]
        self.r_data = [self.r]
        # position control variable initialization
        self.x_err = 0
        self.y_err = 0
        self.z_err = 0
        self.x_err_integral = 0
        self.y_err_integral = 0
        self.z_err_integral = 0
        self.x_err_derivative = 0
        self.y_err_derivative = 0
        self.z_err_derivative = 0
        self.p_err = 0
        self.q_err = 0
        self.r_err = 0
        self.p_err_int = 0
        self.q_err_int = 0
        self.r_err_int = 0
        self.init_roll_fly = self.roll
        self.init_pitch_fly = self.pitch
        # trajectory values
        self.x_step = 0.1
        self.y_step = 0.1
        self.z_step = 0.1
        self.yaw_step = np.pi/4
        self.z_ultimate = 0.75
        self.x_des = self.x
        self.y_des = self.y
        self.z_des = self.z
        self.yaw_des = self.yaw
        # attitude controller
        '''raptor'''
        self.kp_roll = 6.5
        self.kp_pitch = 6.5
        self.kp_yaw = 6.5
        self.yaw_weight = 0.4
        self.kp_att = np.array([self.kp_roll, self.kp_pitch, self.kp_yaw/self.yaw_weight])
        '''opi
        self.kp_roll = 6.5
        self.kp_pitch = 6.5
        self.kp_yaw = 2.8
        self.yaw_weight = 0.4
        self.kp_att = np.array([self.kp_roll, self.kp_pitch, self.kp_yaw/self.yaw_weight])
        '''
        # rate controller gains (rpy)
        '''raptor'''
        self.kp_rate = np.array([0.063, 0.056, 0.041])
        self.ki_rate = np.array([0.078, 0.071, 0.057])
        self.kd_rate = np.array([0.0009, 0.0012, 0.0007])
        '''opi
        self.kp_rate = np.array([0.15, 0.15, 0.2])
        self.ki_rate = np.array([0.2, 0.2, 0.1])
        self.kd_rate = np.array([0.003, 0.003, 0.0])
        '''
        # rate controller variable initialization
        self.lim_int = np.array([0.3, 0.3, 0.3])
        self.rate_int = np.zeros_like(self.lim_int)
        self.rate = np.array([self.p, self.q, self.r])
        self.rate_deriv = np.zeros_like(self.rate)
        self.rate_deriv_filt = np.array([0, 0, 0])
        self.alpha = 0.16
        # parameters to fit curve between actuator sp and motor speeds
        '''raptor'''
        self.fit_a = 422.3637275
        self.fit_b = 1.0
        self.fit_c = 0.03517797903
        self.fit_d = 1413.792883
        '''opi
        self.fit_a = 3.65686579e+03
        self.fit_b = 4.16781106e+00
        self.fit_c = 7.50406987e-01
        self.fit_d = -3.89623059e+03
        '''
        # algorithmic booleans
        self.first_iter = True
        self.plot_flight_data = False  # enabled by readFlightData() when a flight log is supplied
        self.sim_done = False
        self.in_pixhawk_frame = False
        # effectiveness matrix vars
        '''raptor'''
        self.ct = 6.5                           # thrust coefficient
        self.km = [0.05, 0.05, -0.05, -0.05]    # moment ratio for each motor
        self.axis = np.array([0, 0, -1])        # motor axis
        self.positions = [[ 0.09,  0.12, 0],    # motor positions (m) ([x,y,z] for m1-m4) (maybe should be ft??)
                          [-0.09, -0.12, 0],    
                          [ 0.09, -0.12, 0],
                          [-0.09,  0.12, 0]]
        '''opi
        self.ct = 6.5                           # thrust coefficient
        self.km = [0.05, 0.05, -0.05, -0.05]    # moment ratio for each motor
        self.axis = np.array([0, 0, -1])        # motor axis
        self.positions = [[ 0.49,  0.49, 0],    # motor positions (ft) (for orangepi drones)
                            [-0.49, -0.49, 0],
                            [ 0.49, -0.49, 0],
                            [-0.49,  0.49, 0]]
        '''
        # mixer vars
        self.num_actuators = 4
        self.num_axes = 6   # roll, pitch, yaw, thrust_x, thrust_y, thrust_z
        self.actuator_sp = np.zeros(self.num_actuators)
        self.control_sp = np.zeros(self.num_axes)
        self.actuator_max = np.ones(self.num_actuators)
        self.actuator_min = np.zeros(self.num_actuators)
        self.min_yaw_margin = 0.15  #TODO
        self.FLT_EPSILON = 1.192e-7
        # emtpy data arrays
        self.motor_cmds = [[0, 0, 0, 0]]
        self.thrust_data = [0]
        self.x_des_data = [0]
        self.y_des_data = [0]
        self.z_des_data = [0]
        self.roll_des_data = [0]
        self.pitch_des_data = [0]
        self.yaw_des_data = [0]
        # rotation matrix between global FLU frame and pixhawk's FRD frame
        self.R_flu_frd = np.array([[1,  0,  0],
                                   [0, -1,  0],
                                   [0,  0, -1]])
        # render video vars
        self.fps = 30
        self.img_dir = "./vids/imgs"
        self.vid_name = "./vids/sim.mp4"
        self.save_render_imgs = save_render_imgs
        self.render = render
        self.render_trajectories = render_trajectories
        self.plot = plot
        ##################
        # Begin Simulation
        ##################
        # read files
        self.traj_path = traj_path
        if self.traj_path is not None:
            self.read_trajectory()
        self.data_file_paths = flight_data_paths
        # begin the simulation
        self.simulate_control()

    def read_trajectory(self) -> None:
        """
        Read data from trajectory file
        """
        # initialize empty data arrays
        self.t_traj = []
        self.x_traj = []
        self.y_traj = []
        self.z_traj = []
        self.yaw_traj = []
        # extract data
        with open(self.traj_path, 'r') as file:
            next(file)
            for line in file:
                data = line.split()
                self.t_traj.append(float(data[0]))
                self.x_traj.append(float(data[1]))
                self.y_traj.append(float(data[2]))
                self.z_traj.append(float(data[3]))
                try:
                    self.yaw_traj.append(float(data[4]))
                except:
                    self.yaw_traj.append(0)

    def simulate_control(self) -> None:
        """
        Runs the simulation of each controller and the plant
        """
        # calculate effectiveness matrix and pseudo inverse
        self.calculateEffectivenessMatrix()
        self.calculatePseudoInverse()
        # normalize the mix matrix
        self.updateControlAllocationMatrixScale()
        self.normalizeControlAllocationMatrix()
        # setup time for simulation
        self.t = 0
        t_start = time.time()
        self.delta_t = 0.001
        # run simulation
        while not self.sim_done:
            # make sure each controller runs at t=0
            if self.first_iter:
                time_since_position_controller = 1/self.position_controller_freq
                time_since_attitude_controller = 1/self.attitude_controller_freq
                time_since_rate_controller = 1/self.rate_controller_freq
                self.first_iter = False
            # keep track of when each controller was ran last
            else:
                time_since_position_controller = self.t - last_position_controller_run
                time_since_attitude_controller = self.t - last_attitude_controller_run
                time_since_rate_controller = self.t - last_rate_controller_run
            ## POSITION CONTROLLER (50Hz) ##
            if time_since_position_controller >= 1/self.position_controller_freq:
                # rotate into global frame and control position
                if self.in_pixhawk_frame:
                    self.rotateFrame()
                self.position_dt = time_since_position_controller
                self.positionController()
                last_position_controller_run = self.t
            ## ATTUTUDE CONTROLLER (250Hz) ##
            if time_since_attitude_controller >= 1/self.attitude_controller_freq:
                # rotate into pixhawk frame and control attitude
                if not self.in_pixhawk_frame:
                    self.rotateFrame()
                self.attitudeController()
                last_attitude_controller_run = self.t
            ## RATE CONTROLLER AND DYNAMICS (1000Hz) ##
            if time_since_rate_controller >= 1/self.rate_controller_freq:
                # rotate into pixhawk frame and control rate
                if not self.in_pixhawk_frame:
                    self.rotateFrame()
                self.rate_dt = time_since_rate_controller
                self.rateController()
                self.allocate()
                self.convertActuatorSetpoint()
                # rotate into global frame and update dynamics
                if self.in_pixhawk_frame:
                    self.rotateFrame()
                self.state = self.dynamics(self.state, self.motor_speeds, self.rate_dt)
                self.update_dynamic_vars()
                last_rate_controller_run = self.t
            # save current variables in global frame and update time
            if self.in_pixhawk_frame:
                self.rotateFrame()
            self.saveData()
            self.t += self.delta_t
            # debug
            # if self.t >= 5.5:
            #     self.printStates()
            #     pass
        # print runtime
        print(f'runtime: {time.time()-t_start}')
        # plot and render simulation
        self.t_final = self.t
        self.readFlightData()
        if self.render:
            self.renderSim()
        if self.plot:
            self.plotSimulation()
    
    def update_dynamic_vars(self) -> None:
        '''
        Updates all the dynamic variables and saved their values to data containers
        '''
        # update state variables
        self.x, self.y, self.z, self.u, self.v, self.w, self.roll, self.pitch, self.yaw, self.p, self.q, self.r = self.state
        # compute numerical rate derivative
        self.rate = np.array([self.p, self.q, self.r])
        self.rate_deriv = np.array([(self.p-self.p_data[-1])/self.delta_t, (self.q-self.q_data[-1])/self.delta_t, (self.r-self.r_data[-1])/self.delta_t])

    def printStates(self) -> None:
        """
        Print states for debugging
        Call this before calling self.simulateDynamics
        """
        print('----------------------- TIME ------------------------')
        print('time:\t\t', self.t)
        print('------------------- PREV DYNAMICS -------------------')
        print('pos:\t\t', [self.x, self.y, self.z])
        print('attitude:\t', [self.roll, self.pitch, self.yaw])
        print('body rates:\t', self.rate)
        print('rate deriv:\t', self.rate_deriv)
        print('filt rate deriv\t', self.rate_deriv_filt)
        print('---------------------- CONTROL ----------------------')
        print('des pos:\t', [self.x_des, self.y_des, self.z_des])
        print('att sp:\t\t', [self.roll_des, self.pitch_des, self.yaw_des])
        print('rate sp:\t', self.rate_sp)
        print('torque sp:\t', self.torque_sp)
        print('thrust sp:\t', self.thrust_sp)
        print('actuator sp:\t', self.actuator_sp)
        print('-----------------------------------------------------')

    #####################
    # Position Controller
    #####################
    def positionController(self) -> None:
        """
        Provides a simulation of the position controller implemented in the fly05 package in ROS2
        Calculates the orientation and thrust setpoints
        Inputs:
            - x, y, z (global, mocap frame FLU)
            - roll, pitch, yaw (global, mocap frame FLU)
        Outputs:
            - thrust (body, pixhawk frame FRD)
            - roll, pitch, yaw desired (global, pixhawk frame FRD)
        """
        #################
        # Get Desired XYZ
        #################
        def get_desired_xyz(self) -> None:
            """
            Update current x, y, z desired values
            """
            # get trajectory from file
            if self.traj_path is not None:
                # find index for current time in trajectory
                for i in range(1, len(self.t_traj)):
                    if self.t >= self.t_traj[i-1] and self.t < self.t_traj[i]:
                        idx = i
                        break
                    # stop simulation if at end of trajectory
                    if i == len(self.t_traj)-1:
                        idx = i
                        self.sim_done = True
                # interpolate xyz and yaw desired
                time_term = (self.t-self.t_traj[idx-1])/(self.t_traj[idx]-self.t_traj[idx-1])
                self.x_des = self.x_traj[idx-1] + time_term*(self.x_traj[idx]-self.x_traj[idx-1])
                self.y_des = self.y_traj[idx-1] + time_term*(self.y_traj[idx]-self.y_traj[idx-1])
                self.z_des = self.z_traj[idx-1] + time_term*(self.z_traj[idx]-self.z_traj[idx-1])
                # handle yaw wrapping
                if np.sign(self.yaw_traj[idx-1]) != np.sign(self.yaw_traj[idx]) and abs(self.yaw_traj[idx]) > 2.7:
                    yaw_traj_next = self.yaw_traj[idx] - (np.sign(self.yaw_traj[idx])*2*np.pi)
                else:
                    yaw_traj_next = self.yaw_traj[idx]
                self.yaw_des = self.yaw_traj[idx-1] + time_term*(yaw_traj_next-self.yaw_traj[idx-1])
            # custom trajectory
            else:
                # land 5 seconds after x step input
                if self.t > 35:
                    self.sim_done = True
                # yaw step input 5 seconds after y step input
                elif self.t > 30:
                    self.yaw_des = self.yaw0 + self.yaw_step 
                # y step input 5 seconds after x step input
                elif self.t > 25:
                    self.y_des = self.y0 + self.y_step
                # x step input 5 seconds after z step input
                elif self.t > 20:
                    self.x_des = self.x0 + self.x_step
                # z step input after 5 seconds of hovering
                elif self.t > 15:
                    self.z_des = self.z_ultimate + self.z_step
                # takeoff to hovering height
                elif self.t <= 10:
                    self.z_des = self.z_ultimate * (self.t/10)
        ############
        # Controller
        ############
        '''raptor'''
        def clamp(value, minimum, maximum):
            return max(minimum, min(maximum, value))
        def clamp_integral(value):
            return clamp(
                value,
                -2.0,
                2.0,
            )
        def filter_derivative(previous, raw, dt):
            alpha = dt / (
                0.032 + dt
            )

            return previous + alpha * (
                raw - previous
            )
        def control(self):
            # Set previous error to the current error
            self.x_err_prev = self.x_err
            self.y_err_prev = self.y_err
            self.z_err_prev = self.z_err
            # global errors
            x_err_global = self.x_des - self.x
            y_err_global = (self.y_des - self.y)
            self.z_err = self.z_des - self.z
            # Rotate world X/Y error into the aircraft frame
            yaw_rotation = -self.yaw + np.pi/2.
            self.x_err = (x_err_global * math.cos(yaw_rotation)- y_err_global * math.sin(yaw_rotation))
            self.y_err = (x_err_global * math.sin(yaw_rotation) + y_err_global * math.cos(yaw_rotation))
            # Derivative of the error
            x_derivative_raw = (self.x_err - self.x_err_prev) / self.position_dt
            y_derivative_raw = (self.y_err - self.y_err_prev) / self.position_dt
            z_derivative_raw = (self.z_err - self.z_err_prev) / self.position_dt
            # Filter the derivative
            self.x_err_derivative = filter_derivative(self.x_err_derivative, x_derivative_raw, self.position_dt)
            self.y_err_derivative = filter_derivative(self.y_err_derivative, y_derivative_raw, self.position_dt)
            self.z_err_derivative = filter_derivative(self.z_err_derivative, z_derivative_raw, self.position_dt)
            # Integrate the error
            self.x_err_integral = clamp_integral(self.x_err_integral + self.x_err * self.position_dt)
            self.y_err_integral = clamp_integral(self.y_err_integral + self.y_err * self.position_dt)
            self.z_err_integral = clamp_integral(self.z_err_integral + self.z_err * self.position_dt)
            # Calculate local frame control
            x_control = (self.kp_x * self.x_err + self.kd_x * self.x_err_derivative + self.ki_x * self.x_err_integral)
            y_control = (self.kp_y * self.y_err + self.kd_y * self.y_err_derivative + self.ki_y * self.y_err_integral)
            z_control = (self.kp_z * self.z_err + self.kd_z * self.z_err_derivative + self.ki_z * self.z_err_integral)
            # Set Roll and Pitch Control Equal to Calculated
            roll = x_control
            pitch = -y_control
            # Convert Z controller output to normalized PX4 thrust
            self.thrust_z = (0.165 + z_control)
            # Clamp the Thrust
            self.thrust_z = clamp(self.thrust_z, 0, 1,)
            self.thrust_sp = [0, 0, -self.thrust_z]
            # Set desired Command
            self.roll_des = roll
            self.pitch_des = pitch
        '''opi
        def control(self):
            """
            Basic PID position control of the drone.
            """
            # x errors
            self.x_err_prev = self.x_err
            self.x_err = self.x_des - self.x
            self.x_err_derivative = (self.x_err - self.x_err_prev) / self.position_dt
            self.x_err_integral += self.x_err * self.position_dt
            # y errors
            self.y_err_prev = self.y_err
            self.y_err = self.y_des - self.y
            self.y_err_derivative = (self.y_err - self.y_err_prev) / self.position_dt
            self.y_err_integral += self.y_err * self.position_dt
            # z errors
            self.z_err_prev = self.z_err
            self.z_err = self.z_des - self.z
            self.z_err_derivative = (self.z_err - self.z_err_prev) / self.position_dt
            self.z_err_integral += self.z_err * self.position_dt
            # thrust command
            control_effort = -0.15 - (self.kp_z * self.z_err + self.kd_z * self.z_err_derivative + self.ki_z * self.z_err_integral)
            control_effort = np.clip(control_effort,-1,-0.1)
            self.thrust_z =  control_effort
            self.thrust_sp = [0, 0, self.thrust_z]
            # global angle des
            pitch_des = self.kp_xy * self.x_err + self.kd_xy * self.x_err_derivative + self.ki_xy * self.x_err_integral
            roll_des = self.kp_xy * self.y_err + self.kd_xy * self.y_err_derivative + self.ki_xy * self.y_err_integral
            # pitch command IN BODY FRAME (FRD)
            self.pitch_des = -np.sin(self.yaw) * roll_des - np.cos(self.yaw) * pitch_des + self.init_pitch_fly
            # roll command IN BODY FRAME (FRD)
            self.roll_des = -np.cos(self.yaw) * roll_des + np.sin(self.yaw) * pitch_des + self.init_roll_fly
        '''
        ##########
        # Simulate
        ##########
        get_desired_xyz(self)
        control(self)
        # limit the attitude command before it reaches the attitude controller
        tilt_limit = np.deg2rad(self.max_tilt_deg)
        self.roll_des = np.clip(self.roll_des, -tilt_limit, tilt_limit)
        self.pitch_des = np.clip(self.pitch_des, -tilt_limit, tilt_limit)

    #####################
    # Attitude Controller
    #####################
    def attitudeController(self) -> None:
        """
        Provides a simulation of the Pixhawk attitude controller.
        Calculates the euler angle rate setpoints.
        Inputs:
            - roll, pitch, yaw (global pixhawk frame FRD)
            - roll, pitch, yaw desired (global pixhawk frame FRD)
        Outputs:
            - p, q, r desired (body pixhawk frame FRD)
        """
        # defines input quaternions
        self.q_cur = self.eulerToQuaternion(self.roll, self.pitch, self.yaw)
        self.q_des = self.eulerToQuaternion(self.roll_des, self.pitch_des, -self.yaw_des)
        # calculate reduced desired attitude neglecting yaw to prioritize roll and pitch
        ez = self.dcm_z(self.q_cur)
        ezd = self.dcm_z(self.q_des)
        qd_red = self.getReducedQuaternion(ez, ezd)
        qd_red = self.multiplyQuaternion(qd_red, self.q_cur)
        # calculate desired delta yaw quaternion
        qd_dyaw = self.multiplyQuaternion(self.inverseQuaternion(qd_red), self.q_des)
        qd_dyaw = self.canonicalizeQuaternion(qd_dyaw)
        # constrain desried delta yaw quaternion
        qd_dyaw = np.clip(qd_dyaw, -1, 1)
        # construct new q_des
        qd_dyaw_weighted = [np.cos(self.yaw_weight * np.arccos(qd_dyaw[0])),
                            0, 0,
                            np.sin(self.yaw_weight * np.arcsin(qd_dyaw[3]))]
        self.q_des = self.multiplyQuaternion(qd_red, qd_dyaw_weighted)
        # calculate error quaternion (rotation from q to q_des)
        qe = self.multiplyQuaternion(self.inverseQuaternion(self.q_cur), self.q_des)
        eq = [2*self.canonicalizeQuaternion(qe)[i] for i in range(len(qe)) if i!=0]
        # calculate rate setpoint
        self.rate_sp = [eq[i]*self.kp_att[i] for i in range(len(eq))]
        # apply the roll/pitch cap and retain the existing yaw cap
        rate_limits = np.deg2rad([self.max_tilt_rate_deg_s, self.max_tilt_rate_deg_s, 200])
        self.rate_sp = np.clip(self.rate_sp, -rate_limits, rate_limits)

    #################
    # Rate Controller
    #################
    def rateController(self) -> None:
        """
        Provides a simulation of the Pixhawk attitude rate controller.
        Calculates the motor outputs.
        Inputs:
            - p, q, r (body pixhawk frame FRD)
            - p, q, r desired (body pixhawk frame FRD)
        Outputs:
            - torque setpoints (body pixhawk frame FRD)
        """
        # get unallocated torques
        unallocated_torque = self.getUnallocatedTorques()
        # get saturation state
        saturation_positive = np.zeros_like(unallocated_torque)
        saturation_negative = np.zeros_like(unallocated_torque)
        for i in range(len(unallocated_torque)):
            if unallocated_torque[i] > self.FLT_EPSILON:
                saturation_positive[i] = True
            elif unallocated_torque[i] < -self.FLT_EPSILON:
                saturation_negative[i] = True
        # filter rate_deriv
        self.rate_deriv_filt = self.alpha*self.rate_deriv + (1-self.alpha)*self.rate_deriv_filt
        # update torque setpoints
        rate_error = self.rate_sp - self.rate
        self.torque_sp = self.kp_rate*rate_error + self.rate_int - self.kd_rate*self.rate_deriv_filt
        self.updateIntegral(rate_error, saturation_positive, saturation_negative)

    def getUnallocatedTorques(self):
        """
        Get unallocated torque values for the rate controller
        Unallocated torque is the excess/insufficient torque given by the actuator setpoint
        Insufficient torque is positive, excess torque is negative
        """
        # calculate allocated and unallocated control
        allocated_control = (self.effectiveness @ self.actuator_sp) * self.control_allocation_scale
        unallocated_control = self.control_sp - allocated_control
        # extract unallocated torque
        unallocated_torque = np.array([unallocated_control[i] for i in range(int(self.num_axes/2))])
        return unallocated_torque
    
    def updateIntegral(self, rate_error, saturation_positive, saturation_negative) -> None:
        """
        Update rate controller integral term for next iteration
        If there is insufficient torque, don't update rate_i (unless error is negative)
        If there is excess torque, don't update rate_i (unless error is positive)
        """
        # iterate through p, q, r
        for i in range(len(rate_error)):
            # check for saturation
            if saturation_positive[i]:
                rate_error[i] = min(rate_error[i], 0)
            if saturation_negative[i]:
                rate_error[i] = max(rate_error[i], 0)
            # compute i factor
            i_factor = rate_error[i] / (400*np.pi/180)
            i_factor = max(0, 1-i_factor**2)
            # compute rate integral term
            rate_i = self.rate_int[i] + i_factor*self.ki_rate[i]*rate_error[i]*self.rate_dt
            # constrain integral term
            self.rate_int[i] = np.clip(rate_i, -self.lim_int[i], self.lim_int[i])

    ################
    # Drone Dynamics
    ################
    def convertActuatorSetpoint(self) -> None:
        """
        Converts actuator setpoint to motor speeds (rad/s)
        """
        # self.motor_speeds = self.actuator_sp * 45000 * 0.1047
        self.motor_speeds = self.fit_a*np.log( self.fit_b*(self.actuator_sp+self.fit_c) ) + self.fit_d

    def rotateFrame(self):
        """
        Rotate states from the global frame (FLU) to the pixhawk frame (FRD)
        or
        Rotate states from the pixhawk frame (FRD) to the global frame (FLU)
        """
        self.x, self.y, self.z = self.R_flu_frd @ [self.x, self.y, self.z]
        self.u, self.v, self.w = self.R_flu_frd @ [self.u, self.v, self.w]
        self.roll, self.pitch, self.yaw = self.R_flu_frd @ [self.roll, self.pitch, self.yaw]
        self.rate = self.R_flu_frd @ self.rate
        self.rate_deriv = self.R_flu_frd @ self.rate_deriv
        self.in_pixhawk_frame = not self.in_pixhawk_frame

    #######
    # Mixer
    #######
    def allocate(self) -> None:
        """
        Simulates PX4's multicopter mixer
        Maps the torque and thrust setpoints to motor commands
        Input:
            - thrust setpoints (body pixhawk frame FRD)
            - torque setpoints (body pixhawk frame FRD)
        Output:
            - actuator setpoints
        """
        # get control setpoint vector
        self.control_sp = np.concatenate((self.torque_sp, self.thrust_sp))
        # self.control_sp = np.concatenate(([self.torque_sp[0], 0, 0], self.thrust_sp))
        # calculate the motor command setpoints
        self.actuator_sp = np.zeros(self.num_actuators)
        self.mixAirmodeDisabled()
        self.mixYaw()
        # clip the motor commands
        self.clipActuatorSetpoints()

    def updateControlAllocationMatrixScale(self) -> None:
        """
        Calculate the scale to normalize the mix matrix with
        """
        # initialize counter vars
        num_non_zero_roll_torque = 0
        num_non_zero_pitch_torque = 0
        # check control authority of roll and pitch for each motor
        for i in range(self.num_actuators):
            if abs(self.mix[i,0]) > 1e-3:
                num_non_zero_roll_torque += 1
            if abs(self.mix[i,1]) > 1e-3:
                num_non_zero_pitch_torque += 1
        # set normalization scale for roll
        roll_norm_scale = 1
        if num_non_zero_roll_torque > 0:
            roll_norm_scale = np.sqrt(np.dot(self.mix[:,0], self.mix[:,0]) / (num_non_zero_roll_torque/2))
        # set normalization scale for pitch
        pitch_norm_scale = 1
        if num_non_zero_pitch_torque > 0:
            pitch_norm_scale = np.sqrt(np.dot(self.mix[:,1], self.mix[:,1]) / (num_non_zero_roll_torque/2))
        # set control allocation scale for attitude
        self.control_allocation_scale = []
        self.control_allocation_scale.append(max(roll_norm_scale, pitch_norm_scale))
        self.control_allocation_scale.append(self.control_allocation_scale[0])
        self.control_allocation_scale.append(max(self.mix[:,2]))
        self.control_allocation_scale = np.concatenate((self.control_allocation_scale, [0, 0, 1]))
        # set control allocation sale for thrust
        for axis_idx in [2, 1, 0]:
            num_non_zero_thrust = 0
            norm_sum = 0
            for i in range(self.num_actuators):
                norm = abs(self.mix[i,3+axis_idx])
                norm_sum += norm
                if norm > self.FLT_EPSILON:
                    num_non_zero_thrust += 1
            if num_non_zero_thrust > 0:
                self.control_allocation_scale[3+axis_idx] = norm_sum / num_non_zero_thrust
            else:
                self.control_allocation_scale[3+axis_idx] = self.control_allocation_scale[5]

    def normalizeControlAllocationMatrix(self) -> None:
        """
        Normalize the mix matrix using calculated control allocation scales
        """
        # normalize roll and pitch
        if self.control_allocation_scale[0] > self.FLT_EPSILON:
            self.mix[:,0] /= self.control_allocation_scale[0]
            self.mix[:,1] /= self.control_allocation_scale[1]
        # normalize yaw
        if self.control_allocation_scale[2] > self.FLT_EPSILON:
            self.mix[:,2] /= self.control_allocation_scale[2]
        # normalize thrust
        if self.control_allocation_scale[3] > self.FLT_EPSILON:
            self.mix[:,3] /= self.control_allocation_scale[3]
            self.mix[:,4] /= self.control_allocation_scale[4]
            self.mix[:,5] /= self.control_allocation_scale[5]
        # check for small control authorities in the mix matrix and set to zero
        for i in range(self.num_actuators):
            for j in range(self.num_axes):
                if abs(self.mix[i,j]) < 1e-3:
                    self.mix[i,j] = 0
            
    def mixAirmodeDisabled(self) -> None:
        """
        Mix motor commands without yaw
        """
        # initialize empty data arrays
        thrust_z = np.zeros_like(self.actuator_sp)
        roll = np.zeros_like(self.actuator_sp)
        pitch = np.zeros_like(self.actuator_sp)
        # mix actuator commands
        for i in range(self.num_actuators):
            self.actuator_sp[i] = sum([self.mix[i,j]*self.control_sp[j] for j in range(self.num_axes) if j != 2])
            thrust_z[i] = self.mix[i,5]
            roll[i] = self.mix[i,0]
            pitch[i] = self.mix[i,1]
        # desaturate thrust, roll, and pitch
        self.desaturateActuators(thrust_z, True)
        self.desaturateActuators(roll)
        self.desaturateActuators(pitch)

    def mixYaw(self) -> None:
        """
        Mix yaw separately from roll, pitch and thrust
        """
        # initialize empty data arrays
        yaw = np.zeros_like(self.actuator_sp)
        thrust_z = np.zeros_like(self.actuator_sp)
        # mix actuator commands
        for i in range(self.num_actuators):
            self.actuator_sp[i] += self.mix[i,2] * self.control_sp[2]
            yaw[i] = self.mix[i,2]
            thrust_z[i] = self.mix[i,5]
        # update actuator max and desaturate yaw
        max_prev = np.copy(self.actuator_max)
        self.actuator_max += (self.actuator_max - self.actuator_min) * self.min_yaw_margin
        self.desaturateActuators(yaw)
        # reset actuator max and desaturate thrust
        self.actuator_max = max_prev
        self.desaturateActuators(thrust_z, True)

    def clipActuatorSetpoints(self) -> None:
        """
        Clips the actuator setpoints between actuator_max and actuator_min
        """
        for i in range(self.num_actuators):
            if self.actuator_sp[i] < self.actuator_min[i]:
                self.actuator_sp[i] = self.actuator_min[i]
            elif self.actuator_sp[i] > self.actuator_max[i]:
                self.actuator_sp[i] = self.actuator_max[i]

    def desaturateActuators(self, desat_vec, increase_only=False) -> None:
        """
        Desaturate motor commands
        """
        # calcualte gain
        gain = self.computeDesaturationGains(desat_vec)
        # check if increasing or decreasing actuator sp
        if increase_only and gain < 0:
            return
        # first desaturation
        for i in range(self.num_actuators):
            self.actuator_sp[i] += gain * desat_vec[i]
        # second desaturation
        gain = 0.5 * self.computeDesaturationGains(desat_vec)
        for i in range(self.num_actuators):
            self.actuator_sp[i] += gain * desat_vec[i]

    def computeDesaturationGains(self, desat_vec):
        """
        Calculate the gain for desaturating motor commands
        """
        # initialize min and max gain
        kmin = 0
        kmax = 0
        # calculate the gain
        for i in range(self.num_actuators):
            # do not use actuator with with control authority
            if abs(desat_vec[i]) < 0.2:
                continue
            # check if actuator sp is less than actuator min
            if self.actuator_sp[i] < self.actuator_min[i]:
                k = (self.actuator_min[i] - self.actuator_sp[i]) / desat_vec[i]
                if k < kmin:
                    kmin = k
                if k > kmax:
                    kmax = k
            # check if actuator sp is greater than actuator max
            if self.actuator_sp[i] > self.actuator_max[i]:
                k = (self.actuator_max[i] - self.actuator_sp[i]) / desat_vec[i]
                if k < kmin:
                    kmin = k
                if k > kmax:
                    kmax = k
        return kmin + kmax

    def calculateEffectivenessMatrix(self) -> None:
        """
        Calculates the effectiveness matrix
        """
        self.effectiveness = np.zeros((self.num_axes, self.num_actuators))
        for i in range(self.num_actuators):
            moment = self.ct*np.cross(self.positions[i], self.axis) - self.ct*self.km[i]*self.axis
            thrust = self.ct * self.axis
            self.effectiveness[:, i] = np.concatenate((moment, thrust))

    def calculatePseudoInverse(self) -> None:
        """
        Calculate the pseudo inverse of the effectiveness matrix
        """
        self.mix = np.matmul(np.linalg.inv(np.matmul(self.effectiveness.transpose(), self.effectiveness)), self.effectiveness.transpose())

    def dcm_z(self, q):
        """
        Calculate z axis of quaternion (last col of rotation matrix)
        """
        # initialize z axis vector
        Rz = []
        # extract quaternion elements
        a = q[0]
        b = q[1]
        c = q[2]
        d = q[3]
        # calculate z axis elements
        Rz.append(2*(a*c + b*d))
        Rz.append(2*(c*d - a*b))
        Rz.append(a**2 - b**2 - c**2 + d**2)
        # return
        return Rz
        
    def getReducedQuaternion(self, src, dst):
        """
        Get reduced quaternion to neglect yaw and prioritize roll and pitch
        Calculates quaternion from src z axis to dst z axis, finding the shortest rotation
        """
        # define tolerance
        eps = 1e-5
        # initialize return variable
        q_red = []
        # get cross and dot products
        cr = np.cross(src, dst)
        dt = np.dot(src, dst)
        # if vectors are parallel and opposite
        if np.linalg.norm(cr) < eps and dt < 0:
            cr = [abs(i) for i in src]
            if cr[0] < cr[1]:       # if x < y
                if cr[1] < cr[2]:       # if y < z
                    cr = [1, 0, 0]
                else:                   # if y > z
                    cr = [0, 0, 1]
            else:                   # if x > y
                if cr[1] < cr[2]:       # if y < z
                    cr = [0, 1, 0]
                else:                   # if y > z
                    cr = [0, 0, 1]
            q_red.append(0)
            cr = np.cross(src, cr)
        # normal case
        else:
            q_red.append( dt + np.sqrt(np.linalg.norm(src)**2*np.linalg.norm(dst)**2) )
        # calculate rest of q_red
        q_red.append(cr[0])
        q_red.append(cr[1])
        q_red.append(cr[2])
        # normalize
        q_red /= np.linalg.norm(q_red)
        # return
        return q_red
    
    def inverseQuaternion(self, q):
        """
        Quaternion inverse
        """
        squared_norm = np.dot(q, q)
        return [ q[0] / squared_norm,
                -q[1] / squared_norm,
                -q[2] / squared_norm,
                -q[3] / squared_norm]

    
    def multiplyQuaternion(self, q, p):
        """
        Quaternion multiplication
        """
        return [q[0]*p[0] - q[1]*p[1] - q[2]*p[2] - q[3]*p[3],
                q[1]*p[0] + q[0]*p[1] - q[3]*p[2] + q[2]*p[3],
                q[2]*p[0] + q[3]*p[1] + q[0]*p[2] - q[1]*p[3],
                q[3]*p[0] - q[2]*p[1] + q[1]*p[2] + q[0]*p[3]]
    
    def canonicalizeQuaternion(self, q):
        """
        Canonicalize a quaternion
        """
        return [i*np.sign(q[0]) for i in q]

    def eulerToQuaternion(self, roll, pitch, yaw):
        """
        Translates euler angles to quaternions
        """
        cr = np.cos(roll * 0.5)
        sr = np.sin(roll * 0.5)
        cp = np.cos(pitch * 0.5)
        sp = np.sin(pitch * 0.5)
        cy = np.cos(yaw * 0.5)
        sy = np.sin(yaw * 0.5)
        qw = cr * cp * cy + sr * sp * sy
        qx = sr * cp * cy - cr * sp * sy
        qy = cr * sp * cy + sr * cp * sy
        qz = cr * cp * sy - sr * sp * cy
        q = np.array([qw, qx, qy, qz])
        return q
    
    def quaternionToEuler(self, qx, qy, qz, qw):
        """
        Translates quaternions to euler angles
        """
        # roll
        t0 = +2.0 * (qw * qx + qy * qz)
        t1 = +1.0 - 2.0 * (qx * qx + qy * qy)
        roll = math.atan2(t0, t1)
        # pitch
        t2 = +2.0 * (qw * qy - qz * qx)
        t2 = +1.0 if t2 > +1.0 else t2
        t2 = -1.0 if t2 < -1.0 else t2
        pitch = math.asin(t2,)
        # yaw
        t3 = +2.0 * (qw * qz + qx * qy)
        t4 = +1.0 - 2.0 * (qy * qy + qz * qz)
        yaw = math.atan2(t3, t4)
        # return angles
        return roll, pitch, yaw
    
    def saveData(self):
        """
        Saves this iterations's data to it's respective array for plotting
        """
        self.x_data.append(self.x)
        self.y_data.append(self.y)
        self.z_data.append(self.z)
        self.x_des_data.append(self.x_des)
        self.y_des_data.append(self.y_des)
        self.z_des_data.append(self.z_des)
        self.roll_data.append(self.roll)
        self.pitch_data.append(self.pitch)
        self.yaw_data.append(self.yaw)
        self.roll_des_data.append(self.roll_des)
        self.pitch_des_data.append(-self.pitch_des)
        self.yaw_des_data.append(self.yaw_des)
        self.u_data.append(self.u)
        self.v_data.append(self.v)
        self.w_data.append(self.w)
        self.p_data.append(self.rate[0])
        self.q_data.append(self.rate[1])
        self.r_data.append(self.rate[2])
        self.motor_cmds.append(list(self.actuator_sp))
        self.thrust_data.append(self.thrust_z)
        # self.forces.append([self.fzb, self.tau_phi, self.tau_theta, self.tau_psi])
    
    def readFlightData(self) -> None:
        """
        Reads data from an experimental flight for comparison
        """
        # check if user input flight data paths
        if self.data_file_paths is not None:
            # make sure plotter plots flight data
            self.plot_flight_data = True
            # initialize variables to keep track of flight data lengths
            min_len = 1e9
            min_len_change = False
            # extract flight data from each file
            for i, file_path in enumerate(self.data_file_paths):
                # extract data
                flight_data = []
                with open(file_path, 'r') as file:
                    for line in file:
                        data = line.split()
                        flight_data.append([float(i) for i in data])
                flight_data = np.array(flight_data)
                # keep track of the length of each flight data file
                if len(flight_data) < min_len:
                    min_len = len(flight_data)
                    if i != 0:
                        min_len_change = True
                # extract flight data
                if i == 0:
                    self.t_flight = flight_data[:,0]
                    self.t_flight = self.t_flight - self.t_flight[0]
                    self.x_flight = flight_data[:,1]
                    self.y_flight = flight_data[:,2]
                    self.z_flight = flight_data[:,3]
                    self.x_des_flight = flight_data[:,4]
                    self.y_des_flight = flight_data[:,5]
                    self.z_des_flight = flight_data[:,6]
                    self.x_err_flight = flight_data[:,7]
                    self.y_err_flight = flight_data[:,8]
                    self.z_err_flight = flight_data[:,9]
                    self.roll_flight = flight_data[:,10]
                    self.pitch_flight = flight_data[:,11]
                    self.yaw_flight = flight_data[:,12]
                    self.thrust_flight = flight_data[:,19]
                else:
                    self.x_flight[0:min_len] += flight_data[0:min_len,1]
                    self.y_flight[0:min_len] += flight_data[0:min_len,2]
                    self.z_flight[0:min_len] += flight_data[0:min_len,3]
                    self.x_des_flight[0:min_len] += flight_data[0:min_len,4]
                    self.y_des_flight[0:min_len] += flight_data[0:min_len,5]
                    self.z_des_flight[0:min_len] += flight_data[0:min_len,6]
                    self.x_err_flight[0:min_len] += flight_data[0:min_len,7]
                    self.y_err_flight[0:min_len] += flight_data[0:min_len,8]
                    self.z_err_flight[0:min_len] += flight_data[0:min_len,9]
                    self.roll_flight[0:min_len] += flight_data[0:min_len,10]
                    self.pitch_flight[0:min_len] += flight_data[0:min_len,11]
                    self.yaw_flight[0:min_len] += flight_data[0:min_len,12]
                    self.thrust_flight[0:min_len] += flight_data[0:min_len,19]
                # change length of data arrays if min_len changes
                if min_len_change:
                    self.t_flight = flight_data[:,0]
                    self.t_flight = self.t_flight - self.t_flight[0]
                    self.x_flight = self.x_flight[0:min_len]
                    self.y_flight = self.y_flight[0:min_len]
                    self.z_flight = self.z_flight[0:min_len]
                    self.x_des_flight = self.x_des_flight[0:min_len]
                    self.y_des_flight = self.y_des_flight[0:min_len]
                    self.z_des_flight = self.z_des_flight[0:min_len]
                    self.x_err_flight = self.x_err_flight[0:min_len]
                    self.y_err_flight = self.y_err_flight[0:min_len]
                    self.z_err_flight = self.z_err_flight[0:min_len]
                    self.roll_flight = self.roll_flight[0:min_len]
                    self.pitch_flight = self.pitch_flight[0:min_len]
                    self.yaw_flight = self.yaw_flight[0:min_len]
                    self.thrust_flight = self.thrust_flight[0:min_len]
                    min_len_change = False
            # average flight data values
            num_files = len(self.data_file_paths)
            self.x_flight /= num_files
            self.y_flight /= num_files
            self.z_flight /= num_files
            self.x_des_flight /= num_files
            self.y_des_flight /= num_files
            self.z_des_flight /= num_files
            self.x_err_flight /= num_files
            self.y_err_flight /= num_files
            self.z_err_flight /= num_files
            self.roll_flight /= num_files
            self.pitch_flight /= num_files
            self.yaw_flight /= num_files
            self.thrust_flight /= num_files

    def initPyBullet(self) -> None:
        """
        Initializes PyBullet for rendering the simulation
        """
        # initialize gui
        p.connect(p.GUI)#or p.DIRECT for non-graphical version
        p.setAdditionalSearchPath(pybullet_data.getDataPath()) #optionally
        p.configureDebugVisualizer(p.COV_ENABLE_GUI,0)
        # load urdf files of drones
        self.groundId = p.loadURDF("./quad_viz/urdf/ground.urdf")
        self.sim_droneID = p.loadURDF("./quad_viz/urdf/quad_model_sim.urdf")
        if self.data_file_paths is not None:
            self.flight_droneID = p.loadURDF("./quad_viz/urdf/quad_model_flight.urdf")
        # define start pose for drones
        start_pos = [self.x0, self.y0, self.z0]
        start_orn = p.getQuaternionFromEuler([self.roll0, self.pitch0, self.yaw0])
        # place drone and camera at start pose
        p.resetBasePositionAndOrientation(self.sim_droneID, start_pos, start_orn)
        if self.data_file_paths is not None:
            p.resetBasePositionAndOrientation(self.flight_droneID, start_pos, start_orn)
        p.resetDebugVisualizerCamera(1.5, -135, -30, [0, 0, 0.5])

    def drawTrajectorySegment(self, start, end, radius, color) -> None:
        """
        Draw a visual-only path segment visible in the GUI and saved frames.
        """
        start = np.asarray(start)
        direction = np.asarray(end) - start
        length = np.linalg.norm(direction)
        if not np.isfinite(length) or length < 1e-6:
            return

        # rotate the cylinder's local z axis to point along the path
        dx, dy, dz = direction
        pitch = math.atan2(math.hypot(dx, dy), dz)
        yaw = math.atan2(dy, dx)
        orientation = p.getQuaternionFromEuler([0, pitch, yaw])
        shape = p.createVisualShape(p.GEOM_CYLINDER, radius=radius, length=length, rgbaColor=color)
        p.createMultiBody(
            baseMass=0, baseVisualShapeIndex=shape,
            basePosition=start + direction / 2, baseOrientation=orientation,
        )

    def drawDesiredTrajectory(self) -> None:
        """
        Draw the full reference path before the replay starts.
        """
        if self.traj_path is not None:
            reference = np.column_stack((self.x_traj, self.y_traj, self.z_traj))
        else:
            # skip the placeholder at index zero; the controller logs its first target at t=0
            reference = np.column_stack((self.x_des_data[1:], self.y_des_data[1:], self.z_des_data[1:]))
        for start, end in zip(reference[:-1], reference[1:]):
            self.drawTrajectorySegment(start, end, 0.002, (0.10, 0.55, 1.0, 1.0))

    def renderSim(self) -> None:
        """
        Renders the current iteration of the simulation using PyBullet
        """
        # initialize pybullet
        self.initPyBullet()
        if self.render_trajectories:
            self.drawDesiredTrajectory()
            trail_start = [self.x_data[0], self.y_data[0], self.z_data[0]]
            trail_stride = max(1, round(1 / (self.fps * self.delta_t)))
        # delete images from previous video if saving new ones
        if self.save_render_imgs:
            print('--------------------------------------------------------------------\nRemoving previous img files...')
            for file in os.listdir(self.img_dir):
                os.remove(os.path.join(self.img_dir, file))
            print('--------------------------------------------------------------------\nWriting Image:')
        # render each iteration of simulation
        self.num_frames = 0
        camera_target = np.array([0, 0, 0])
        for i in range(len(self.x_data)):
            # get index of current flight data
            if self.data_file_paths is not None:
                fi = int( i * (len(self.x_flight)/len(self.x_data)) )
            # get position and orientation for each drone model
            sim_drone_pos = [self.x_data[i], self.y_data[i], self.z_data[i]]
            sim_drone_rpy = [self.roll_data[i], self.pitch_data[i], self.yaw_data[i]]
            if self.data_file_paths is not None:
                flight_drone_pos = [self.x_flight[fi], self.y_flight[fi], self.z_flight[fi]]
                flight_drone_rpy = [self.roll_flight[fi], self.pitch_flight[fi], self.yaw_flight[fi]]
            # set position, orientation
            p.resetBasePositionAndOrientation(self.sim_droneID, sim_drone_pos, p.getQuaternionFromEuler(sim_drone_rpy))
            # extend the simulated trail at the video frame rate, including the final point
            if self.render_trajectories and i > 0 and (i % trail_stride == 0 or i == len(self.x_data) - 1):
                self.drawTrajectorySegment(trail_start, sim_drone_pos, 0.003, (1.0, 0.45, 0.05, 1.0))
                trail_start = sim_drone_pos
            if self.data_file_paths is not None:
                p.resetBasePositionAndOrientation(self.flight_droneID, flight_drone_pos, p.getQuaternionFromEuler(flight_drone_rpy))
            # filter drone movement and set position of camera
            camera_target = (0.01)*np.array(sim_drone_pos) + (1-0.01)*camera_target
            p.resetDebugVisualizerCamera(0.75, -135, -35, camera_target)     # distance, yaw, pitch, target
            # delay next iteration by delta_t for live rendering if not capturing images
            if not self.save_render_imgs:
                time.sleep(self.delta_t-0.0002)
            # take a screenshot for desired fps
            if self.save_render_imgs and self.delta_t * i > self.num_frames*(1/self.fps):
                # print progress bar
                sys.stdout.write(f"\r\t{self.num_frames}/{int(self.fps*self.t_final)}")
                sys.stdout.flush()
                # define image size and camera position for image
                width = 1920
                height = 1080
                view_matrix = p.computeViewMatrixFromYawPitchRoll(
                    cameraTargetPosition=camera_target,
                    distance=1,
                    yaw=-135,
                    pitch=-35,
                    roll=0,
                    upAxisIndex=2
                )
                proj_matrix = p.computeProjectionMatrixFOV(
                    fov=60,
                    aspect=width/height,
                    nearVal=0.1,
                    farVal=100.0
                )
                # capture image of pybullet gui
                images = p.getCameraImage(
                    width,
                    height,
                    view_matrix,
                    proj_matrix,
                    shadow=True,
                    renderer=p.ER_BULLET_HARDWARE_OPENGL
                )
                # process image from rgba to bgr for cv2
                rgb_array = np.reshape(images[2], (height, width, 4))
                rgb_array = rgb_array[:, :, :3]
                r, g, b = cv2.split(rgb_array)
                bgr_array = np.copy(rgb_array)
                bgr_array[:,:,0] = b
                bgr_array[:,:,2] = r
                # save image
                cv2.imwrite(f"{self.img_dir}/frame{str(self.num_frames).zfill(len(str(int(self.fps*self.t_final))))}.png", bgr_array)
                self.num_frames += 1
        # disconnect from pybullet and save images to a video
        print()
        p.disconnect()
        if self.save_render_imgs:
            viditizer(self.img_dir, self.vid_name, self.fps)

    def plotSimulation(self) -> None:
        """
        Prints several figures showing simulation data
        """
        # create time vector
        t = np.linspace(0, self.t_final, len(self.x_data))
        # handle missing flight data
        if not self.plot_flight_data:
            self.x_flight = [0]
            self.y_flight = [0]
            self.z_flight = [0]
            self.roll_flight = [0]
            self.pitch_flight = [0]
            self.yaw_flight = [0]
        # x, y, z data
        # x
        fig, ax = plt.subplots(3)
        ax[0].plot(t, np.add(self.x_des_data, self.x_flight[0]), 'k--', label='des')
        ax[0].plot(t, np.add(self.x_data, self.x_flight[0]), label='sim', alpha=0.75)
        if self.plot_flight_data:
            ax[0].plot(self.t_flight, self.x_flight, 'r', label='exp')
        ax[0].set_ylabel('x[m]')
        ax[0].legend()
        # ax[0].set_ylim(0, 5)
        # y
        ax[1].plot(t, np.add(self.y_des_data, self.y_flight[0]), 'r--', label='des')
        ax[1].plot(t, np.add(self.y_data,self.y_flight[0]), label='sim', alpha=0.75)
        if self.plot_flight_data:
            ax[1].plot(self.t_flight, self.y_flight, 'r', label='exp')
        ax[1].set_ylabel('y[m]')
        ax[1].legend()
        # ax[1].set_ylim(0, 5)
        # z
        ax[2].plot(t, self.z_des_data, 'r--', label='des')
        ax[2].plot(t, self.z_data, label='sim', alpha=0.75)
        if self.plot_flight_data:
            ax[2].plot(self.t_flight, self.z_flight, 'r', label='exp')
        ax[2].set_ylabel('z[m]')
        ax[2].set_xlabel('t[s]')
        ax[2].legend()
        # ax[2].set_ylim(0, 5)
        # roll, pitch, yaw data
        # roll
        fig, ax = plt.subplots(3)
        ax[0].plot(t, np.array(self.roll_des_data)*180/np.pi+self.roll_flight[0], 'r--', label='sim des')
        ax[0].plot(t, np.array(self.roll_data)*180/np.pi+self.roll_flight[0], label='sim', alpha=0.75)
        if self.plot_flight_data:
            ax[0].plot(self.t_flight, self.roll_flight*180/np.pi, 'r', label='exp')
        ax[0].set_ylabel('roll[°]')
        ax[0].legend()
        # ax[0].set_ylim(0, 5)
        # pitch
        ax[1].plot(t, np.array(self.pitch_des_data)*180/np.pi+self.pitch_flight[0], 'r--', label='sim des')
        ax[1].plot(t, np.array(self.pitch_data)*180/np.pi+self.pitch_flight[0], label='sim', alpha=0.75)
        if self.plot_flight_data:
            ax[1].plot(self.t_flight, self.pitch_flight*180/np.pi, 'r', label='exp')
        ax[1].set_ylabel('pitch[°]')
        ax[1].legend()
        # ax[1].set_ylim(0, 5)
        # yaw
        ax[2].plot(t, np.array(self.yaw_des_data)*180/np.pi+self.yaw_flight[0], 'r--', label='des')
        ax[2].plot(t, np.array(self.yaw_data)*180/np.pi+self.yaw_flight[0], label='sim', alpha=0.75)
        if self.plot_flight_data:
            ax[2].plot(self.t_flight, self.yaw_flight*180/np.pi, 'r', label='exp')
        ax[2].set_ylabel('yaw[°]')
        ax[2].set_xlabel('t[s]')
        ax[2].legend()
        # ax[2].set_ylim(0, 5)
        # motor commands
        fig, ax = plt.subplots(2, 2)
        ax[0,0].plot(t, [cmds[0] for cmds in self.motor_cmds])
        ax[0,0].set_ylabel('M1')
        ax[0,0].set_xlabel('t[s]')
        ax[0,1].plot(t, [cmds[1] for cmds in self.motor_cmds])
        ax[0,1].set_ylabel('M2')
        ax[0,1].set_xlabel('t[s]')
        ax[1,0].plot(t, [cmds[2] for cmds in self.motor_cmds])
        ax[1,0].set_ylabel('M3')
        ax[1,0].set_xlabel('t[s]')
        ax[1,1].plot(t, [cmds[3] for cmds in self.motor_cmds])
        ax[1,1].set_ylabel('M4')
        ax[1,1].set_xlabel('t[s]')
        # thrust setpoints
        fig, ax = plt.subplots(1)
        ax.plot(t, self.thrust_data, label='sim')
        if self.plot_flight_data:
            ax.plot(self.t_flight, self.thrust_flight, label='exp')
        ax.set_ylabel('thrust')
        ax.set_xlabel('t')
        ax.legend()
        plt.show()
