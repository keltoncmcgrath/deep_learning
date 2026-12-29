import torch
import numpy as np
import matplotlib.pyplot as plt
from validation.plot_covariance import confidence_ellipse


#########################################################################################################################
# MIXTURE DENSITY NETWORK SISO VALIDATION
#########################################################################################################################
def mdn_siso(model, validation_loader, x_data, y_data, loss_data):
    '''
    Tests the model using the validation data set, plotting import information
    
    Args:
        model: PyTorch nn model
        validation_loader: PyTorch data loader for validation data
        x_data: synthetic x data
        y_data: synthetic y data
        loss_data: loss data from training
        
    Returns:
        Plots of predicted gaussians, and sampled data from those gaussians
    '''
    
    #----------------------------------------------------- Prediction ------------------------------------------------------#
    # compute predictions for each x,y validation pair
    xv, yv = validation_loader.dataset[:]
    alpha, mu, sigma_inv = model(xv.to(torch.float32))
    # create containers for sorted data
    mu_sorted = np.zeros(mu.shape)
    sigma_inv_sorted = np.zeros(sigma_inv.shape)
    alpha_sorted = np.zeros(alpha.shape)
    # compute sorted indices and sort by x
    idx = np.argsort(xv.flatten())
    xv_sorted = xv.flatten()[idx]
    # sort and plot data
    fig, ax = plt.subplots(2, 1)
    colors = ['b', 'r', 'g', 'c']
    ax[0].scatter(xv, yv, alpha=0.5, label='noisy validation data')
    for i in range(model.num_gauss):
        # sort data
        mu_sorted[:,i] = mu.detach().numpy()[:,i][idx]
        sigma_inv_sorted[:,i] = sigma_inv.detach().numpy()[:,i].flatten()[idx].reshape(sigma_inv_sorted[:,i].shape)
        alpha_sorted[:,i] = alpha.detach().numpy()[:,i][idx]
        # compute plus/minus sigma
        plus_sigma = mu_sorted[:,i].flatten() + np.sqrt(sigma_inv_sorted[:,i].flatten()**(-1))
        minus_sigma = mu_sorted[:,i].flatten() - np.sqrt(sigma_inv_sorted[:,i].flatten()**(-1))
        # plot predicted distributions
        ax[0].plot(xv_sorted, mu_sorted[:,i], color=colors[i], label=f'Mean/STD {i}')
        ax[0].fill_between(xv_sorted, minus_sigma, plus_sigma, color=colors[i], alpha=0.25)
        ax[1].plot(xv_sorted, alpha_sorted[:,i], color=colors[i], label=f'Alpha {i}')
    # plot settings
    period = 5
    ax[0].set_ylim((-period-0.25*period, period+0.25*period))
    ax[0].set_title(f'{model.num_gauss} Component MDN GMM Prediction for Inverse Sine')
    ax[0].set_ylabel('output')
    ax[0].legend()
    ax[1].set_xlabel('input')
    ax[1].set_ylabel('mixing coeff.')
    ax[1].legend()
    #------------------------------------------------------- Sample --------------------------------------------------------#
    # sample from each predicted distribution
    num_samples = 10
    mu = mu.reshape((mu.shape[0], mu.shape[1], 1))
    mix_dist = torch.distributions.Categorical(probs=alpha)
    norm_dist = torch.distributions.MultivariateNormal(mu, precision_matrix=sigma_inv)
    gmm = torch.distributions.MixtureSameFamily(mix_dist, norm_dist)
    samples = gmm.sample(sample_shape=torch.Size([num_samples]))
    # plot samples
    plt.figure()
    plt.plot(x_data, y_data, color="#149947", lw=4, label='ground truth')
    for i in range(len(samples)):
        if i == 0:
            plt.scatter(xv, samples[i], alpha=0.5, color="#146EAA", label='predicted output')
        else:
            plt.scatter(xv, samples[i], alpha=0.5, color="#146EAA")
    plt.title(f'{model.num_gauss} Component GMM Sampled Data')
    plt.ylabel('output')
    plt.xlabel('input')
    plt.legend()
    # plot loss
    plt.figure()
    plt.plot(loss_data)
    plt.title(f'{model.num_gauss} Component MDN Loss Trend')
    plt.ylabel('loss')
    plt.xlabel('epoch')
    
    
#########################################################################################################################
# MIXTURE DENSITY NETWORK MIMO VALIDATION
#########################################################################################################################
def mdn_mimo(model, robot_params, loss_data):
    '''
    Tests the model using the validation data set, plotting import information
    
    Args:
        model: PyTorch nn model
        robot_params: Link lengths of robot
        loss_data: mean loss evaluated at each epoch
        
    Returns:
        Plots of predicted gaussians, and sampled data from those gaussians
    ''' 
    # index out link lengths
    L1 = robot_params[0]
    L2 = robot_params[1]
    #------------------------------------------------- Test Trajectory -------------------------------------------------#
    # create circle trajectory
    n = 1000
    r = 2.5
    theta = torch.linspace(0, 2*torch.pi, n)
    x_traj = r * torch.cos(theta)
    y_traj = r * torch.sin(theta)
    # x_traj = torch.ones(n)
    # y_traj = torch.linspace(2, -2, n)
    traj = torch.stack((x_traj, y_traj), axis=1)
    # get joint angle distribution from MDN
    theta_dist = model.forward(traj)
    alpha = theta_dist[0].detach().numpy()
    mu = theta_dist[1].detach().numpy()
    sigma_inv = theta_dist[2].detach().numpy()
    # compute the first set of angles
    c1 = mu[:,0][:,0]
    s1 = mu[:,0][:,1]
    c2 = mu[:,0][:,2]
    s2 = mu[:,0][:,3]
    joint_angles1 = np.array([np.arctan2(s1,c1), np.arctan2(s2,c2)])
    # compute the second set of angles
    c1 = mu[:,1][:,0]
    s1 = mu[:,1][:,1]
    c2 = mu[:,1][:,2]
    s2 = mu[:,1][:,3]
    joint_angles2 = np.array([np.arctan2(s1,c1), np.arctan2(s2,c2)])
    # construct MDN trajectory from first set of joint angles
    x_mdn1 = L1*np.cos(joint_angles1[0]) + L2*np.cos(joint_angles1[0]+joint_angles1[1])
    y_mdn1 = L1*np.sin(joint_angles1[0]) + L2*np.sin(joint_angles1[0]+joint_angles1[1])
    # construct MDN trajectory from second set of joint angles
    x_mdn2 = L1*np.cos(joint_angles2[0]) + L2*np.cos(joint_angles2[0]+joint_angles2[1])
    y_mdn2 = L1*np.sin(joint_angles2[0]) + L2*np.sin(joint_angles2[0]+joint_angles2[1])
    # find trajectory errors
    err1 = np.sqrt((x_traj-x_mdn1)**2 + (y_traj-y_mdn1)**2)
    err2 = np.sqrt((x_traj-x_mdn2)**2 + (y_traj-y_mdn2)**2)
    # sort data for plotting
    solutions = [
        (x_mdn1, y_mdn1, joint_angles1, err1, "Solution 1"),
        (x_mdn2, y_mdn2, joint_angles2, err2, "Solution 2"),
    ]
    # plot
    fig, axs = plt.subplots(2, 3)
    plt.tight_layout()
    for row, (x_mdn, y_mdn, joint_angles, err, label) in enumerate(solutions):
        # plot trajectories
        ax_traj = axs[row, 0]
        ax_traj.plot(x_traj, y_traj, '--', color="#149947", label='desired')
        ax_traj.plot(x_mdn, y_mdn, color="#2781D4", label='predicted')
        ax_traj.set_title(f'{label}: End-Effector Trajectory')
        ax_traj.set_xlabel('x')
        ax_traj.set_ylabel('y')
        ax_traj.axis('equal')
        ax_traj.legend()
        # plot joint angles
        ax_angles = axs[row, 1]
        ax_angles.plot(joint_angles[0], label='theta1')
        ax_angles.plot(joint_angles[1], label='theta2')
        ax_angles.set_title(f'{label}: Predicted Joint Angles')
        ax_angles.set_xlabel('trajectory step')
        ax_angles.set_ylabel('angle [rad]')
        ax_angles.legend()
        # plot trajectory errors
        ax_err = axs[row, 2]
        ax_err.plot(err)
        ax_err.set_title(f'{label}: Trajectory Error')
        ax_err.set_xlabel('trajectory step')
        ax_err.set_ylabel('error')
    #------------------------------------------------ Plot Loss Trend --------------------------------------------------#
    plt.figure()
    plt.plot(loss_data)
    plt.title('MDN Loss Trend (MIMO)')
    plt.ylabel('loss')
    plt.xlabel('epoch')
    
    
#########################################################################################################################
# DETERMINISTIC NETWORK VALIDATION
#########################################################################################################################
def deterministic(model, validation_loader, x_data, y_data, loss_data):
    '''
    Tests the model using the validation data set
    
    Args:
        model: PyTorch nn model
        validation_loader: PyTorch data loader for validation data
        x_data: synthetic x data
        y_data: synthetic y data
        loss_data: loss data from training
        
    Returns:
        Plot of predicted output values
    '''
    
    # compute predictions for each x,y validation pair
    xv, yv = validation_loader.dataset[:]
    y_predict = model(xv.to(torch.float32))
    # create containers for sorted data
    y_predict_sorted = np.zeros(y_predict.shape)
    # sort validation data
    idx = np.argsort(xv.flatten())
    xv_sorted = xv.flatten()[idx]
    y_predict_sorted = y_predict.detach().numpy()[idx]
    # plot data
    plt.figure()
    plt.scatter(xv, yv, alpha=0.5, label='noisy validation data')
    plt.plot(x_data, y_data, color='#149947', lw=2, label='ground truth')
    plt.plot(xv_sorted, y_predict_sorted, color='r', label='prediction')
    # plot settings
    plt.title('Deterministic Network Prediction of Inverse Sine')
    plt.xlabel('input')
    plt.ylabel('output')
    plt.legend()
    plt.figure()
    # plot loss
    plt.plot(loss_data)
    plt.title('Deterministic Network Loss Trend')
    plt.ylabel('loss')
    plt.xlabel('epoch')
