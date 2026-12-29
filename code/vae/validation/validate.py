import torch
import numpy as np
import matplotlib.pyplot as plt


def cvae(models, x_range, mag, period, loss_data):
    '''
    Code to validate the conditional variational autoencoder
    
    Args:
        models: prior, encoder, and decoder NN models
        x_range: range of inputs to create data
        mag: magnitude used to create data
        period: period used to create data
    '''
    #-------------------- SAMPLE DATA RECONSTRUCTION --------------------------------------------------------------------
    # extract models
    prior, encoder, decoder = models
    # generate conditions (inputs)
    n = 1000
    x = torch.linspace(*x_range, n).reshape((n,1))
    # sample latent space
    z_mean, z_var = prior(x)
    z = torch.normal(z_mean, torch.sqrt(z_var))
    # decode latent variable
    y_mean, y_var = decoder(torch.cat([x, z], dim=-1))
    # sample output points
    dist = torch.distributions.Normal(y_mean.detach(), np.sqrt(y_var.detach()))
    y_decoder = dist.sample()
    # reconstruct ground truth
    y_plus = mag*np.sin(2*np.pi/period*x)
    y_minus = -mag*np.sin(2*np.pi/period*x)
    # plot validation
    plt.figure()
    plt.scatter(x.numpy(), y_decoder.numpy(), label='sampled vae output')
    plt.plot(x, y_plus, linestyle='--', color="#27B15B", linewidth=3, label='ground truth')
    plt.plot(x, y_minus, linestyle='--', color="#27B15B", linewidth=3)
    plt.title('VAE Inference Validation')
    plt.xlabel('condition')
    plt.ylabel('output')
    plt.legend()
    #-------------------- COMPARE DECODER DISTRIBUTION AT PEAKS ---------------------------------------------------------
    # input values at peaks
    x_peaks = torch.tensor([[-1., -1., -1., -1., 1., 1., 1., 1.]]).T
    # define z values to try
    z_peaks = torch.tensor([[-5., -1., 1., 5., -5., -1., 1., 5.]]).T
    # predict using decoder
    y_peak_mean, y_peak_var = encoder(torch.cat([x_peaks, z_peaks], dim=-1))
    # sample from decoder predicted distribution
    dist = torch.distributions.Normal(y_peak_mean.detach(), np.sqrt(y_peak_var.detach()))
    y_peaks = dist.sample()
    # print resultsy_peak_mean, y_peak_var = decoder(torch.cat([x_peaks, z_peaks]))
    print('Validating CVAE:')
    for x, z, ym, yv in zip(x_peaks, z_peaks, y_peak_mean, y_peak_var):
            print(f'x: {x[0]}      z:{z[0]}      y_mean: {ym[0]}      y_var: {yv[0]}')
    #-------------------- TRAINING LOSS ---------------------------------------------------------------------------------
    # extract losses
    loss = loss_data[:,0]
    reconstruction_loss = loss_data[:,1]
    kl_divergence_loss = loss_data[:,2]
    # plot losses
    plt.figure()
    plt.plot(loss, label='total loss')
    plt.plot(reconstruction_loss, color="#E64040", label='reconstruction loss')
    plt.plot(kl_divergence_loss, color="#2D9956", label='kl divergence loss')
    plt.title('Loss Trend')
    plt.ylabel('loss')
    plt.xlabel('epoch')
    plt.legend()
    
def robot_cvae(models, L, forward_kinematics, loss_data):
    '''
    Code to validate the conditional variational autoencoder
    
    Args:
        models: prior, encoder, and decoder NN models
        x_range: range of inputs to create data
        mag: magnitude used to create data
        period: period used to create data
    '''
    #-------------------- VALIDATE TEST TRAJECTORY ----------------------------------------------------------------------
    # extract models
    prior, encoder, decoder = models
    # define desired position
    # theta_des = torch.tensor([[0.25, 1.0, -0.5]])
    # theta_cos_sin_des = torch.tensor([torch.cos(theta_des[0][0]), torch.sin(theta_des[0][0]), torch.cos(theta_des[0][1]), torch.sin(theta_des[0][1]), torch.cos(theta_des[0][2]), torch.sin(theta_des[0][2])])
    # pos_des = torch.tensor(forward_kinematics(theta_des, L).T)
    pos_des = torch.tensor([[1.5, 1.5]])
    # pos_des = torch.tensor([[-1.5, 1.3]])
    # generate joint angle samples
    n = 3
    joint_angles = []
    for i in range(n):
        # generate latent vairable distribution
        z_mean, z_var = prior(pos_des)
        z = torch.normal(z_mean.flatten(), torch.sqrt(z_var.flatten()))
        # generate joint angles
        sin_cos_thetas_mean, sin_cos_thetas_var = decoder(torch.cat((pos_des[0], z), dim=-1))
        sin_cos_thetas_mean = sin_cos_thetas_mean.detach()
        theta1 = np.atan2(sin_cos_thetas_mean[1], sin_cos_thetas_mean[0])
        theta2 = np.atan2(sin_cos_thetas_mean[3], sin_cos_thetas_mean[2])
        theta3 = np.atan2(sin_cos_thetas_mean[5], sin_cos_thetas_mean[4])
        joint_angles.append([theta1, theta2, theta3])
    joint_angles = np.array(joint_angles)
    '''
    # used for debug (test encoder generated angles to see if they perform better than prior estimated ones)
    joint_angles_encoder = []
    for i in range(n):
        # generate latent vairable distribution
        z_mean, z_var = encoder(torch.cat((pos_des[0], theta_cos_sin_des)))
        z = torch.normal(z_mean.flatten(), torch.sqrt(z_var.flatten()))
        # generate joint angles
        sin_cos_thetas_mean, sin_cos_thetas_var = decoder(torch.cat((pos_des[0], z), dim=-1))
        sin_cos_thetas_mean = sin_cos_thetas_mean.detach()
        theta1 = np.atan2(sin_cos_thetas_mean[1], sin_cos_thetas_mean[0])
        theta2 = np.atan2(sin_cos_thetas_mean[3], sin_cos_thetas_mean[2])
        theta3 = np.atan2(sin_cos_thetas_mean[5], sin_cos_thetas_mean[4])
        joint_angles_encoder.append([theta1, theta2, theta3])
    joint_angles_encoder = np.array(joint_angles_encoder)
    '''
    # compute positions resultant from generated joint angles
    positions = forward_kinematics(joint_angles, L)
    # compute position errors
    errors = np.array([pos_des[0]-positions[:,i] for i in range(n)])
    error_norms = np.linalg.norm(errors, axis=1)
    best_idx = np.argmin(error_norms)
    # create figure
    # fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    fig, ax = plt.subplots(figsize=(7, 7))
    
    def link_kinematics(angles, lengths):
        """Return x,y coordinates of base, joints, and end effector."""
        absolute_angles = np.cumsum(angles)
        x = np.r_[0, np.cumsum(lengths * np.cos(absolute_angles))]
        y = np.r_[0, np.cumsum(lengths * np.sin(absolute_angles))]
        return x, y
    
    colors = ["#BD3939", "#4362C9", "#AA9A0C"]
    for i, angles in enumerate(joint_angles):
        x, y = link_kinematics(angles, L)
        # Plot links and joints
        ax.plot(x, y, '-o', color=colors[i], linewidth=2, markersize=6, label=f"Configuration {i+1}")
        # Highlight end effector
        ax.plot(x[-1], y[-1], 'o', color=colors[i], markersize=13)
        print(f"Configuration {i+1}: "f"End effector = ({x[-1]:.4f}, {y[-1]:.4f})")
    # Plot common base and target
    ax.plot(0, 0, 'ks', markersize=10, label="Base")
    ax.scatter(*pos_des[0], marker="*", s=180, color="green", label="Target", zorder=5)
    # format
    reach = np.sum(L)
    ax.set_xlim(-reach, reach)
    ax.set_ylim(-reach, reach)
    ax.set_aspect('equal')
    ax.set_xlabel("X position")
    ax.set_ylabel("Y position")
    ax.set_title("3-DOF Planar Robot Configurations")
    ax.grid(True)
    ax.legend()
    plt.tight_layout()
    
    
    #-------------------- TRAINING LOSS ---------------------------------------------------------------------------------
    # extract losses
    loss = loss_data[:,0]
    reconstruction_loss = loss_data[:,1]
    kl_divergence_loss = loss_data[:,2]
    # plot losses
    plt.figure()
    plt.plot(loss, label='total loss')
    plt.plot(reconstruction_loss, color="#E64040", label='reconstruction loss')
    plt.plot(kl_divergence_loss, color="#2D9956", label='kl divergence loss')
    plt.title('Loss Trend')
    plt.ylabel('loss')
    plt.xlabel('epoch')
    plt.legend()