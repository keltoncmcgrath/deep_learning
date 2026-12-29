import torch
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D


#########################################################################################################################
# CONDITIONAL GAUSSIAN MIXTURE VALIDATION
#########################################################################################################################
def multi_gauss(model, training_loader, num_components, num_samples, num_steps, seed, loss_data):
    '''
    Plot conditional sample trajectories, training data, and loss

    Args:
        model: trained conditional flow matching velocity network
        training_loader: loader of component indices and Gaussian mixture samples
        num_components: number of Gaussian mixture components
        num_samples: number of samples generated for each condition
        num_steps: number of Euler integration steps
        seed: rng seed for validation sampling
        loss_data: mean training loss for each epoch
    '''
    # check validation parameters and extract model device
    if num_samples <= 0 or num_steps <= 0:
        raise ValueError('Validation sample and step counts must be positive')
    device = next(model.parameters()).device
    dtype = next(model.parameters()).dtype
    generator = torch.Generator().manual_seed(seed)
    # collect training data from the loader
    batches = list(training_loader)
    conditions = torch.cat([batch[0] for batch in batches])
    data = torch.cat([batch[1] for batch in batches])
    # create combined trajectory plot
    trajectory_fig, trajectory_ax = plt.subplots()
    colors = plt.get_cmap('hsv')
    condition_handles = []
    # put model into evaluation mode
    model.eval()
    with torch.no_grad():
        for component in range(num_components):
            #-------------------- Generate Conditional Samples ---------------------------------------------------------
            # select training samples belonging to this condition
            component_data = data[conditions == component]
            if len(component_data) == 0:
                print(f'No training data for condition {component}.')
            color = colors(component/num_components)
            # sample standard normal starting points and encode condition
            x = torch.randn((num_samples, 2), generator=generator).to(device=device, dtype=dtype)
            labels = torch.full((num_samples,), component, device=device, dtype=torch.long)
            one_hot = F.one_hot(labels, num_classes=num_components).to(dtype=dtype)
            # integrate predicted velocity from time zero to one
            trajectory = [x.cpu()]
            for step in range(num_steps):
                time = torch.full((num_samples, 1), step/num_steps, device=device, dtype=dtype)
                x = x + model(x, time, one_hot)/num_steps
                trajectory.append(x.cpu())
            # plot training data beneath the complete Euler trajectories
            trajectory_ax.scatter(component_data[:, 0], component_data[:, 1], s=10, alpha=0.3, color=color, zorder=1)
            paths = torch.stack(trajectory, dim=1).numpy()
            trajectory_ax.add_collection(LineCollection(paths, colors=[color], linewidths=0.5, alpha=0.15, zorder=2))
            condition_handles.append(Line2D([0], [0], color=color, label=f'Condition {component}'))
    # format combined trajectory plot
    trajectory_ax.autoscale()
    trajectory_ax.set_title('Conditional Flow Matching Trajectories')
    trajectory_ax.set_xlabel('x')
    trajectory_ax.set_ylabel('y')
    trajectory_ax.set_aspect('equal', adjustable='datalim')
    trajectory_ax.legend(handles=condition_handles + [
        Line2D([0], [0], marker='o', color='gray', linestyle='None', label='Training data'),
        Line2D([0], [0], color='gray', label='Sample trajectory (t=0 to t=1)')
    ])
    #-------------------- Training Loss ---------------------------------------------------------------------------------
    # plot mean training loss over epochs
    plt.figure()
    plt.plot(range(1, len(loss_data) + 1), loss_data, label='training loss')
    plt.title('Loss Trend')
    plt.xlabel('epoch')
    plt.ylabel('loss')
    plt.legend()


#########################################################################################################################
# INVERSE KINEMATICS VALIDATION
#########################################################################################################################
def inverse_kinematics(model, L, target, num_samples, num_steps, seed, loss_data):
    '''
    Sample and plot robot arm configurations for a desired end-effector position

    Args:
        model: trained conditional flow matching velocity network
        L: lengths of the three robot arm links
        target: desired x and y position
        num_samples: number of robot configurations to generate
        num_steps: number of Euler integration steps
        seed: rng seed for validation sampling
        loss_data: mean training loss for each epoch
    '''
    # check validation parameters
    target = np.asarray(target, dtype=float)
    if target.shape != (2,) or not np.all(np.isfinite(target)):
        raise ValueError('Target must contain two finite position coordinates')
    if num_samples <= 0 or num_steps <= 0:
        raise ValueError('Validation sample and step counts must be positive')
    # extract model device and create seeded generator
    device = next(model.parameters()).device
    dtype = next(model.parameters()).dtype
    generator = torch.Generator().manual_seed(seed)
    model.eval()
    #-------------------- Sample Robot Configurations ------------------------------------------------------------------
    with torch.no_grad():
        # sample standard normal starting points and repeat the desired position
        x = torch.randn((num_samples, 6), generator=generator).to(device=device, dtype=dtype)
        condition = torch.as_tensor(target, device=device, dtype=dtype).reshape(1, 2).expand(num_samples, -1)
        # integrate predicted velocity from time zero to one
        for step in range(num_steps):
            time = torch.full((num_samples, 1), step/num_steps, device=device, dtype=dtype)
            x = x + model(x, time, condition)/num_steps
        # recover joint angles from generated cosine and sine pairs
        angles = torch.atan2(x[:, 1::2], x[:, 0::2]).cpu().numpy()
    #-------------------- Plot Robot Configurations --------------------------------------------------------------------
    L = np.asarray(L, dtype=float)
    fig, ax = plt.subplots(figsize=(7, 7))
    colors = plt.get_cmap('hsv')
    for i, joint_angles in enumerate(angles):
        # compute positions of the base, joints, and end effector
        link_angles = np.cumsum(joint_angles)
        x_positions = np.r_[0, np.cumsum(L*np.cos(link_angles))]
        y_positions = np.r_[0, np.cumsum(L*np.sin(link_angles))]
        error = np.linalg.norm(np.array([x_positions[-1], y_positions[-1]]) - target)
        # plot links and report end-effector error
        ax.plot(x_positions, y_positions, '-o', color=colors(i/num_samples), label=f'Configuration {i+1} (error: {error:.2f})')
        print(f'Configuration {i+1}: end effector = ({x_positions[-1]:.4f}, {y_positions[-1]:.4f}), error = {error:.4f}')
    # plot target and format axes
    ax.scatter(*target, marker='*', s=180, color='green', label='Target', zorder=5)
    reach = np.sum(L)
    ax.set_xlim(min(-reach, target[0] - 0.2), max(reach, target[0] + 0.2))
    ax.set_ylim(min(-reach, target[1] - 0.2), max(reach, target[1] + 0.2))
    ax.set_aspect('equal')
    ax.set_xlabel('x position')
    ax.set_ylabel('y position')
    ax.set_title('Sampled 3-Link Robot Configurations')
    ax.grid(True)
    ax.legend()
    #-------------------- Training Loss ---------------------------------------------------------------------------------
    plt.figure()
    plt.plot(range(1, len(loss_data) + 1), loss_data, label='training loss')
    plt.title('Robot Flow Matching Loss Trend')
    plt.xlabel('epoch')
    plt.ylabel('loss')
    plt.legend()
