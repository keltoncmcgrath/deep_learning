import torch
import numpy as np
import matplotlib.pyplot as plt


#########################################################################################################################
# CONTROL PNN VALIDATION
#########################################################################################################################
def single_pnn(model, train_dl, test_ds, loss_data):
    '''
    Validation plots and code for the MC Dropout ensemble
    
    Args:
        model: mc dropout model
        test_ds: test data set
        loss_data: loss data from training
    '''
    # turn off dropout by putting model into eval mode
    model.eval()
    #-------------------- Mean and Variance Trends ----------------------------------------------------------------------
    # extract test xy pairs
    xv = test_ds.x_data
    yv = test_ds.y_data
    # extract and sort train xy pairs
    xt, yt = train_dl.dataset[:]
    # predict
    mean, var = model(xv)
    mean = mean.detach()
    var = var.detach()
    std = torch.sqrt(var)
    # compute plus/minus std
    plus_std = mean.flatten() + std.flatten()
    minus_std = mean.flatten() - std.flatten()
    # plot predicted distributions against test data
    plt.figure()
    plt.scatter(xt, yt, label='training data')
    plt.plot(xv, yv, color="#0EB144", label='ground truth')
    plt.plot(xv, mean, color="#D85050", label='pred. mean')
    plt.fill_between(xv.flatten(), minus_std, plus_std, color="#D85050", alpha=0.25, label='pred. std')
    plt.title('Single Network Prediction')
    plt.xlabel('input')
    plt.ylabel('output')
    plt.legend()
    #-------------------- Loss Trends -----------------------------------------------------------------------------------
    # plot loss data
    plt.figure()
    plt.plot(loss_data)
    plt.title('Training Loss for Single Network')
    plt.xlabel('epoch')
    plt.ylabel('loss')
    
    
#########################################################################################################################
# MC DROPOUT VALIDATION
#########################################################################################################################
def mc_dropout(model, T, train_dl, test_ds, loss_data):
    '''
    Validation plots and code for the MC Dropout ensemble
    
    Args:
        model: mc dropout model
        T: number of evaluations to perform for MC dropout
        test_ds: test data set
        loss_data: loss data from training
    '''
    # enable dropout by putting model in train mode
    model.train()
    #-------------------- Mean and Variance Trends ----------------------------------------------------------------------
    # extract test xy pairs
    xv = test_ds.x_data
    yv = test_ds.y_data
    # extract and sort train xy pairs
    xt, yt = train_dl.dataset[:]
    # predict
    means = torch.zeros((len(xv), T))
    vars = torch.zeros_like(means)
    for i in range(T):
        mean, var = model(xv)
        means[:,i] = mean.detach().flatten()
        vars[:,i] = var.detach().flatten()
    # average predictions
    mean_mc = means.mean(1)
    aleatoric = vars.mean(1)
    epistemic = means.var(1)
    if epistemic.isnan().any(): epistemic = torch.zeros_like(epistemic)
    var_mc = aleatoric + epistemic
    std_mc = var_mc ** (1/2)
    # compute plus/minus std
    plus_std = mean_mc.flatten() + std_mc.flatten()
    minus_std = mean_mc.flatten() - std_mc.flatten()
    # plot predicted distributions against test data
    plt.figure(layout='constrained')
    plt.subplot(2, 1, 1)
    plt.scatter(xt, yt, color="#3F8BF0", label='training data')
    plt.plot(xv, yv, color="#0EB144", label='ground truth')
    plt.plot(xv, mean_mc, color="#EB2C2C", label='pred. mean')
    plt.fill_between(xv.flatten(), minus_std, plus_std, color="#EB2C2C", alpha=0.4, label='pred. std')
    plt.title('MC Dropout Prediction (T=100)')
    plt.ylabel('output')
    plt.legend()
    # plot uncertainty trends
    plt.subplot(2, 1, 2)
    plt.vlines([-3, 3], min(min(aleatoric),min(epistemic)), max(max(aleatoric),max(epistemic)), linestyles='--', colors='#3F8BF0', label='data range')
    plt.plot(xv, epistemic, color="#EC6C9D", label='epistemic')
    plt.plot(xv, aleatoric, color="#EE9219", label='aleatoric')
    plt.title('Uncertainty Trend')
    plt.xlabel('input')
    plt.ylabel('variance')
    plt.legend()
    #-------------------- Loss Trends -----------------------------------------------------------------------------------
    # plot loss data
    plt.figure()
    plt.plot(loss_data)
    plt.title('Training Loss for MC Dropout')
    plt.xlabel('epoch')
    plt.ylabel('loss')
    
#########################################################################################################################
# ACKERMANN MC DROPOUT VALIDATION
#########################################################################################################################
def ackermann_mc_dropout(model, T, wheelbase, dt, area, v_range, steer_range, pos_noise, yaw_noise, loss_data):
    '''
    Validation plots and code for the MC Dropout ensemble of inverse Ackermann problem
    
    Args:
        model: mc dropout model
        T: number of evaluations to perform for MC dropout
        wheelbase: distance between front and back wheel on ackermann bicycle
        dt: change in time between states
        area: +- xy limit in training data
        v_range: two sided limit of velocity in training data
        steer_range: two sided limit of steering angle in training data
        pos_noise: std of noise injected into position data
        yaw_noise: std of noise injected into yaw data
        loss_data: loss data from training
    '''
    model.train()
    #-------------------- Create Trajectory -----------------------------------------------------------------------------
    # create test trajectory
    t = np.arange(0, 10, dt)
    velocity = 0.5 + 2 * (1 - np.exp(-t / 5))           # accelerate toward 3 m/s
    steering = 0.3 * np.sin(0.5 * t)                    # weave left and right
    inputs = np.stack([velocity, steering], axis=1)
    # simulate trajectory
    x0, y0, yaw0 = (1, 1, 0)
    states = [[x0, y0, yaw0]]
    x, y, yaw = x0, y0, yaw0
    for v, delta in inputs:
        omega = v / wheelbase * np.tan(delta)
        x += v * np.cos(yaw + 0.5 * omega * dt) * dt
        y += v * np.sin(yaw + 0.5 * omega * dt) * dt
        yaw += omega * dt
        states.append([x, y, yaw])
    states = np.array(states)
    #-------------------- Predict Trajectory ----------------------------------------------------------------------------
    # build input vector (states at current time and next time)
    xv = torch.zeros(states.shape[0]-1, states.shape[1]*2+2)
    for i in range(len(states)-1):
        x_now, y_now, yaw_now = states[i]
        x_next, y_next, yaw_next = states[i+1]
        xv[i] = torch.tensor([x_now, y_now, np.cos(yaw_now), np.sin(yaw_now),
                              x_next, y_next, np.cos(yaw_next), np.sin(yaw_next)])
    # predict
    means = torch.zeros((T, 2, len(xv)))
    vars = torch.zeros_like(means)
    for i in range(T):
        mean, var = model(xv)
        means[i] = mean.detach().t()
        vars[i] = var.detach().t()
    # average predictions
    mean_mc = means.mean(0).t().numpy()
    aleatoric = vars.mean(0).t().numpy()
    epistemic = means.var(0).t().numpy()
    var_mc = aleatoric + epistemic
    std_mc = var_mc ** (1/2)
    # create predicted trajectory
    states_mc = [[x0, y0, yaw0]]
    x, y, yaw = x0, y0, yaw0
    for v, delta in mean_mc:
        omega = v / wheelbase * np.tan(delta)
        x += v * np.cos(yaw + 0.5 * omega * dt) * dt
        y += v * np.sin(yaw + 0.5 * omega * dt) * dt
        yaw += omega * dt
        states_mc.append([x, y, yaw])
    states_mc = np.array(states_mc)
    #-------------------- Plot Trajectories -----------------------------------------------------------------------------
    # extract state and input values
    x, y, yaw = states[:, 0], states[:, 1], states[:, 2]
    x_mc, y_mc, yaw_mc = states_mc[:,0], states_mc[:,1], states_mc[:,2]
    t = np.arange(len(states)) * dt
    t_ctrl = t[:len(inputs)]
    # create figure
    fig, (ax_path, ax_ctrl) = plt.subplots(
        2, 1, figsize=(8, 9), gridspec_kw={"height_ratios": [3, 1.6]})
    # plot trajectory
    ax_path.plot(x, y, color="tab:blue", lw=1.8, alpha=0.5, label='real path')
    ax_path.plot(x_mc, y_mc, color='tab:blue', lw=2, label='predicted path')
    idx = np.arange(0, len(states), 5)
    extent = max(np.ptp(x), np.ptp(y), 1e-6)
    L = 0.05 * extent                                  # arrow length in data units
    ax_path.quiver(x[idx], y[idx], L * np.cos(yaw[idx]), L * np.sin(yaw[idx]),
                angles="xy", scale_units="xy", scale=1, width=0.004,
                color="tab:orange", alpha=0.5, label="real yaw")
    ax_path.quiver(x_mc[idx], y_mc[idx], L * np.cos(yaw_mc[idx]), L * np.sin(yaw_mc[idx]),
                    angles="xy", scale_units="xy", scale=1, width=0.004,
                    color="tab:orange", label="predicted yaw")
    # ax_path.scatter(x[0], y[0], c="green", s=60, zorder=3, label="start")
    # ax_path.scatter(x[-1], y[-1], c="red", s=60, zorder=3, label="end")
    ax_path.set_aspect("equal", adjustable="datalim")
    ax_path.set_xlabel("x (m)")
    ax_path.set_ylabel("y (m)")
    ax_path.set_title('Ackermann Bicycle Trajectory and Inputs')
    ax_path.grid(alpha=0.3)
    ax_path.legend(loc="best")
    # plot velocity input
    plus_std = mean_mc[:,0] + np.sqrt(var_mc[:,0])
    minus_std = mean_mc[:,0] - np.sqrt(var_mc[:,0])
    ax_ctrl.step(t_ctrl, inputs[:,0], where="post", color="tab:blue", linestyle='--', alpha=0.6, label="real vel")
    ax_ctrl.step(t_ctrl, mean_mc[:,0], where="post", color="tab:blue", label="predicted vel")
    ax_ctrl.fill_between(t_ctrl, minus_std, plus_std, color="tab:blue", alpha=0.2, label='velocity uncertainty')
    ax_ctrl.set_xlabel("time (s)")
    ax_ctrl.set_ylabel("velocity (m/s)", color="tab:blue")
    ax_ctrl.tick_params(axis="y", labelcolor="tab:blue")
    ax_ctrl.grid(alpha=0.3)
    # plot steering input
    plus_std = mean_mc[:,1] + np.sqrt(var_mc[:,1])
    minus_std = mean_mc[:,1] - np.sqrt(var_mc[:,1])
    ax_steer = ax_ctrl.twinx()                         # different units, second y-axis
    ax_steer.step(t_ctrl, inputs[:,1], where="post", color="tab:red", linestyle='--', alpha=0.6, label="real steering")
    ax_steer.step(t_ctrl, mean_mc[:,1], where="post", color="tab:red", label="predicted steering")
    ax_steer.fill_between(t_ctrl, minus_std, plus_std, color="tab:red", alpha=0.2, label='steering uncertainty')
    ax_steer.set_ylabel("steering angle (rad)", color="tab:red")
    ax_steer.tick_params(axis="y", labelcolor="tab:red")
    # legend for input plot
    lines = ax_ctrl.get_lines() + ax_steer.get_lines()
    ax_ctrl.legend(lines, [l.get_label() for l in lines], loc="best")
    # create tight layout for figure
    fig.tight_layout()
    #-------------------- Plot Uncertainty ------------------------------------------------------------------------------------
    def _first_time(mask, t):
        """Time of the first True in mask, or None."""
        idx = np.flatnonzero(mask)
        return t[idx[0]] if len(idx) else None
    out_state = (np.abs(states[:, 0]) > area) | (np.abs(states[:, 1]) > area)
    ood = {"position leaves training area": _first_time(out_state[:-1] | out_state[1:], t)}
    if v_range is not None:
        ood["velocity out of range"] = _first_time(
            (inputs[:, 0] < v_range[0]) | (inputs[:, 0] > v_range[1]), t)
    if steer_range is not None:
        ood["steering out of range"] = _first_time(
            (inputs[:, 1] < steer_range[0]) | (inputs[:, 1] > steer_range[1]), t)
    styles = ["--", ":", "-."]
    # propegate position std to velocity variance
    var_v = 2 * pos_noise ** 2 / dt ** 2
    # propegate yaw std to steering variance
    v, d = inputs[:, 0], inputs[:, 1]
    c2 = np.cos(d) ** 2
    var_delta = ( (c2*wheelbase/(v*dt))**2 * 2*yaw_noise**2 + (c2*np.tan(d)/v)**2 * var_v )
    # plot
    fig, axes = plt.subplots(2, 1, figsize=(8, 7), sharex=True)
    for j, (ax, name) in enumerate(zip(axes, ("velocity (m/s)²", "steering angle (rad²)"))):
        ax.step(t[:-1], aleatoric[:, j], where="post", color="tab:red", label="aleatoric (mean predicted variance)")
        ax.step(t[:-1], epistemic[:, j], where="post", color="tab:blue", label="epistemic (variance of means)")
        if j == 0:
            ax.axhline(var_v, color="black", lw=1, label="injected noise (propagated)")
        else:
            ax.plot(t[:-1], var_delta, color="black", lw=1, ls="--", label="injected noise (propagated)")
        for (label, tv), ls in zip(ood.items(), styles):
            if tv is not None:
                ax.axvline(tv, color="gray", ls=ls, lw=1.5, label=label)
        ax.set_ylabel(f"variance, {name}")
        ax.grid(alpha=0.3, which="both")
    axes[0].legend(loc="best", fontsize=8)
    axes[0].set_title("Aleatoric vs epistemic uncertainty")
    axes[1].set_xlabel("time (s)")
    axes[1].legend(loc='best', fontsize=8)
    fig.tight_layout()
    #-------------------- Loss Trend ------------------------------------------------------------------------------------
    # plot loss data
    plt.figure()
    plt.plot(loss_data)
    plt.title('Training Loss for Ackermann MC Dropout')
    plt.xlabel('epoch')
    plt.ylabel('loss')