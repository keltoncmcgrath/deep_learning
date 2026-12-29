from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
import torch

# Find the training modules when running this file directly.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'learn'))
from mlp.models.gaussian import GaussianMLP


########################
# Validation parameters
########################
# absolute checkpoint and held-out flight paths
CHECKPOINT_PATH = '/home/kelton/deep_learning/code/project/learn/checkpoints/mlp/exp_3layer_128nodes_500epochs.pth'
FLIGHT_PATH = '/home/kelton/deep_learning/code/project/learn/data/experiment/processed/raptor04_flight_2026-12-03.npz'
BATCH_SIZE = 1024  # number of samples evaluated at once


def load_flight(path):
    '''
    Load held-out flight samples and the segment boundaries used for plotting

    Args:
        path: processed flight NPZ file

    Returns:
        inputs, targets: raw input and derivative arrays
        time, segments: flight timestamps and contiguous segment identifiers
    '''
    with np.load(path, allow_pickle=False) as data:
        inputs = np.asarray(data['inputs'], dtype=np.float64)
        targets = np.asarray(data['targets'], dtype=np.float64)
        time = np.asarray(data['t_s'], dtype=np.float64)
        segments = np.asarray(data['segment_id'])
    if inputs.ndim != 2 or inputs.shape[1] != 12 or len(inputs) == 0 or targets.shape != (len(inputs), 6):
        raise ValueError('Expected nonempty inputs (N, 12) and targets (N, 6)')
    if time.shape != (len(inputs),) or segments.shape != (len(inputs),):
        raise ValueError('Flight timestamps and segment IDs must have one entry per sample')
    if not np.isfinite(inputs).all() or not np.isfinite(targets).all() or not np.isfinite(time).all():
        raise ValueError('Flight inputs, targets, and timestamps must be finite')
    if np.any(np.diff(time) <= 0):
        raise ValueError('Flight timestamps must be strictly increasing')
    return inputs, targets, time, segments


def predict(checkpoint_path, inputs, batch_size):
    '''
    Predict physical-unit derivatives using the checkpoint training normalization
    '''
    if batch_size <= 0:
        raise ValueError('BATCH_SIZE must be positive')
    # load trained model and normalization
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
    if (checkpoint['model_type'], checkpoint['input_dim'], checkpoint['output_dim']) != ('gaussian', 12, 6):
        raise ValueError('Expected a Gaussian MLP checkpoint with 12 inputs and 6 outputs')
    model = GaussianMLP(checkpoint['input_dim'], checkpoint['output_dim'], checkpoint['hidden_dim'],
                        checkpoint['variance_floor'], num_hidden_layers=checkpoint.get('num_hidden_layers', 3))
    model.load_state_dict(checkpoint['state_dict'])
    model.eval()
    normalization = checkpoint['normalization']
    input_mean = normalization['input_mean'].numpy()
    input_std = normalization['input_std'].numpy()
    target_mean = normalization['target_mean'].numpy()
    target_std = normalization['target_std'].numpy()
    # square motor speeds and standardize exactly as during training
    features = inputs.copy()
    features[:, 8:12] = features[:, 8:12]**2
    features = (features - input_mean)/input_std
    # predict means in batches and restore physical units
    predictions = []
    with torch.inference_mode():
        for start in range(0, len(features), batch_size):
            batch = torch.as_tensor(features[start:start + batch_size], dtype=torch.float32)
            mean, _ = model(batch)
            predictions.append(mean.numpy()*target_std + target_mean)
    return np.concatenate(predictions, axis=0)


def plot_segments(ax, time, values, segments, **kwargs):
    '''
    Plot without connecting separate flight segments or gaps
    '''
    breaks = np.flatnonzero((segments[1:] != segments[:-1]) | (np.diff(time) > 1.5*np.median(np.diff(time)))) + 1
    for i, indices in enumerate(np.split(np.arange(len(time)), breaks)):
        options = dict(kwargs)
        if i > 0:
            options.pop('label', None)
        ax.plot(time[indices], values[indices], **options)


def main():
    #-------------------- Load Flight and Predict Derivatives ----------------------------------------------------------
    inputs, targets, time, segments = load_flight(FLIGHT_PATH)
    predictions = predict(Path(CHECKPOINT_PATH), inputs, BATCH_SIZE)
    errors = predictions - targets
    rmse = np.sqrt(np.mean(errors**2, axis=0))
    mae = np.mean(np.abs(errors), axis=0)
    bias = np.mean(errors, axis=0)
    names = ('u_dot', 'v_dot', 'w_dot', 'p_dot', 'q_dot', 'r_dot')
    units = ('m/s²', 'm/s²', 'm/s²', 'rad/s²', 'rad/s²', 'rad/s²')
    print(f'Checkpoint: {CHECKPOINT_PATH}\nValidation flight: {FLIGHT_PATH}\nSamples: {len(inputs)}')
    print('Ensure this flight was not included in training; checkpoint does not record dataset provenance.')
    for i, name in enumerate(names):
        print(f'{name}: RMSE = {rmse[i]:.4f}, MAE = {mae[i]:.4f}, bias = {bias[i]:+.4f} {units[i]}')
    #-------------------- Plot All Six Derivatives ---------------------------------------------------------------------
    fig, axes = plt.subplots(3, 2, figsize=(14, 9), sharex=True, layout='constrained')
    fig.suptitle('Held-Out Flight: Measured and Predicted Derivatives')
    for i, ax in enumerate(axes.flat):
        plot_segments(ax, time, targets[:, i], segments, label='measured', color='tab:blue', linewidth=1.8, alpha=0.8)
        plot_segments(ax, time, predictions[:, i], segments, label='predicted mean', color='tab:orange', linewidth=1.8, alpha=0.8)
        ax.set_title(f'{names[i]}  |  RMSE: {rmse[i]:.2f}  MAE: {mae[i]:.2f}  bias: {bias[i]:+.2f}')
        ax.set_ylabel(units[i])
        ax.grid(alpha=0.25)
    axes[0, 0].legend()
    for ax in axes[-1]:
        ax.set_xlabel('flight time [s]')
    #-------------------- Plot Yaw Response ----------------------------------------------------------------------------
    # yaw motor contrast follows the deterministic plant's current FLU sign convention
    speeds = inputs[:, 8:12]
    yaw_motor_contrast = -speeds[:, 0]**2 - speeds[:, 1]**2 + speeds[:, 2]**2 + speeds[:, 3]**2
    fig, axes = plt.subplots(3, 1, figsize=(12, 8), sharex=True, layout='constrained')
    fig.suptitle('Held-Out Flight: Yaw Response')
    plot_segments(axes[0], time, targets[:, 5], segments, label='measured', color='tab:blue', linewidth=1.8)
    plot_segments(axes[0], time, predictions[:, 5], segments, label='predicted mean', color='tab:orange', linewidth=1.8)
    axes[0].set_ylabel('yaw accel [rad/s²]')
    axes[0].legend()
    plot_segments(axes[1], time, inputs[:, 5], segments, color='tab:green', linewidth=1.8)
    axes[1].set_ylabel('yaw rate [rad/s]')
    plot_segments(axes[2], time, yaw_motor_contrast/1e6, segments, color='tab:purple', linewidth=1.8)
    axes[2].set_ylabel('motor contrast\n[10⁶ (rad/s)²]')
    axes[2].set_xlabel('flight time [s]')
    for ax in axes:
        ax.grid(alpha=0.25)
    plt.show()


if __name__ == '__main__':
    main()
