import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader


class NN_Dataset(Dataset):
    # initialize dataset with conditions and joint angle outputs
    def __init__(self, x_data, y_data):
        self.x_data = x_data
        self.y_data = y_data
    # define length dunder method
    def __len__(self):
        return len(self.x_data)
    # return condition and output pair
    def __getitem__(self, idx):
        return self.x_data[idx], self.y_data[idx]


def forward_kinematics(thetas, L):
    '''
    Compute end-effector positions for a three-link planar robot arm

    Args:
        thetas: joint angles in radians, with shape (n, 3)
        L: link lengths [L1, L2, L3]

    Returns:
        positions: x and y positions, with shape (n, 2)
    '''
    # compute absolute angle of each link
    link_angles = np.cumsum(thetas, axis=1)
    # compute end-effector position
    x = np.sum(L*np.cos(link_angles), axis=1)
    y = np.sum(L*np.sin(link_angles), axis=1)
    return np.stack([x, y], axis=1)


def generate(n, L, noise_std, batch_size, seed):
    '''
    Generate inverse kinematics data for a three-link planar robot arm

    Args:
        n: number of training samples
        L: link lengths [L1, L2, L3]
        noise_std: standard deviation of noise added to each position coordinate
        batch_size: training batch size
        seed: rng seed

    Returns:
        train_dl: shuffled loader of (position, joint angle encoding) pairs
    '''
    # check data parameters
    L = np.asarray(L, dtype=float)
    if n <= 0 or batch_size <= 0:
        raise ValueError('n and batch_size must be positive')
    if L.shape != (3,) or not np.all(np.isfinite(L)) or np.any(L <= 0):
        raise ValueError('L must contain three positive finite link lengths')
    if not np.isfinite(noise_std) or noise_std < 0:
        raise ValueError('noise_std must be finite and nonnegative')
    # create seeded random number generator
    rng = np.random.default_rng(seed)
    # sample joint angles and compute end-effector positions
    thetas = rng.uniform(0, 2*np.pi, size=(n, 3))
    positions = forward_kinematics(thetas, L)
    # inject Gaussian noise into the position conditions
    positions += rng.normal(0.0, noise_std, size=(n, 2))
    # represent each joint angle using cosine and sine
    sin_cos_thetas = np.stack([np.cos(thetas), np.sin(thetas)], axis=-1).reshape(n, 6)
    # create training dataset and shuffled data loader
    train_ds = NN_Dataset(torch.tensor(positions).float(), torch.tensor(sin_cos_thetas).float())
    generator = torch.Generator().manual_seed(seed)
    train_dl = DataLoader(train_ds, batch_size=batch_size, shuffle=True, generator=generator)
    return train_dl
