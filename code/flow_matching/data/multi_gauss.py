import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader


class NN_Dataset(Dataset):
    # initialize dataset with generated samples
    def __init__(self, data):
        self.data = data
    # define length dunder method
    def __len__(self):
        return len(self.data)
    # define get item dunder method
    def __getitem__(self, idx):
        return self.data[idx]


class Conditional_Dataset(Dataset):
    # initialize dataset with component indices and generated samples
    def __init__(self, conditions, data):
        self.conditions = conditions
        self.data = data
    # define length dunder method
    def __len__(self):
        return len(self.data)
    # return condition and sample pair
    def __getitem__(self, idx):
        return self.conditions[idx], self.data[idx]


def generate(n, num_components, variance, radius, batch_size, seed):
    '''
    Generate samples from equally weighted Gaussian distributions arranged in a ring.

    Args:
        n: number of training samples
        num_components: number of Gaussian components
        variance: isotropic variance of each component
        radius: distance from the origin to each component mean
        batch_size: training batch size
        seed: rng seed

    Returns:
        train_dl: shuffled PyTorch training data loader
    '''
    # check data parameters
    if n <= 0 or num_components <= 0 or batch_size <= 0:
        raise ValueError('n, num_components, and batch_size must be positive')
    if variance < 0 or radius < 0:
        raise ValueError('variance and radius must be nonnegative')
    # create seeded random number generator
    rng = np.random.default_rng(seed)
    # arrange component means evenly around the origin
    angles = 2*np.pi*np.arange(num_components)/num_components
    means = radius*np.stack([np.cos(angles), np.sin(angles)], axis=1)
    # sample equally weighted component indices and Gaussian noise
    components = rng.integers(0, num_components, size=n)
    noise = rng.normal(0.0, np.sqrt(variance), size=(n, 2))
    samples = means[components] + noise
    # create training dataset and shuffled data loader
    train_ds = NN_Dataset(torch.tensor(samples).float())
    generator = torch.Generator().manual_seed(seed)
    train_dl = DataLoader(train_ds, batch_size=batch_size, shuffle=True, generator=generator)
    return train_dl


def generate_conditional(n, num_components, variance, radius, batch_size, seed):
    '''
    Generate Gaussian mixture samples conditioned on their component index.

    Args:
        n: number of training samples
        num_components: number of Gaussian components
        variance: isotropic variance of each component
        radius: distance from the origin to each component mean
        batch_size: training batch size
        seed: rng seed

    Returns:
        train_dl: shuffled loader of (component index, sample) pairs
    '''
    # check data parameters
    if n <= 0 or num_components <= 0 or batch_size <= 0:
        raise ValueError('n, num_components, and batch_size must be positive')
    if variance < 0 or radius < 0:
        raise ValueError('variance and radius must be nonnegative')
    # create seeded random number generator
    rng = np.random.default_rng(seed)
    # arrange component means evenly around the origin
    angles = 2*np.pi*np.arange(num_components)/num_components
    means = radius*np.stack([np.cos(angles), np.sin(angles)], axis=1)
    # sample component conditions with equal probability
    conditions = rng.integers(0, num_components, size=n)
    # sample Gaussian data for each condition
    noise = rng.normal(0.0, np.sqrt(variance), size=(n, 2))
    samples = means[conditions] + noise
    # create conditional training dataset and shuffled data loader
    train_ds = Conditional_Dataset(torch.tensor(conditions).long(), torch.tensor(samples).float())
    generator = torch.Generator().manual_seed(seed)
    train_dl = DataLoader(train_ds, batch_size=batch_size, shuffle=True, generator=generator)
    return train_dl
