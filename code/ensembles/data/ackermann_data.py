import math
import torch
from torch.utils.data import Dataset, DataLoader


class NN_Dataset(Dataset):
    # initialize data set with x_data and y_data data provided by user
    def __init__(self, x_data, y_data):
        self.x_data = x_data
        self.y_data = y_data
    # define length dunder method
    def __len__(self):
        return len(self.x_data)                     # returns dataset length
    # define get item dunder method
    def __getitem__(self, idx):
        return self.x_data[idx], self.y_data[idx]   # returns data pair


def _wrap(a):
    '''
    Wrap angle a from -pi to pi
    '''
    return torch.atan2(torch.sin(a), torch.cos(a))


def _simulate(n, g, v_range, steer_range, wheelbase, dt, pos_noise, yaw_noise, area):
    '''
    Simulates n independent single-step iterations of an Ackermann bicycle model
    
    Args:
        n: number of data points
        g: random number generator
        v_range: range of velocities to train on
        steer_range: range of steering angles to train on
        wheelbase: distance between front and real wheels
        dt: change in time between simulated states
        pos_noise: std of noise to be injected into position data
        yaw_nosie: std of noise to be injected into yaw data
        area: +/- range of x and y
    '''
    # uniformly sample random initial states and inputs
    def uniform(lo, hi):
        return lo + (hi - lo) * torch.rand(n, generator=g)
    x0, y0 = uniform(-area, area), uniform(-area, area)
    yaw0 = uniform(-math.pi, math.pi)
    v = uniform(*v_range)
    delta = uniform(*steer_range)
    # simulate step
    omega = v / wheelbase * torch.tan(delta)
    yaw_mid = yaw0 + 0.5 * omega * dt
    x1 = x0 + v * torch.cos(yaw_mid) * dt
    y1 = y0 + v * torch.sin(yaw_mid) * dt
    yaw1 = yaw0 + omega * dt
    # inject states with nosie (keep inputs clean)
    def noisy(mean, std):
        return mean + std * torch.randn(n, generator=g)
    x0o, y0o, yaw0o = noisy(x0, pos_noise), noisy(y0, pos_noise), _wrap(noisy(yaw0, yaw_noise))
    x1o, y1o, yaw1o = noisy(x1, pos_noise), noisy(y1, pos_noise), _wrap(noisy(yaw1, yaw_noise))
    # stack states and inputs
    x = torch.stack([x0o, y0o, torch.cos(yaw0o), torch.sin(yaw0o),
                     x1o, y1o, torch.cos(yaw1o), torch.sin(yaw1o)], dim=1)
    y = torch.stack([v, delta], dim=1)
    # return
    return x, y


def generate(n_train, n_test, batch_size, v_range, steer_range, wheelbase, dt, pos_noise, yaw_noise, area, seed):
    '''
    Generate inverse data for an Ackermann bicycle model. Generates random initial states and inputs in a given 
    range, then simulates the next states given a change in time.
    States: x, y, cos(yaw), sin(yaw)
    Inputs: velocity, steer angle
    
    Args:
        n_tarin: number of data points for training
        n_test: number of data points for testing
        batch_size: training batch size
        v_range: range of velocities to use
        steer_range: range of steering angles to use
        wheelbase: distance between front and back wheels
        dt: change in time to simulate
        pos_noise: standard deviation of 'measurement' noise applied to position states
        yaw_noise: standard deviation of 'measurement' noise applied to yaw state
        area: length of one side of the square test area
        seed: rng seed
    
    Returns:
        train_loader: torch dataloader used to train
        test_ds: torch dataset used for testing
    '''
    # create rng
    g = torch.Generator().manual_seed(seed)
    # pack simulation variables
    sim = dict(wheelbase=wheelbase, dt=dt, pos_noise=pos_noise,
               yaw_noise=yaw_noise, area=area)
    # simulate training and test data
    x_train, y_train = _simulate(n_train, g, v_range, steer_range, **sim)
    x_test, y_test = _simulate(n_test, g, v_range, steer_range, **sim)
    # create datasets
    train_ds = NN_Dataset(x_train, y_train)
    test_ds = NN_Dataset(x_test, y_test)
    # create training dataloader
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, generator=g)
    # return
    return train_loader, test_ds
    
    
    
    
    
    
    
    
    
    
    
    
    
    
'''
# ---------------- Dataset ----------------
class AckermannInverseDataset(Dataset):
    """
    (features, controls) pairs, standardized with the TRAINING-set statistics.

    __getitem__ returns (x, y), both standardized.
    Attributes for evaluation:
      y_raw         (N, 2) true controls [velocity, steering angle] in physical units
      denormalize() converts a network's (mean, variance) back to physical units
    """
    def __init__(self, x_raw, y_raw, x_mean, x_std, y_mean, y_std):
        self.x_mean, self.x_std = x_mean, x_std
        self.y_mean, self.y_std = y_mean, y_std
        self.x = (x_raw - x_mean) / x_std
        self.y = (y_raw - y_mean) / y_std
        self.y_raw = y_raw

    def __len__(self):
        return len(self.x)

    def __getitem__(self, i):
        return self.x[i], self.y[i]

    def denormalize(self, mu, var):
        """mu, var: (N, 2) in standardized units -> physical units."""
        return mu * self.y_std + self.y_mean, var * self.y_std ** 2
        
# Standardize with training statistics only
x_mean, x_std = x_tr.mean(0), x_tr.std(0).clamp_min(1e-6)
y_mean, y_std = y_tr.mean(0), y_tr.std(0).clamp_min(1e-6)

train_ds = AckermannInverseDataset(x_tr, y_tr, x_mean, x_std, y_mean, y_std)
val_ds = AckermannInverseDataset(x_va, y_va, x_mean, x_std, y_mean, y_std)
'''    