import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, random_split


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
    
def forward_kinematics(thetas, L):
    # extract link lengths
    L1, L2, L3 = L
    # compute x andy location given joint angles
    x = L1*np.cos(thetas[:,0]) + L2*np.cos(thetas[:,0]+thetas[:,1]) + L3*np.cos(thetas[:,0]+thetas[:,1]+thetas[:,2])
    y = L1*np.sin(thetas[:,0]) + L2*np.sin(thetas[:,0]+thetas[:,1]) + L3*np.sin(thetas[:,0]+thetas[:,1]+thetas[:,2])
    # return position
    return np.array([x, y])
    
def generate(n, L, noise_std, batch_size):
    # create seeded random number generator
    rng = np.random.default_rng(42)
    # sample random xy points achievable by robot
    thetas = rng.uniform(0, 2*np.pi, size=(n, 3))
    x, y = forward_kinematics(thetas, L)
    # inject noise
    x_noisy = x + rng.normal(0.0, noise_std, size=(n,))
    y_noisy = y + rng.normal(0.0, noise_std, size=(n,))
    pos = np.array([x_noisy, y_noisy]).T
    # take sin and cos of thetas to create continuous representations of anges
    sin_cos_thetas = np.array([np.cos(thetas[:,0]), np.sin(thetas[:,0]), np.cos(thetas[:,1]), np.sin(thetas[:,1]), np.cos(thetas[:,2]), np.sin(thetas[:,2])])
    # create training data set
    train_ds = NN_Dataset(torch.tensor(pos).float(), torch.tensor(sin_cos_thetas.T).float())
    # create and return training data loader
    train_dl = DataLoader(       # create training data loader
            train_ds,                   # training dataset
            batch_size=batch_size,      # batch size for training
            shuffle=True                # shuffle training data
        )
    return train_dl, forward_kinematics