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

def generate(n, x_range, mag, noise_std, period, batch_size):
    # create seeded random number generator
    rng = np.random.default_rng(42)
    # sample random inputs in x range
    x = rng.uniform(x_range[0], x_range[1], size=(n, 1))
    # randomly choose one of two modes
    s = rng.choice([-mag, mag], size=(n, 1))
    # add gaussian observation noise
    noise = rng.normal(0.0, noise_std, size=(n, 1))
    # generate output
    y = s * np.sin(2*np.pi/period*x) + noise
    # create training dataset
    train_ds = NN_Dataset(torch.tensor(x).float(), torch.tensor(y).float())
    # create and return training data loader
    train_dl = DataLoader(       # create training data loader
            train_ds,                   # training dataset
            batch_size=batch_size,      # batch size for training
            shuffle=True                # shuffle training data
        )
    return train_dl