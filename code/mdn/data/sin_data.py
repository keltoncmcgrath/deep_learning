import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, random_split

'''
The Mixture Density Network learns multi-modal distributions. That is, for each input x_data, there are multiple possible
outputs y_data. Therefore, this synthetic data should have multiple outputs per input. A good way to do this is the classic 
inverse sine data x_data = sin(y_data), where x_data can take on a value [0, 1] and y_data can technically be anything. 

We modify the data using two methods:
- We add y_data (x_data = sin(y_data) + y_data), then this shifts the data to the left and right depending on the y_data value and makes it funky
- We add uncertainty to the input to simulate noisy measurements
'''

def generate(n, batch_size, period, noise_std, seed=34):
    '''
    Generate synthetic multimodal sine wave data and return the PyTorch data loaders
    
    Args:
        n: number of data points
        period: period of sin wave
        noise_std: standard deviation of injected data noise
        seed: seed to generate random number generator
        
    Returns:
        training_loader: PyTorch data loader for training data
        validation_loader: PyTorch data loader for validation data
    '''
    # create random number generator
    rng = np.random.default_rng(seed)
    # create x_data, y_data data
    y_data = rng.uniform(-period, period, size=n)               # uniform y_data data over one period forward and backward
    x_no_noise = 3*np.sin(((2*np.pi)/period)*y_data) + y_data   # each x_data value can have multiple y_data values
    x_data = x_no_noise + rng.normal(0, noise_std, size=n)      # add noise to x_data data to provide some uncertainty in the measurements
    # define dataset class
    class NN_Dataset(Dataset):
        # initialize data set with x_data and y_data data provided by user
        def __init__(self, x_data, y_data):
            self.x_data = torch.tensor(x_data).unsqueeze(1)   
            self.y_data = torch.tensor(y_data).unsqueeze(1)
        # define length dunder method
        def __len__(self):
            return len(self.x_data)                     # returns dataset length
        # define get item dunder method
        def __getitem__(self, idx):
            return self.x_data[idx], self.y_data[idx]   # returns data pair
    # create dataset class using synthetic data above
    dataset = NN_Dataset(x_data, y_data)
    # create validation and training sets
    n_validation = int(0.2*len(dataset))                    # define length of validation set
    n_training = len(dataset) - n_validation                # define length of training set
    training_dataset, validation_dataset = random_split(    # split dataset
        dataset,                                                # parent dataset
        [n_training, n_validation],                             # length of each child dataset
        generator=torch.Generator().manual_seed(seed)           # generator used to randomly split parent dataset
    )
    # create dataloader
    training_loader = DataLoader(       # create training data loader
        training_dataset,                   # training dataset
        batch_size=batch_size,                      # batch size for training
        shuffle=True                        # shuffle training data
    )
    validation_loader = DataLoader(     # create validation data loader
        validation_dataset,                 # validation dataset
        batch_size=n_validation,            # batch size for validation
        shuffle=False                       # do not shuffle validation data
    )
    # return generated data loaders
    return training_loader, validation_loader, x_no_noise, y_data