import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, random_split

'''
Neural networks are inherently continuous functions, the activation functions and linear algebra
that construct them are continuous so so are they.
Predicting angles is not realistic with a continuous function, there is a jump from 2pi back to zero.
The NN will wrap to some value, then, in order to stay continuous, it needs to wrap back around to
zero before the angle wraps fully.
Therefore, it's best to predict the sin and cos of each angle, which are continuous functions, then find
the actual angles using atan2.
'''

def generate(n, batch_size, params, noise_std, seed=42):
    '''
    Generate 2DOF robot arm data (joint angle, effector position)
    
    Args:
        n: number of samples
        params: link lengths (L1, L2)
        noise_std: standard deviation of measurement noise
        seed: rng seed
    
    Return:
        x: end effector position
        y: joint angles
    '''
    # initialize rng
    rng = np.random.default_rng(seed)
    # get link lengths
    L1, L2 = params
    # sample joint angles
    theta1 = rng.uniform(0, 2*np.pi, size=n)
    theta2 = rng.uniform(0, 2*np.pi, size=n)
    # represent the output as cos and sin
    c1 = np.cos(theta1)
    s1 = np.sin(theta1)
    c2 = np.cos(theta2)
    s2 = np.sin(theta2)
    # compute end-effector position (forward kinematics)
    x = L1*np.cos(theta1) + L2*np.cos(theta1 + theta2)
    y = L1*np.sin(theta1) + L2*np.sin(theta1 + theta2)
    input_no_noise = np.stack([x, y], axis=1)
    # add measurement noise to end effector position
    x += rng.normal(0, noise_std, size=n)
    y += rng.normal(0, noise_std, size=n)
    # combine inputs and outpus
    input = np.stack([x, y], axis=1)
    output = np.stack([c1, s1, c2, s2], axis=1)
    # define dataset class
    class NN_Dataset(Dataset):
        # initialize data set with x_data and y_data data provided by user
        def __init__(self, x_data, y_data):
            self.x_data = torch.tensor(x_data) 
            self.y_data = torch.tensor(y_data)
        # define length dunder method
        def __len__(self):
            return len(self.x_data)                     # returns dataset length
        # define get item dunder method
        def __getitem__(self, idx):
            return self.x_data[idx], self.y_data[idx]   # returns data pair
    # create dataset class using synthetic data above
    dataset = NN_Dataset(input, output)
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
    return training_loader, validation_loader, input_no_noise, output