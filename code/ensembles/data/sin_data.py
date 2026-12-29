import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, random_split


def true_fn(x):
    '''
    True function to predict
    '''
    return torch.sin(x)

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

def noise_std(x):
    '''
    Returns the noise std as a function of x.
    Returns a value between 0.05 and 0.3.
    '''
    return 0.05 + 0.15 * x.clamp(0.0, 1.0)

def generate(n_train, x_range, gap, gap_frac, batch_size, seed, n_test, x_test_range):
    """
    Generates sine data to train and validate NNs. The sin data is heteroscedastic, meaning it features 
    a changing noise variance. This is to test that the aleatoric uncertainty is properly tracked. It 
    also contains a gap in the data to test that the epistemic uncertainty increases when no data is 
    present. The option to include data points inside the gap is present to test that the epistemic uncertainty
    decreases with data.    
    
    Args:
        n: numer of training points
        x_range: range of x values for testing
        gap: range of x values that define the gap area
        gap_frac: fraction of n data points inside the gap
        x_test_range: range of x values for validation
        n_test: number of validation points
        seed: random number generator seed
    """
    # seed random number generator
    rng = torch.Generator().manual_seed(seed)
    #-------------------- Generate Training Data ------------------------------------------------------------------------
    # generate random x values within range
    lo, hi = x_range
    x = lo + (hi - lo) * torch.rand(n_train, generator=rng)
    # generate gap
    if gap != 'None':
        # remove x values in gap rangbe
        in_gap = (x > gap[0]) & (x < gap[1])
        keep = ~in_gap
        x = x[keep]
        # add a few data points into gap range
        n_gap = int(gap_frac * n_train)
        if n_gap > 0:
            xg = gap[0] + (gap[1] - gap[0]) * torch.rand(n_gap, generator=rng)
            x = torch.cat([x, xg])
    # create heteroscedastic training data
    x_train = x.unsqueeze(1)
    y_train = true_fn(x_train) + noise_std(x_train) * torch.randn(x_train.shape, generator=rng)
    # create training data sets
    train_ds = NN_Dataset(x_train, y_train)
    # create training data loader
    train_dl = DataLoader(       # create training data loader
        train_ds,                   # training dataset
        batch_size=batch_size,      # batch size for training
        shuffle=True                # shuffle training data
    )
    #-------------------- Generate Test Data ----------------------------------------------------------------------------
    # create test data
    x_test = torch.linspace(*x_test_range, n_test).unsqueeze(1)
    y_true = true_fn(x_test)
    # create test data set
    test_ds = NN_Dataset(x_test, y_true)
    #-------------------- Return Generated Data -------------------------------------------------------------------------
    return train_dl, test_ds