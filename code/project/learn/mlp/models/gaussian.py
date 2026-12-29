from torch import nn
from torch.nn import functional as F


class GaussianMLP(nn.Module):
    def __init__(self, input_dim, output_dim, hidden_dim, variance_floor, num_hidden_layers=3):
        """
        Initialize the shared MLP and its Gaussian mean and variance heads.
        """
        # initialize model parameters
        super().__init__()
        if not (0.0 < variance_floor < float("inf")):
            raise ValueError("variance_floor must be finite and positive")
        if type(num_hidden_layers) is not int or num_hidden_layers < 1:
            raise ValueError("num_hidden_layers must be a positive integer")
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.hidden_dim = hidden_dim
        self.variance_floor = variance_floor
        self.num_hidden_layers = num_hidden_layers

        # create hidden layers
        layers = []
        for layer_index in range(self.num_hidden_layers):
            in_features = input_dim if layer_index == 0 else hidden_dim
            layers.extend((nn.Linear(in_features, hidden_dim), nn.SiLU()))
        self.hidden = nn.Sequential(*layers)
        # create separate heads for the mean and diagonal variance
        self.mean_head = nn.Linear(hidden_dim, output_dim)
        self.variance_head = nn.Linear(hidden_dim, output_dim)

    def forward(self, x_data):
        """
        Predict mean and variance in standardized target units.
        """
        # compute shared features
        features = self.hidden(x_data)
        # compute Gaussian parameters
        mean = self.mean_head(features)
        variance = F.softplus(self.variance_head(features)) + self.variance_floor
        return mean, variance
