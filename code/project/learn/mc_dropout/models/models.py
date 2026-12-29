from torch import nn
from torch.nn import functional as F


###############################################################################
# MC DROPOUT PROBABILISTIC NEURAL NETWORK
###############################################################################
class MCDropoutPNN(nn.Module):
    def __init__(self, input_dim, output_dim, hidden_dim, num_hidden_layers,
                 dropout_probability, variance_floor):
        """
        Initialize a shared dropout backbone and Gaussian mean/variance heads.
        """
        super().__init__()
        if type(num_hidden_layers) is not int or num_hidden_layers < 1:
            raise ValueError("num_hidden_layers must be a positive integer")
        if not 0 <= dropout_probability < 1:
            raise ValueError("dropout_probability must be in [0, 1)")
        if not 0 < variance_floor < float("inf"):
            raise ValueError("variance_floor must be finite and positive")
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.hidden_dim = hidden_dim
        self.num_hidden_layers = num_hidden_layers
        self.dropout_probability = dropout_probability
        self.variance_floor = variance_floor

        # create hidden layers with dropout applied to activations
        layers = []
        for layer_index in range(num_hidden_layers):
            in_features = input_dim if layer_index == 0 else hidden_dim
            layers.extend((nn.Linear(in_features, hidden_dim), nn.SiLU(), nn.Dropout(dropout_probability)))
        self.hidden = nn.Sequential(*layers)

        # create separate heads for mean and diagonal variance
        self.mean_head = nn.Linear(hidden_dim, output_dim)
        self.variance_head = nn.Linear(hidden_dim, output_dim)

    def forward(self, x_data):
        """
        Predict the six means and variances in standardized target units.
        """
        features = self.hidden(x_data)
        mean = self.mean_head(features)
        variance = F.softplus(self.variance_head(features)) + self.variance_floor
        return mean, variance
