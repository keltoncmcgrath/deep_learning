import torch
from torch import nn


#########################################################################################################################
# CONDITIONAL FLOW MATCHING NETWORK
#########################################################################################################################
class FlowMatching(nn.Module):
    def __init__(self, input_dim, output_dim, hidden_dim, num_hidden_layers):
        '''
        Initialize the conditional flow matching velocity network

        Args:
            input_dim: combined dimension of the point, time, and condition
            output_dim: dimension of the predicted velocity
            hidden_dim: number of neurons in each hidden layer
            num_hidden_layers: number of hidden layers
        '''
        # initialize
        super().__init__()
        if min(input_dim, output_dim, hidden_dim, num_hidden_layers) < 1:
            raise ValueError('model dimensions and number of hidden layers must be positive')
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.hidden_dim = hidden_dim
        self.num_hidden_layers = num_hidden_layers
        # create hidden layers
        layers = [nn.Linear(self.input_dim, self.hidden_dim), nn.ReLU()]
        for i in range(self.num_hidden_layers - 1):
            layers.extend([nn.Linear(self.hidden_dim, self.hidden_dim), nn.ReLU()])
        self.hidden = nn.Sequential(*layers)
        # map encoded features to the predicted velocity
        self.velocity_logits = nn.Linear(self.hidden_dim, self.output_dim)

    def forward(self, x_data, time, condition):
        '''
        Neural Network Forward Pass

        Args:
            x_data: current points, with shape (batch_size, point dimension)
            time: time values, with shape (batch_size, 1)
            condition: condition vectors, with shape (batch_size, condition dimension)

        Returns:
            velocity: predicted velocity for each point
        '''
        # combine point, time, and condition into network inputs
        inputs = torch.cat([x_data, time, condition.to(dtype=x_data.dtype)], dim=-1)
        # compute encoded features and predicted velocity
        h = self.hidden(inputs)
        velocity = self.velocity_logits(h)
        # return predicted velocity
        return velocity
