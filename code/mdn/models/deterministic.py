import torch
from torch import nn


class Deterministic(nn.Module):
    def __init__(self, input_dim, output_dim, hidden_dim):
        '''
        Initialize Mixture Density Network
        
        Args:
            input_dim: dimension of input vector
            output_dim: dimension of output vector
            low_rank_dim: rank of low-rank factor matrix (L_k matrix for covariance symmetry)
            hidden_dim: number of neurons in each hidden layer
            num_gauss: number of gaussians to learn
        '''
        # initialize
        super().__init__()      # initialize MDN class with Pytorch NN class
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.hidden_dim = hidden_dim
        # create hidden layers
        self.hidden = nn.Sequential(        # container holding the hidden layers of the NN and their activation functions
            nn.Linear(self.input_dim, self.hidden_dim),     # maps the input neuron(s) to the first layer neurons, holding weights and biases
            nn.Tanh(),                                      # activation function applied element wise to previous layer
            nn.Linear(self.hidden_dim, self.hidden_dim),    # maps the first layer nerons to the second layer neurons, holding weights and biases
            nn.Tanh(),                                      # activation function applied element wise to previous layer
        )
        # containers that hold subsets of the output layer, mapping encoded features (h) to output parameters
        self.output_logits = nn.Linear(self.hidden_dim, self.output_dim)    # logits for output (y) (no activation required, just pass through)
        
    def forward(self, x_data):
        '''
        Neural Network Forward Pass
        
        Args:
            x_data: input vector
            
        Returns:
            y: output
        '''
        # compute encoded features
        h = self.hidden(x_data)
        # compute logits
        y = self.output_logits(h)
        # return output
        return y