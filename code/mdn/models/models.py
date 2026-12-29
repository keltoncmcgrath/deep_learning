import torch
from torch import nn


#########################################################################################################################
# MIXTURE DENSITY NETWORK
#########################################################################################################################
'''
We start with two layers since the data we wish to model is not very complex (one input, one output).
The width of each layer was decided to be constant since the problem is small and it is the simplest to work with.
The Tanh activation function was chosen for its smoothness (and has historically been used for MDNs).
The low_rank_dim variable decides the rank (# of col/row) of the covariance symmetric matrix L_k.
'''
class MDN(nn.Module):
    def __init__(self, input_dim, output_dim, hidden_dim, low_rank_dim, num_gauss):
        '''
        Initialize Mixture Density Network
        
        Args:
            input_dim: dimension of input vector
            output_dim: dimension of output vector
            hidden_dim: number of neurons in each hidden layer
            low_rank_dim: rank of low-rank factor matrix (L_k matrix for covariance symmetry)
            num_gauss: number of gaussians to learn
        '''
        # initialize
        super().__init__()      # initialize MDN class with Pytorch NN class
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.hidden_dim = hidden_dim
        self.low_rank_dim = low_rank_dim
        self.num_gauss = num_gauss
        # create hidden layers
        self.hidden = nn.Sequential(        # container holding the hidden layers of the NN and their activation functions
            nn.Linear(self.input_dim, self.hidden_dim),     # maps the input neuron(s) to the first layer neurons, holding weights and biases
            nn.Tanh(),                                      # activation function applied element wise to previous layer
            nn.Linear(self.hidden_dim, self.hidden_dim),    # maps the first layer nerons to the second layer neurons, holding weights and biases
            nn.Tanh()                                       # activation function applied element wise to previous layer
        )
        # containers that hold subsets of the output layer, mapping encoded features (h) to output parameters
        self.mix_logits = nn.Linear(self.hidden_dim, self.num_gauss)                                          # mixing weight logits
        self.mean_logits = nn.Linear(self.hidden_dim, self.num_gauss*self.output_dim)                         # gaussian mean logits (can be used raw)
        self.cov_diag_logits = nn.Linear(self.hidden_dim, self.num_gauss*self.output_dim)                     # diagonal covariance element logits (makes cov PD)
        self.cov_sym_logits = nn.Linear(self.hidden_dim, self.num_gauss*self.output_dim*self.low_rank_dim)    # lower triangular covariance logits (makes cov symmetric)
        # define activation functions
        self.softmax = nn.Softmax(dim=1)    # softmax used to make positive mixture weights that sum to one
        self.relu = nn.ReLU()               # relu used to make positive cov diagonal elements
        
    def forward(self, x_data):
        '''
        Neural Network Forward Pass
        
        Args:
            x_data: input vector
            
        Returns:
            alpha: guassian mixing coefficients
            mu: means
            sigma_inv: inverse of the covariance matrix
        '''
        # determine batch size
        batch_size = len(x_data)
        # compute encoded features
        h = self.hidden(x_data)
        # compute logits
        mix_logits = self.mix_logits(h)
        mean_logits = self.mean_logits(h)
        cov_diag_logits = self.cov_diag_logits(h)
        cov_sym_logits = self.cov_sym_logits(h)
        # compute mixing values
        alpha = self.softmax(mix_logits)
        # compute means
        mu = mean_logits.reshape(batch_size, self.num_gauss, self.output_dim)
        # compute covariance matrix
        sigma_inv = torch.zeros((batch_size, self.num_gauss, self.output_dim, self.output_dim))
        for i in range(self.num_gauss):
            eps = 1e-3 * torch.ones_like(cov_diag_logits[:,i*self.output_dim:(i+1)*self.output_dim])
            num_L = self.output_dim*self.low_rank_dim
            L = torch.reshape(cov_sym_logits[:,i*num_L:(i+1)*num_L], (batch_size, self.output_dim, self.low_rank_dim))
            diag = cov_diag_logits[:,i*self.output_dim:(i+1)*self.output_dim]
            sigma_inv[:,i] = torch.diag_embed(self.relu(diag)+eps) + L@L.transpose(-1,-2)
        # return parameters
        return alpha, mu, sigma_inv
    

#########################################################################################################################
# DETERMINISTIC NETWORK
#########################################################################################################################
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