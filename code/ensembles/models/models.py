import torch
from torch import nn
    

#########################################################################################################################
# STANDARD PROBABILISTIC NEURAL NETWORK
#########################################################################################################################
class PNN(nn.Module):
    def __init__(self, input_dim, output_dim, hidden_dim):
        '''
        Initialize Probabilistic Neural Network (PNN) with mean and variance output
        
        Args:
            input_dim: dimension of input vector
            output_dim: dimension of output vector
            low_rank_dim: rank of low-rank factor matrix (L_k matrix for covariance symmetry)
            hidden_dim: number of neurons in each hidden layer
        '''
        # initialize
        super().__init__()      # initialize MDN class with Pytorch NN class
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.hidden_dim = hidden_dim
        # create hidden layers
        self.hidden = nn.Sequential(        # container holding the hidden layers of the NN and their activation functions
            nn.Linear(self.input_dim, self.hidden_dim),     # maps the input neuron(s) to the first layer neurons, holding weights and biases
            nn.ReLU(),                                      # activation function applied element wise to previous layer
            nn.Linear(self.hidden_dim, self.hidden_dim),    # maps the first layer nerons to the second layer neurons, holding weights and biases
            nn.ReLU(),                                      # activation function applied element wise to previous layer
        )
        # containers that hold subsets of the output layer, mapping encoded features (h) to output parameters
        self.mean_logits = nn.Linear(self.hidden_dim, self.output_dim)            # maps encoded features to predicted mean
        self.log_var_logits = nn.Linear(self.hidden_dim, self.output_dim)       # maps encoded features to predicted variance
        
    def forward(self, x_data):
        '''
        Neural Network Forward Pass
        
        Args:
            x_data: input vector
            
        Returns:
            mu: predicted mean
            var: predicted variance
        '''
        # compute encoded features
        h = self.hidden(x_data)
        # compute logits
        mean = self.mean_logits(h)
        log_var = self.log_var_logits(h)
        # convert log variance
        var = torch.exp(log_var)
        # return predicted mean and variance
        return mean, var


#########################################################################################################################
# DROUPOUT PROBABILISTIC NEURAL NETWORK
#########################################################################################################################    
class DROPOUT_PNN(nn.Module):
    def __init__(self, input_dim, output_dim, hidden_dim, p):
        '''
        Initialize Probabilistic Neural Network (PNN) with mean and variance output
        
        Args:
            input_dim: dimension of input vector
            output_dim: dimension of output vector
            low_rank_dim: rank of low-rank factor matrix (L_k matrix for covariance symmetry)
            hidden_dim: number of neurons in each hidden layer
            p: dropout probability
        '''
        # initialize
        super().__init__()      # initialize MDN class with Pytorch NN class
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.hidden_dim = hidden_dim
        self.p = p
        # create hidden layers
        self.hidden = nn.Sequential(        # container holding the hidden layers of the NN and their activation functions
            nn.Linear(self.input_dim, self.hidden_dim),     # maps the input neuron(s) to the first layer neurons, holding weights and biases
            nn.ReLU(),                                      # activation function applied element wise to previous layer
            nn.Dropout(self.p),                             # gives each weight in the layer a probability of dropout
            nn.Linear(self.hidden_dim, self.hidden_dim),    # maps the first layer nerons to the second layer neurons, holding weights and biases
            nn.ReLU(),                                      # activation function applied element wise to previous layer
            nn.Dropout(self.p)                              # gives each weight in the layer a probability of dropout                             # gives each weight in the layer a probability of dropout
        )
        # containers that hold subsets of the output layer, mapping encoded features (h) to output parameters
        self.mean_logits = nn.Linear(self.hidden_dim, self.output_dim)            # maps encoded features to predicted mean
        self.log_var_logits = nn.Linear(self.hidden_dim, self.output_dim)       # maps encoded features to predicted variance
        
    def forward(self, x_data):
        '''
        Neural Network Forward Pass
        
        Args:
            x_data: input vector
            
        Returns:
            mu: predicted mean
            var: predicted variance
        '''
        # compute encoded features
        h = self.hidden(x_data)
        # compute logits
        mean = self.mean_logits(h)
        log_var = self.log_var_logits(h)
        # convert log variance
        var = torch.exp(log_var)
        # return predicted mean and variance
        return mean, var