import torch


#########################################################################################################################
# MIXTURE DENSITY NETWORK LOSS FUNCTION
#########################################################################################################################
def mdn(model_out, y):
    '''
    Mixture Density Network Loss Function
    
    Args:
        model_out: model output tensor of alpha, mu, sigma_inv predictions
        y: actual output from training data
        
    Returns:
        loss: negative log probability
    '''
    # index alpha, mu, sigma_inv from model output
    alpha = model_out[0]
    mu = model_out[1]
    sigma_inv = model_out[2]
    # create normal distributions
    distributions = torch.distributions.MultivariateNormal(mu, precision_matrix=sigma_inv, validate_args=True)
    # compute the log probability of each actual output
    y = torch.reshape(y, (y.shape[0], 1, y.shape[1]))
    log_probs = distributions.log_prob(y)
    # weight components
    log_probs_weighted = torch.log(alpha) + log_probs
    # compute the negative log-likelihoods
    neg_log_likelihood = -torch.logsumexp(log_probs_weighted, dim=1)
    # calculate and return the mean negative log-likelihood (aka the loss)
    loss = torch.mean(neg_log_likelihood)
    return loss


#########################################################################################################################
# DETERMINISTIC NETWORK LOSS FUNCTION
#########################################################################################################################
def deterministic(y_predict, y_actual):
    '''
    Mean Squared Error loss function for deterministic model
    
    Args:
        y_predict: predicted output
        y_actual: actual output
        
        
    Returns:
        loss: mean squared error
    '''
    # copute the squared error
    err = (y_actual - y_predict) ** 2
    # return the MSE
    mse = torch.mean(err)
    return mse
    