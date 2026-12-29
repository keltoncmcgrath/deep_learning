import torch


#########################################################################################################################
# NEGATIVE LOG LIKELIHOOD LOSS
#########################################################################################################################
def nll(model_out, y):
    '''
    Negative log-likelihood loss function
    
    Args:
        model_out: model prediction of the mean and variance
        y: actual output from training data loader
    '''
    # extract mean and std preditions
    mean, var = model_out
    std = torch.sqrt(var)
    # create Gaussian distribtution
    gauss = torch.distributions.Normal(mean, std)
    # compute the log probability of each actual output
    log_prob = gauss.log_prob(y)
    # compute the negative log-likelihoods
    nll = -torch.logsumexp(log_prob, dim=1)
    # calculate and return the mean negative log-likelihood (aka the loss)
    loss = torch.mean(nll)
    return loss