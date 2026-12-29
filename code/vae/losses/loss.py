import torch


#########################################################################################################################
# CVAE LOSS FUNCTION (RECONSTRUCTION + LEARNED PRIOR MATCHING)
#########################################################################################################################
def cvae(prior_out, encoder_out, decoder_out, y, beta):
    '''
    Loss function for Conditional Variational Auto-Encoders (Evidence Lower Bound aka ELBo)
    Sum of:
        - Reconstruction Term: the expected negative log-likelihood of y occuring under current NN parameters
        - Prior Matching Term: the KL divergence between the posteriro q(z|y,c) and the prior p(z|c)
        
    Args:
        prior_out: mean and variance predicted by the prior network
        encoder_out: mean and variance predicted by the encoder network
        decoder_out: mean and variance predicted by the decoder network
        beta: weight of kl divergence loss (make smaller to avoid posterior collapse)
        
    Returns:
        loss: total loss: reconstruction_loss + beta*kl_divergence_loss
        reconstruction_loss: the value of the reconstruction term
        kl_divergence_loss: the value of the prior matching term (multiplied by beta)
    '''
    # extract mean and variance
    prior_mean, prior_var = prior_out
    encoder_mean, encoder_var = encoder_out
    decoder_mean, decoder_var  = decoder_out
    # compute reconstruction loss (mean of nll)
    gauss = torch.distributions.Normal(decoder_mean, torch.sqrt(decoder_var))
    element_nll = -gauss.log_prob(y)
    reconstruction_loss = element_nll.flatten(1).sum(1).mean()
    # compute prior matching loss (kl divergence)
    posterior = torch.distributions.Normal(loc=encoder_mean, scale=torch.sqrt(encoder_var))
    prior = torch.distributions.Normal(loc=prior_mean, scale=torch.sqrt(prior_var))
    kl = torch.distributions.kl_divergence(posterior, prior)
    kl_loss = kl.sum(dim=-1).mean()
    # compute and return total loss
    loss = reconstruction_loss + beta*kl_loss
    return loss, reconstruction_loss, beta*kl_loss