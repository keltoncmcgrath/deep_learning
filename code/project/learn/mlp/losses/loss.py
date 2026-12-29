def gaussian(model_out, targets):
    """
    Compute diagonal Gaussian NLL, averaged over the examples in the batch.
    """
    # compute each derivative's contribution, omitting the Gaussian constant
    mean, variance = model_out
    per_axis = variance.log() + (targets - mean).square() / variance
    return 0.5 * per_axis.sum(dim=-1).mean()
