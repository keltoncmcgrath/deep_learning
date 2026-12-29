import torch


#########################################################################################################################
# FLOW MATCHING LOSS FUNCTION
#########################################################################################################################
def flow_matching(model_out, target_velocity):
    '''
    Mean squared error between predicted and target velocities

    Args:
        model_out: velocity predicted by the model
        target_velocity: straight-line velocity from the source to the data sample

    Returns:
        loss: mean squared velocity error
    '''
    # compute and return mean squared velocity error
    loss = torch.mean((model_out - target_velocity)**2)
    return loss
