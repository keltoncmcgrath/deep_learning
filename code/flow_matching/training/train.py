import torch
import torch.nn.functional as F
import numpy as np


def train_model(model, loss_fcn, training_loader, epochs, num_components=None, learn_rate=1e-3):
    '''
    Train the conditional flow matching velocity network

    Args:
        model: PyTorch velocity network
        loss_fcn: flow matching loss function
        training_loader: loader of conditions and data samples
        epochs: number of training epochs
        num_components: number of categories for one-hot conditions, or None for continuous conditions
        learn_rate: Adam optimizer learning rate

    Returns:
        loss_trend: mean loss for each epoch
    '''
    # put model into training mode and initialize optimizer
    model.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=learn_rate)
    device = next(model.parameters()).device
    dtype = next(model.parameters()).dtype
    # create list to store loss values for plotting
    loss_trend = []
    # training loop
    for epoch in range(epochs):
        total_loss = 0.0
        num_samples = 0
        # run training for each batch
        for condition, x1 in training_loader:
            # move training samples and conditions to the model device
            x1 = x1.to(device=device, dtype=dtype)
            # convert categorical conditions to one-hot, or use continuous conditions directly
            if num_components is not None:
                condition = condition.to(device=device, dtype=torch.long)
                condition = F.one_hot(condition, num_classes=num_components).to(dtype=dtype)
            else:
                condition = condition.to(device=device, dtype=dtype)
            # sample standard normal starting points and uniform times
            x0 = torch.randn_like(x1)
            time = torch.rand((x1.shape[0], 1), device=device, dtype=dtype)
            # interpolate points and compute the straight-line target velocity
            xt = (1 - time)*x0 + time*x1
            target_velocity = x1 - x0
            # predict velocity and compute flow matching loss
            model_out = model(xt, time, condition)
            loss = loss_fcn(model_out, target_velocity)
            # optimize model parameters
            optimizer.zero_grad()   # clear gradients from previous batch
            loss.backward()         # perform backprop to get loss gradient
            optimizer.step()        # adjust model parameters
            # accumulate loss weighted by batch size
            total_loss += loss.detach().item()*x1.shape[0]
            num_samples += x1.shape[0]
        # track mean loss for epoch
        if num_samples == 0:
            raise ValueError('training loader must contain at least one sample')
        loss_trend.append(total_loss/num_samples)
        print(f'\033[K\tEpoch {epoch+1}/{epochs}:    Loss = {loss_trend[-1]:.4f}', end='\r')
    # return loss trend after training
    return np.array(loss_trend)
