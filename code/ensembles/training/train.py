import torch
import numpy as np

def train_model(model, loss_fcn, training_loader, epochs, learn_rate=1e-3):
    '''
    Tries to load mode parameters, otherwise trains model parameters
    
    Args:
        model: PyTorch nn model
        loss_fcn: Loss function
        training_loader: PyTorch data loader for training data
        epochs: Number of training iterations
        model_path: Path to model.pth file to load NN parameters
        
    Returns:
        loss_trend: Loss values over all epochs
    '''
    # put model into training mode
    model.train()
    # define training epochs and initialize optimizer
    optimizer = torch.optim.Adam(model.parameters(), lr=learn_rate)
    # create lsit to store loss values for plotting
    loss_trend = []
    # training loop
    for epoch in range(epochs):
        # print epoch
        print(f'\tepoch: {epoch+1}/{epochs}', end='\r')
        # run training for each batch
        mean_loss = []
        for xb, yb in training_loader:
            # feed training input into network, store output
            model_out = model(xb.to(torch.float32))
            # use predicted and actual output to compute loss
            loss = loss_fcn(model_out, yb)
            mean_loss.append(loss.data)
            # optimize model parameters
            optimizer.zero_grad()   # clear gradients from previous batch
            loss.backward()         # perform backprop to get loss gradient
            optimizer.step()        # adjust model parameters
        # track mean loss for epoch
        loss_trend.append(torch.mean(torch.tensor(mean_loss)))
    # return loss trend after training
    return np.array(loss_trend)