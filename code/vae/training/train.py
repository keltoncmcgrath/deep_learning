import torch
import numpy as np

def train_cvae(models, loss_fcn, training_loader, epochs, learn_rate, beta_final, warmup_epochs):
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
    # unpack models
    prior_model, encoder_model, decoder_model = models
    # put model into training mode
    prior_model.train()
    encoder_model.train()
    decoder_model.train()
    # initialize optimizer
    optimizer = torch.optim.Adam(
        list(prior_model.parameters())
        + list(encoder_model.parameters())
        + list(decoder_model.parameters()),
        lr=learn_rate
    )
    # create lsit to store loss values for plotting
    loss_data = []
    # training loop
    for epoch in range(epochs):
        # run training for each batch
        batch_losses = []
        for xb, yb in training_loader:
            # prior: approximate prior
            prior_out = prior_model(xb)
            # encoder: approximate posterior
            encoder_out = encoder_model(torch.cat([xb, yb],dim=-1))
            # reparamterize latent variable z
            z = encoder_out[0] + torch.randn_like(encoder_out[1])*torch.sqrt(encoder_out[1])
            # decoder: approximate sample
            decoder_out = decoder_model(torch.cat([xb, z],dim=-1))
            # calculate beta if warming up
            beta = min(beta_final, beta_final*epoch/warmup_epochs)
            # use predicted and actual output to compute loss
            loss, reconstruction_loss, kl_loss = loss_fcn(prior_out, encoder_out, decoder_out, yb, beta)
            batch_losses.append([loss.data, reconstruction_loss.data, kl_loss.data])
            # optimize model parameters
            optimizer.zero_grad()   # clear gradients from previous batch
            loss.backward()         # perform backprop to get loss gradient
            optimizer.step()        # adjust model parameters
        # track mean loss for epoch
        loss_data.append(torch.mean(torch.tensor(batch_losses), dim=0))      # each row is mean of: [total loss, reconstruction loss, kl divergence loss]
        # print epoch and loss
        print(f'\033[K\tEpoch {epoch+1}/{epochs}:    Loss = {loss.data:.4f}', end='\r')
    # return loss trend after training
    return np.array(loss_data)