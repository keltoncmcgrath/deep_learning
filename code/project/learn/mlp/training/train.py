import math

import torch


def train_model(model, loss_fcn, training_loader, epochs, learn_rate, device):
    """
    Train the model and return the mean training loss for each epoch.
    """
    if epochs <= 0 or not math.isfinite(learn_rate) or learn_rate <= 0:
        raise ValueError("epochs and learning rate must be positive")
    # initialize optimizer and loss history
    optimizer = torch.optim.Adam(model.parameters(), lr=learn_rate)
    loss_data = []
    model.train()

    # train over each batch and track the per-example loss
    for epoch in range(epochs):
        total_loss = 0.0
        num_examples = 0
        for xb, yb in training_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            batch_loss = loss_fcn(model(xb), yb)
            loss_value = batch_loss.item()
            if not math.isfinite(loss_value):
                raise FloatingPointError(f"Nonfinite training loss in epoch {epoch + 1}")
            batch_loss.backward()
            optimizer.step()
            total_loss += loss_value * len(xb)
            num_examples += len(xb)

        loss_data.append(total_loss / num_examples)
        print(f"epoch: {epoch + 1}/{epochs} | loss: {loss_data[-1]:.6f}")
    return loss_data
