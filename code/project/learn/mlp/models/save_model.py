import torch


def save_model(model, model_path, normalization, loss_data):
    """
    Save the Gaussian model parameters and their inference metadata.
    """
    # save weights, architecture settings, and feature and target statistics
    checkpoint = {
        "model_type": "gaussian",
        "input_dim": model.input_dim,
        "output_dim": model.output_dim,
        "hidden_dim": model.hidden_dim,
        "num_hidden_layers": model.num_hidden_layers,
        "variance_floor": model.variance_floor,
        "state_dict": {name: value.detach().cpu() for name, value in model.state_dict().items()},
        "normalization": normalization,
        "loss_data": loss_data,
    }
    with model_path.open("xb") as file:
        torch.save(checkpoint, file)
    print(f"Saved Gaussian model to file: {model_path}")
