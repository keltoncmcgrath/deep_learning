import torch


def save_model(model, model_path, normalization, loss_data, num_samples):
    """
    Save the model parameters and the metadata needed for MC inference.
    """
    checkpoint = {
        "model_type": "mc_dropout",
        "input_dim": model.input_dim,
        "output_dim": model.output_dim,
        "hidden_dim": model.hidden_dim,
        "num_hidden_layers": model.num_hidden_layers,
        "dropout_probability": model.dropout_probability,
        "variance_floor": model.variance_floor,
        "num_mc_samples": num_samples,
        "state_dict": {name: value.detach().cpu() for name, value in model.state_dict().items()},
        "normalization": normalization,
        "loss_data": loss_data,
    }
    with model_path.open("xb") as file:
        torch.save(checkpoint, file)
    print(f"Saved MC Dropout model to file: {model_path}")
