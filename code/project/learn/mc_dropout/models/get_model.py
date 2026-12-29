import torch

from .models import MCDropoutPNN


def load_model(checkpoint_path, device="cpu"):
    """
    Load an MC Dropout checkpoint for inference, including its normalization.
    """
    # reconstruct the network from its saved architecture parameters
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    if (checkpoint.get("model_type"), checkpoint.get("input_dim"), checkpoint.get("output_dim")) != (
        "mc_dropout", 12, 6
    ):
        raise ValueError("Expected an MC Dropout checkpoint with 12 inputs and 6 outputs")
    model = MCDropoutPNN(
        input_dim=checkpoint["input_dim"], output_dim=checkpoint["output_dim"],
        hidden_dim=checkpoint["hidden_dim"], num_hidden_layers=checkpoint["num_hidden_layers"],
        dropout_probability=checkpoint["dropout_probability"], variance_floor=checkpoint["variance_floor"],
    ).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model, checkpoint["normalization"], checkpoint["num_mc_samples"]
