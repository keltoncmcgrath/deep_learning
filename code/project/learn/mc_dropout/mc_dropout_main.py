import argparse
from pathlib import Path
import sys

import torch
import yaml

# support VS Code's Run Python File without relying on PYTHONPATH
if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mc_dropout.models.models import MCDropoutPNN
from mc_dropout.models.save_model import save_model
from mlp.data.quad_data import load_training_data
from mlp.losses.loss import gaussian
from mlp.training.train import train_model


def main() -> None:
    ###########################################################################
    # SETUP SCRIPT AND LOAD TRAINING DATA
    ###########################################################################
    #-------------------- Import Config File ----------------------------------
    parser = argparse.ArgumentParser(description="Train the quadcopter MC Dropout model")
    parser.add_argument("--config", type=Path,
                        default=Path(__file__).resolve().parent / "configs/config.yaml")
    config_path = parser.parse_args().config.resolve()
    with config_path.open(encoding="utf-8") as file:
        config = yaml.safe_load(file)
    data_params = config["data"]
    model_params = config["mc_dropout"]["model"]
    train_params = config["mc_dropout"]["train"]
    num_samples = config["mc_dropout"]["eval"]["num_samples"]
    if type(num_samples) is not int or num_samples < 2:
        parser.error("eval.num_samples must be an integer of at least two")
    model_path = (config_path.parent / model_params["model_path"]).resolve()
    if model_path.exists():
        parser.error(f"checkpoint already exists: {model_path}. Choose a new model_path.")

    #-------------------- Setup PyTorch ---------------------------------------
    seed = int(data_params["seed"])
    torch.manual_seed(seed)
    device = train_params["device"]
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using {device} device")

    #-------------------- Load Quadcopter Data ---------------------------------
    if "data_paths" in data_params and "data_path" in data_params:
        parser.error("Specify either data_paths or data_path, not both")
    paths = data_params.get("data_paths", data_params.get("data_path"))
    if isinstance(paths, str):
        paths = [paths]
    if not isinstance(paths, list) or not paths or not all(isinstance(p, str) and p.strip() for p in paths):
        parser.error("data_paths must be a nonempty list of dataset paths")
    data_paths = [(config_path.parent / path).resolve() for path in paths]
    for path in data_paths:
        if not path.is_file():
            parser.error(f"dataset not found: {path}")
    input_dim = int(model_params["input_dim"])
    output_dim = int(model_params["output_dim"])
    training_loader, normalization = load_training_data(
        data_paths, int(data_params["batch_size"]), seed, input_dim, output_dim
    )

    ###########################################################################
    # MC DROPOUT WITH QUADCOPTER DERIVATIVE DATA
    ###########################################################################
    #-------------------- Initialize and Train Model ---------------------------
    model = MCDropoutPNN(
        input_dim=input_dim, output_dim=output_dim, hidden_dim=int(model_params["hidden_dim"]),
        num_hidden_layers=model_params["num_hidden_layers"],
        dropout_probability=float(model_params["dropout_probability"]),
        variance_floor=float(model_params["variance_floor"]),
    ).to(device)
    loss_data = train_model(
        model, gaussian, training_loader, int(train_params["epochs"]),
        float(train_params["learn_rate"]), device,
    )

    #-------------------- Save Model Parameters -------------------------------
    model_path.parent.mkdir(parents=True, exist_ok=True)
    save_model(model, model_path, normalization, loss_data, num_samples)


if __name__ == "__main__":
    main()
