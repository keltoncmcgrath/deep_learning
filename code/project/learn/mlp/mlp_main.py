import argparse
from pathlib import Path

import torch
import yaml

from data.quad_data import load_training_data
from losses import loss
from models.gaussian import GaussianMLP
from models.save_model import save_model
from training.train import train_model


def main() -> None:
    ###########################################################################
    # SETUP SCRIPT AND LOAD TRAINING DATA
    ###########################################################################
    #-------------------- Import Config File ----------------------------------
    parser = argparse.ArgumentParser(description="Train the Gaussian quadcopter MLP")
    parser.add_argument("--config", type=Path,
                        default=Path("/home/kelton/deep_learning/code/project/learn/mlp/configs/config.yaml"))
    config_path = parser.parse_args().config.resolve()
    with config_path.open(encoding="utf-8") as file:
        config = yaml.safe_load(file)

    #-------------------- Setup PyTorch ---------------------------------------
    data_params = config["data"]
    model_params = config["gaussian"]["model"]
    train_params = config["gaussian"]["train"]
    model_path = (config_path.parent / model_params["model_path"]).resolve()
    if model_path.exists():
        parser.error(f"checkpoint already exists: {model_path}. Choose a new model_path.")
    seed = int(data_params["seed"])
    torch.manual_seed(seed)
    device = train_params["device"]
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using {device} device")

    #-------------------- Load Quadcopter Data --------------------------------
    # accept the previous single-path setting or a list of dataset paths
    if "data_paths" in data_params and "data_path" in data_params:
        parser.error("Specify either data_paths or data_path, not both")
    paths = data_params.get("data_paths", data_params.get("data_path"))
    if isinstance(paths, str):
        paths = [paths]
    if not isinstance(paths, list) or not paths or not all(isinstance(path, str) and path.strip() for path in paths):
        parser.error("data_paths must be a nonempty list of dataset paths")
    data_paths = [(config_path.parent / path).resolve() for path in paths]
    for data_path in data_paths:
        if not data_path.is_file():
            parser.error(f"dataset not found: {data_path}")
    input_dim = int(model_params["input_dim"])
    output_dim = int(model_params["output_dim"])
    training_loader, normalization = load_training_data(
        data_paths, int(data_params["batch_size"]), seed, input_dim, output_dim
    )

    ###########################################################################
    # GAUSSIAN MLP WITH QUADCOPTER DERIVATIVE DATA
    ###########################################################################
    #-------------------- Initialize and Train Model ---------------------------
    model = GaussianMLP(
        input_dim, output_dim, int(model_params["hidden_dim"]),
        float(model_params["variance_floor"]),
        num_hidden_layers=model_params.get("num_hidden_layers", 3),
    ).to(device)
    loss_data = train_model(
        model, loss.gaussian, training_loader, int(train_params["epochs"]),
        float(train_params["learn_rate"]), device,
    )

    #-------------------- Save Model Parameters -------------------------------
    model_path.parent.mkdir(parents=True, exist_ok=True)
    save_model(model, model_path, normalization, loss_data)


if __name__ == "__main__":
    main()
