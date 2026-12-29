import numpy as np
import torch
from pathlib import Path
from torch.utils.data import DataLoader, TensorDataset


def load_training_data(data_paths, batch_size, seed, input_dim, output_dim):
    """
    Load and combine inputs and derivative targets from one or more datasets.

    Returns a shuffled training loader and the statistics needed at inference.
    """
    # accept a single path as well as a collection of paths
    if isinstance(data_paths, (str, Path)):
        data_paths = [data_paths]
    if not data_paths:
        raise ValueError("At least one training dataset is required")
    input_blocks, target_blocks = [], []
    # load and validate the raw inputs and measured derivative labels from each file
    for data_path in data_paths:
        with np.load(data_path, allow_pickle=False) as data:
            inputs = np.asarray(data["inputs"], dtype=np.float64)
            targets = np.asarray(data["targets"], dtype=np.float64)
        if (inputs.ndim != 2 or inputs.shape[1] != 12 or input_dim != 12
                or output_dim != 6 or targets.shape != (len(inputs), 6) or not len(inputs)):
            raise ValueError(f"{data_path}: expected nonempty inputs (N, 12) and targets (N, 6)")
        if not np.isfinite(inputs).all() or not np.isfinite(targets).all():
            raise ValueError(f"{data_path}: training inputs and targets must be finite")
        print(f"Loaded {len(inputs)} samples from {data_path}")
        input_blocks.append(inputs)
        target_blocks.append(targets)
    # combine all samples before fitting normalization
    inputs = np.concatenate(input_blocks, axis=0)
    targets = np.concatenate(target_blocks, axis=0)

    # square the four motor speed inputs before standardizing
    inputs[:, 8:] = np.square(inputs[:, 8:])
    # fit statistics on the training data only
    input_mean, target_mean = inputs.mean(axis=0), targets.mean(axis=0)
    input_std, target_std = inputs.std(axis=0), targets.std(axis=0)
    input_std[input_std < 1e-12] = 1.0
    target_std[target_std < 1e-12] = 1.0
    normalization = {
        "input_mean": torch.from_numpy(input_mean),
        "input_std": torch.from_numpy(input_std),
        "target_mean": torch.from_numpy(target_mean),
        "target_std": torch.from_numpy(target_std),
    }

    # package standardized inputs and labels into training batches
    dataset = TensorDataset(
        torch.as_tensor((inputs - input_mean) / input_std, dtype=torch.float32),
        torch.as_tensor((targets - target_mean) / target_std, dtype=torch.float32),
    )
    generator = torch.Generator().manual_seed(seed)
    training_loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, generator=generator)
    return training_loader, normalization
