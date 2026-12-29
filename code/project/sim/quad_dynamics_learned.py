from pathlib import Path
import sys

import numpy as np
import torch

from quad_dynamics_deterministic import integrate_state

# find the training model when running directly from the sim directory
learn_dir = str(Path(__file__).resolve().parent.parent / "learn")
if learn_dir not in sys.path:
    sys.path.insert(0, learn_dir)
from mlp.models.gaussian import GaussianMLP


def make_dynamics_inputs(state, motor_speeds):
    """Extract the 12 raw model inputs from the simulator state and motor speeds."""
    state = np.asarray(state, dtype=np.float64)
    return np.concatenate((state[3:6], state[9:12], state[6:8], motor_speeds))


def make_mc_mean_dynamics(predictor, num_samples, seed):
    """Reuse the same dropout masks at each simulation step."""
    rollout_rng = torch.Generator(device="cpu").manual_seed(seed).get_state()

    def mc_dynamics(state, motor_speeds, dt):
        torch.set_rng_state(rollout_rng)
        inputs = make_dynamics_inputs(state, motor_speeds)
        prediction = predictor.predict(inputs, num_samples=num_samples)
        return integrate_state(state, prediction["mean"], dt)

    return mc_dynamics


class LearnedQuadDynamics:
    def __init__(self, checkpoint_path):
        """
        Load the trained MLP and normalization once for the simulation.
        """
        # load the architecture parameters and weights
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        if (checkpoint["model_type"], checkpoint["input_dim"], checkpoint["output_dim"]) != (
            "gaussian", 12, 6
        ):
            raise ValueError("Expected a Gaussian checkpoint with 12 inputs and 6 derivative outputs")
        self.model = GaussianMLP(
            checkpoint["input_dim"],
            checkpoint["output_dim"],
            checkpoint["hidden_dim"],
            checkpoint["variance_floor"],
            num_hidden_layers=checkpoint.get("num_hidden_layers", 3),
        )
        self.model.load_state_dict(checkpoint["state_dict"])
        self.model.eval()

        # keep the training normalization in physical feature and target order
        normalization = checkpoint["normalization"]
        self.input_mean = normalization["input_mean"].numpy()
        self.input_std = normalization["input_std"].numpy()
        self.target_mean = normalization["target_mean"].numpy()
        self.target_std = normalization["target_std"].numpy()

    @torch.inference_mode()
    def predict_derivative_distribution(self, inputs):
        """
        Predict means and diagonal variances in physical units for raw input rows.
        """
        # square motor speeds in allocator order before standardizing
        inputs = np.asarray(inputs, dtype=np.float64)
        features = np.concatenate((inputs[..., :8], inputs[..., 8:]**2), axis=-1)

        # standardize the inputs and restore physical output units
        normalized = (features - self.input_mean) / self.input_std
        mean, variance = self.model(torch.as_tensor(normalized, dtype=torch.float32))
        return (mean.numpy() * self.target_std + self.target_mean,
                variance.numpy() * self.target_std**2)

    def predict_velocity_derivatives(self, x_prev, motor_speeds):
        """Predict the six mean body velocity derivatives in physical units."""
        mean, _ = self.predict_derivative_distribution(make_dynamics_inputs(x_prev, motor_speeds))
        return mean

    def __call__(self, x_prev, motor_speeds, dt):
        """
        Return the next 12-element FLU state after dt seconds.
        """
        # Calculate Rates
        derivatives = self.predict_velocity_derivatives(x_prev, motor_speeds)
        # Calculate i+1 Values
        return integrate_state(x_prev, derivatives, dt)
