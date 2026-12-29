import torch
from torch import nn

from ..models.get_model import load_model


class MCDropoutPredictor:
    def __init__(self, checkpoint_path, device="cpu"):
        """
        Load a trained network once and enable dropout layers for MC inference.
        """
        self.device = torch.device(device)
        self.model, self.normalization, self.num_samples = load_model(checkpoint_path, self.device)
        # keep evaluation mode except for the dropout layers
        for layer in self.model.modules():
            if isinstance(layer, nn.Dropout):
                layer.train()

    def _normalize(self, inputs):
        # square motor speeds before standardizing, just as in the training loader
        x = torch.as_tensor(inputs, dtype=torch.float64, device=self.device)
        single_row = x.ndim == 1
        if single_row:
            x = x.unsqueeze(0)
        if x.ndim != 2 or not len(x) or x.shape[1] != self.model.input_dim:
            raise ValueError("Expected raw inputs of shape (12,) or (N, 12)")
        if not torch.isfinite(x).all():
            raise ValueError("Inputs must be finite")
        features = torch.cat((x[:, :8], x[:, 8:].square()), dim=1)
        norm = self.normalization
        return ((features - norm["input_mean"]) / norm["input_std"]).float(), single_row

    @torch.inference_mode()
    def predict_member(self, inputs):
        """Return one dropout draw's conditional mean and variance in physical units."""
        normalized, single_row = self._normalize(inputs)
        mean, variance = self.model(normalized)
        norm = self.normalization
        mean = mean * norm["target_std"] + norm["target_mean"]
        variance = variance * norm["target_std"].square()
        return tuple((value[0] if single_row else value).cpu().numpy() for value in (mean, variance))

    @torch.inference_mode()
    def predict(self, inputs, num_samples=None, batch_size=1024):
        """
        Predict in physical units from one raw input row or a batch of rows.

        Input order is u, v, w, p, q, r, roll, pitch, and four motor speeds
        in rad/s and allocator order. Each returned NumPy array follows the
        derivative order u_dot, v_dot, w_dot, p_dot, q_dot, r_dot. Variances
        are marginal per axis in squared physical units.
        """
        if num_samples is None:
            num_samples = self.num_samples
        if type(num_samples) is not int or num_samples < 2:
            raise ValueError("num_samples must be an integer of at least two")
        if type(batch_size) is not int or batch_size < 1:
            raise ValueError("batch_size must be a positive integer")
        normalized, single_row = self._normalize(inputs)
        norm = self.normalization
        output_mean = []
        output_aleatoric = []
        output_epistemic = []
        for batch in normalized.split(batch_size):
            # batch the MC draws; dropout draws a separate mask for every row and draw
            draws = batch.unsqueeze(0).expand(num_samples, -1, -1)
            means, variances = self.model(draws)
            output_mean.append(means.mean(dim=0))
            output_aleatoric.append(variances.mean(dim=0))
            output_epistemic.append(means.var(dim=0, unbiased=False))

        # restore units and apply the law of total variance
        mean = torch.cat(output_mean) * norm["target_std"] + norm["target_mean"]
        target_variance_scale = norm["target_std"].square()
        aleatoric = torch.cat(output_aleatoric) * target_variance_scale
        epistemic = torch.cat(output_epistemic) * target_variance_scale
        outputs = {
            "mean": mean,
            "aleatoric_variance": aleatoric,
            "epistemic_variance": epistemic,
            "total_variance": aleatoric + epistemic,
        }
        return {name: (value[0] if single_row else value).cpu().numpy() for name, value in outputs.items()}
