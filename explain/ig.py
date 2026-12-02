from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np
import torch


@dataclass
class IGResult:
    samples: np.ndarray
    mean: np.ndarray
    std: np.ndarray


class IntegratedGradientsRunner:
    def __init__(self, n_steps: int = 64) -> None:
        self.n_steps = int(n_steps)

    def run_repeated(self, input_tensor: torch.Tensor, baseline: torch.Tensor, repeats: int, noise_std: float, score_fn: Callable[[torch.Tensor], torch.Tensor], progress_callback: Optional[Callable[[int, int], None]] = None) -> IGResult:
        samples = []
        total_repeats = int(repeats)
        for index in range(total_repeats):
            noise = torch.randn_like(input_tensor) * float(noise_std)
            noisy_input = input_tensor + noise
            attr = self.run_once(noisy_input, baseline, score_fn)
            samples.append(attr.detach().cpu().numpy())
            if progress_callback is not None:
                progress_callback(index + 1, total_repeats)
        stacked = np.stack(samples, axis=0)
        return IGResult(samples=stacked, mean=stacked.mean(axis=0), std=stacked.std(axis=0, ddof=1))

    def run_once(self, input_tensor: torch.Tensor, baseline: torch.Tensor, score_fn: Callable[[torch.Tensor], torch.Tensor]) -> torch.Tensor:
        alphas = torch.linspace(0.0, 1.0, self.n_steps, device=input_tensor.device)
        total_gradients = torch.zeros_like(input_tensor)
        delta = input_tensor - baseline
        for alpha in alphas:
            x = baseline + alpha * delta
            x.requires_grad_(True)
            score = score_fn(x)
            gradient = torch.autograd.grad(score, x, retain_graph=False, create_graph=False)[0]
            total_gradients = total_gradients + gradient
        avg_gradients = total_gradients / float(self.n_steps)
        return delta * avg_gradients
