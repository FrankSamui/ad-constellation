from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats as scipy_stats
from statsmodels.stats.multitest import multipletests


@dataclass
class SignificanceResult:
    mean_ig: np.ndarray
    std_ig: np.ndarray
    t_values: np.ndarray
    p_values: np.ndarray
    q_values: np.ndarray
    significant_mask: np.ndarray



def evaluate_significance(samples: np.ndarray, alpha: float = 0.05, min_abs_t: float = 2.0) -> SignificanceResult:
    mean_ig = np.mean(samples, axis=0)
    std_ig = np.std(samples, axis=0, ddof=1)
    sample_count = max(samples.shape[0], 1)
    safe_std = np.where(std_ig <= 1e-12, 1e-12, std_ig)
    t_values = mean_ig / (safe_std / np.sqrt(sample_count))
    p_values = 2.0 * scipy_stats.t.sf(np.abs(t_values), df=max(sample_count - 1, 1))
    _, q_values, _, _ = multipletests(p_values.reshape(-1), alpha=float(alpha), method='fdr_bh')
    q_values = q_values.reshape(p_values.shape)
    significant_mask = (q_values < float(alpha)) & (np.abs(t_values) >= float(min_abs_t))
    return SignificanceResult(mean_ig=mean_ig, std_ig=std_ig, t_values=t_values, p_values=p_values, q_values=q_values, significant_mask=significant_mask)
