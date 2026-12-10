"""Scientific metrics for Neural RAM phase transitions, spectral analysis, and Shannon capacity."""

from __future__ import annotations

import math
from typing import Dict, List, Tuple

import numpy as np
from scipy.optimize import curve_fit
import torch


def binary_entropy(p: float) -> float:
    """Binary Shannon entropy H_2(p) in bits."""
    p = float(np.clip(p, 0.0, 1.0))
    if p <= 1e-12 or p >= 1.0 - 1e-12:
        return 0.0
    return float(-p * math.log2(p) - (1.0 - p) * math.log2(1.0 - p))


def shannon_bits_per_param(
    num_regs: int,
    bits_per_reg: int,
    bit_error_rate: float,
    num_state_params: int,
) -> Tuple[float, float]:
    """Compute total effective Shannon bits stored and effective bits per state parameter.

    Uses the exact binary symmetric channel (BSC) capacity:
        I_eff = N * B * (1 - H_2(min(p_b, 0.5)))
    """
    p_eff = min(float(bit_error_rate), 0.5)
    cap_per_bit = max(0.0, 1.0 - binary_entropy(p_eff))
    total_bits = float(num_regs * bits_per_reg * cap_per_bit)
    bits_per_param = total_bits / float(max(1, num_state_params))
    return total_bits, bits_per_param


def spectral_diagnostics(S: torch.Tensor) -> Dict[str, object]:
    """Compute exact SVD spectrum, effective rank, spectral entropy, and norms of S_t."""
    with torch.no_grad():
        s_vals = torch.linalg.svdvals(S.float()).cpu().numpy()
    s_sq = s_vals ** 2
    energy = float(np.sum(s_sq))
    if energy <= 1e-12:
        eff_rank = 0.0
        spec_entropy = 0.0
    else:
        p = s_sq / energy
        p_pos = p[p > 1e-15]
        spec_entropy = float(-np.sum(p_pos * np.log2(p_pos)))
        eff_rank = float(np.exp(-np.sum(p_pos * np.log(p_pos))))

    d = len(s_vals)
    idx_90 = min(d - 1, max(0, int(0.85 * d)))
    cond_85 = float(s_vals[0] / max(s_vals[idx_90], 1e-6)) if s_vals[0] > 0 else 0.0

    return {
        "singular_values": [round(float(x), 5) for x in s_vals],
        "sigma_max": float(s_vals[0]),
        "sigma_min": float(s_vals[-1]),
        "sigma_median": float(np.median(s_vals)),
        "frobenius_norm": float(math.sqrt(energy)),
        "effective_rank": eff_rank,
        "normalized_eff_rank": eff_rank / float(d),
        "spectral_entropy_bits": spec_entropy,
        "condition_ratio_85": cond_85,
    }


def _sigmoid_cliff(rho: np.ndarray, rho_c: float, k: float) -> np.ndarray:
    z = np.clip(k * (rho - rho_c), -60.0, 60.0)
    return 1.0 / (1.0 + np.exp(z))


def fit_phase_transition(
    rhos: List[float], recalls: List[float]
) -> Dict[str, float]:
    """Fit logistic phase-transition curve f(rho) = 1 / (1 + exp(k * (rho - rho_c))).

    Returns critical load rho_c, 95% CI half-width, steepness k,
    and 90%->10% transition width Delta_rho = 2*ln(9)/k.
    """
    x = np.asarray(rhos, dtype=np.float64)
    y = np.asarray(recalls, dtype=np.float64)

    # Check if curve actually transitions (e.g. KV-cache stays ~1.0)
    if float(np.min(y)) > 0.85:
        return {
            "rho_c": float("nan"),
            "rho_c_ci95": float("nan"),
            "steepness_k": 0.0,
            "transition_width_90_10": float("nan"),
            "r2": 1.0,
            "has_cliff": False,
        }

    try:
        popt, pcov = curve_fit(
            _sigmoid_cliff,
            x,
            y,
            p0=[0.75, 18.0],
            bounds=([0.05, 0.5], [2.5, 200.0]),
            maxfev=10000,
        )
        rho_c, k = float(popt[0]), float(popt[1])
        se_rho_c = float(np.sqrt(max(0.0, pcov[0, 0])))
        y_pred = _sigmoid_cliff(x, rho_c, k)
        ss_res = float(np.sum((y - y_pred) ** 2))
        ss_tot = float(np.sum((y - np.mean(y)) ** 2))
        r2 = 1.0 - ss_res / max(ss_tot, 1e-12)
        width = float(2.0 * math.log(9.0) / max(k, 1e-6))
        return {
            "rho_c": round(rho_c, 4),
            "rho_c_ci95": round(1.96 * se_rho_c, 4),
            "steepness_k": round(k, 3),
            "transition_width_90_10": round(width, 4),
            "r2": round(r2, 4),
            "has_cliff": True,
        }
    except Exception:
        return {
            "rho_c": float("nan"),
            "rho_c_ci95": float("nan"),
            "steepness_k": 0.0,
            "transition_width_90_10": float("nan"),
            "r2": 0.0,
            "has_cliff": False,
        }


def compute_burst_stats(
    step_new_bit_flips: List[int],
    step_collateral_reg_flips: List[int],
) -> Dict[str, float]:
    """Summarize bit-flip error bursts triggered by rank-1 associative write collisions."""
    arr = np.asarray(step_new_bit_flips, dtype=np.float64)
    col = np.asarray(step_collateral_reg_flips, dtype=np.float64)
    nonzero = arr[arr > 0]
    return {
        "total_new_bit_flips": int(np.sum(arr)),
        "num_flip_events": int(len(nonzero)),
        "mean_burst_bits": float(np.mean(nonzero)) if len(nonzero) > 0 else 0.0,
        "p95_burst_bits": float(np.percentile(nonzero, 95)) if len(nonzero) > 0 else 0.0,
        "max_burst_bits": int(np.max(nonzero)) if len(nonzero) > 0 else 0,
        "mean_collateral_regs_per_write": float(np.mean(col)) if len(col) > 0 else 0.0,
        "max_collateral_regs_single_write": int(np.max(col)) if len(col) > 0 else 0,
    }
