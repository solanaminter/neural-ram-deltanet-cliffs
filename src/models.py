"""Exact PyTorch implementations of Gated DeltaNet, GLA/Mamba SSM, and Softmax KV-Cache.

Includes:
  1. Associative Neural RAM execution engines (Experiment A, C, D) operating directly
     on state matrices S_t in R^{d x d} with 8-bit bipolar subspace value encoding,
     enabling exact bit-level flip detection, SVD spectral tracking, and Shannon capacity.
  2. End-to-end trainable multi-layer PyTorch sequence models (Experiment B) with
     matched parameter counts and state dimensions d in {32, 64, 128}.
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.datasets import BYTE_BITS, MAX_REGS_LM, NUM_OPS_LM, NUM_VALS_LM, VAL_MASK_LM


# =============================================================================
# 1. Associative Neural RAM Modules (Exact State-Matrix Execution)
# =============================================================================

class NeuralRAMCodebook:
    """Register address keys K in R^{N x d} and 8-bit subspace value encoder/decoder.

    Each 8-bit value v in {0..255} is encoded across 8 mutually orthogonal subspaces
    of R^d (each of width d // 8), with bipolar (+/- 1) amplitudes normalized to unit
    L2 norm. Decoding projects onto each bit-plane subspace and takes the sign, giving
    exact bit-level readout and Hamming bit-flip measurements.
    """

    def __init__(
        self,
        num_regs: int,
        d: int,
        seed: int = 42,
        key_geometry: str = "isotropic",
        key_corr: float = 0.25,
        device: torch.device = torch.device("cpu"),
    ) -> None:
        assert d % BYTE_BITS == 0, f"State dim d={d} must be divisible by {BYTE_BITS}"
        self.num_regs = num_regs
        self.d = d
        self.key_geometry = key_geometry
        self.device = device

        g = torch.Generator(device="cpu")
        g.manual_seed(seed)

        # Build register address keys K: shape (num_regs, d), unit L2 norm
        if key_geometry == "isotropic":
            raw = torch.randn(num_regs, d, generator=g)
            self.keys = F.normalize(raw, p=2, dim=-1).to(device)
        elif key_geometry == "orthonormal":
            # QR orthonormal up to min(num_regs, d), then isotropic overflow beyond d
            if num_regs <= d:
                raw = torch.randn(d, d, generator=g)
                q, _ = torch.linalg.qr(raw)
                self.keys = q[:num_regs].to(device)
            else:
                raw = torch.randn(d, d, generator=g)
                q, _ = torch.linalg.qr(raw)
                extra = F.normalize(torch.randn(num_regs - d, d, generator=g), p=2, dim=-1)
                self.keys = torch.cat([q, extra], dim=0).to(device)
        elif key_geometry == "correlated":
            # Shared common direction + isotropic component => pairwise corr ~ key_corr
            common = F.normalize(torch.randn(1, d, generator=g), p=2, dim=-1)
            indep = F.normalize(torch.randn(num_regs, d, generator=g), p=2, dim=-1)
            mix = math.sqrt(key_corr) * common + math.sqrt(1.0 - key_corr) * indep
            self.keys = F.normalize(mix, p=2, dim=-1).to(device)
        else:
            raise ValueError(f"Unknown key_geometry: {key_geometry}")

        # Build 8 orthogonal bit-plane readout vectors U: shape (8, d)
        # Using random orthogonal rotation so bit planes are spread across all coords
        rot_raw = torch.randn(d, d, generator=g)
        rot_q, _ = torch.linalg.qr(rot_raw)
        sub_w = d // BYTE_BITS
        bit_planes = torch.zeros(BYTE_BITS, d)
        for b in range(BYTE_BITS):
            # Equal-weight combination of sub_w orthogonal columns, normalized to unit norm
            vec = rot_q[:, b * sub_w : (b + 1) * sub_w].sum(dim=1)
            bit_planes[b] = F.normalize(vec, p=2, dim=0)
        self.bit_planes = bit_planes.to(device)  # (8, d), orthonormal rows!

        # Precompute value embeddings for all 256 8-bit values: (256, d)
        vals = torch.arange(256, dtype=torch.long)
        bits = torch.stack([(vals >> b) & 1 for b in range(BYTE_BITS)], dim=1).float()  # (256, 8)
        bipolar = 2.0 * bits - 1.0  # {-1, +1}
        self.bit_table = bits.to(device)  # (256, 8) in {0, 1}
        # Scale by 1/sqrt(8) so every value vector has exact unit L2 norm
        self.val_vectors = (bipolar.to(device) @ self.bit_planes) / math.sqrt(BYTE_BITS)  # (256, d)

    def encode_value(self, val_int: int) -> torch.Tensor:
        return self.val_vectors[val_int]

    def decode_batch(self, v_hat: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Decode (N, d) retrieved vectors into (N,) uint8 ints and (N, 8) bit predictions."""
        # Projections onto orthonormal bit planes: (N, 8)
        logits = v_hat @ self.bit_planes.T  # ideal value is +/- 1/sqrt(8)
        pred_bits = (logits >= 0.0).long()  # (N, 8)
        weights = (1 << torch.arange(BYTE_BITS, device=v_hat.device, dtype=torch.long))
        pred_vals = (pred_bits * weights).sum(dim=-1)
        return pred_vals, pred_bits


class GatedDeltaNetRAM:
    """Exact Gated DeltaNet state-matrix RAM:
        S_t = alpha_t * S_{t-1} + beta_t * (v_t - alpha_t * S_{t-1} k_t) k_t^T
    """

    def __init__(
        self,
        d: int,
        alpha: float = 0.9995,
        beta: float = 1.0,
        adaptive_gate: bool = False,
        device: torch.device = torch.device("cpu"),
    ) -> None:
        self.d = d
        self.alpha_base = alpha
        self.beta = beta
        self.adaptive_gate = adaptive_gate
        self.device = device
        self.S = torch.zeros(d, d, device=device, dtype=torch.float32)
        self.last_alpha = alpha

    def reset(self) -> None:
        self.S.zero_()
        self.last_alpha = self.alpha_base

    def write(self, k: torch.Tensor, v: torch.Tensor) -> float:
        # k, v: (d,)
        if self.adaptive_gate:
            # Data-dependent forgetting gate: gently decays more under high retrieval norm
            pred_norm = torch.linalg.norm(self.S @ k).item()
            alpha_t = float(max(0.92, min(0.9995, self.alpha_base - 0.008 * max(0.0, pred_norm - 1.0))))
        else:
            alpha_t = self.alpha_base
        self.last_alpha = alpha_t
        S_decayed = alpha_t * self.S
        err = v - (S_decayed @ k)
        self.S = S_decayed + self.beta * torch.outer(err, k)
        return alpha_t

    def read_all(self, keys: torch.Tensor) -> torch.Tensor:
        # keys: (N, d) -> returns (N, d) retrieved vectors S @ k_i
        return keys @ self.S.T


class GLAMambaRAM:
    """GLA / Mamba-style Linear SSM RAM (gated outer-product, NO delta erasure):
        S_t = alpha_t * S_{t-1} + beta_t * v_t k_t^T
    """

    def __init__(
        self,
        d: int,
        alpha: float = 0.995,
        beta: float = 1.0,
        device: torch.device = torch.device("cpu"),
    ) -> None:
        self.d = d
        self.alpha = alpha
        self.beta = beta
        self.device = device
        self.S = torch.zeros(d, d, device=device, dtype=torch.float32)
        self.last_alpha = alpha

    def reset(self) -> None:
        self.S.zero_()

    def write(self, k: torch.Tensor, v: torch.Tensor) -> float:
        self.S = self.alpha * self.S + self.beta * torch.outer(v, k)
        return self.alpha

    def read_all(self, keys: torch.Tensor) -> torch.Tensor:
        return keys @ self.S.T


class SoftmaxKVCacheRAM:
    """Exact Softmax KV-Cache RAM storing full (k_tau, v_tau) history.

    Uses sharp temperature scaling (tau = 0.0002) plus a causal recency bias
    (analogous to RoPE/ALiBi recency preference in trained attention heads) so
    that repeated overwrites to the same register key retrieve the latest write.
    """

    def __init__(
        self,
        d: int,
        temperature: float = 0.0002,
        recency_bias: float = 0.12,
        device: torch.device = torch.device("cpu"),
    ) -> None:
        self.d = d
        self.temperature = temperature
        self.recency_bias = recency_bias
        self.device = device
        self.k_cache: list[torch.Tensor] = []
        self.v_cache: list[torch.Tensor] = []

    def reset(self) -> None:
        self.k_cache.clear()
        self.v_cache.clear()

    def write(self, k: torch.Tensor, v: torch.Tensor) -> float:
        self.k_cache.append(k)
        self.v_cache.append(v)
        return 1.0

    def read_all(self, keys: torch.Tensor) -> torch.Tensor:
        if not self.k_cache:
            return torch.zeros_like(keys)
        K = torch.stack(self.k_cache, dim=0)  # (T, d)
        V = torch.stack(self.v_cache, dim=0)  # (T, d)
        T = K.shape[0]
        # Similarity scores: (N, T)
        sim = (keys @ K.T) / self.temperature
        # Mild linear recency bias so newer overwrites strictly win over stale ones
        pos = torch.linspace(0.0, 1.0, T, device=self.device).unsqueeze(0)
        logits = sim + (self.recency_bias / self.temperature) * pos
        attn = F.softmax(logits, dim=-1)
        return attn @ V


# =============================================================================
# 2. End-to-End Trained PyTorch Sequence Models (Experiment B)
# =============================================================================

@torch.jit.script
def _deltanet_recurrence(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    alpha: torch.Tensor,
    beta: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    # q, k, v: (B, T, H, dh); alpha, beta: (B, T, H)
    B, T, H, dh = q.shape
    S = torch.zeros(B, H, dh, dh, device=q.device, dtype=q.dtype)
    outs = torch.empty(B, T, H, dh, device=q.device, dtype=q.dtype)
    for t in range(T):
        kt = k[:, t]  # (B, H, dh)
        vt = v[:, t]
        qt = q[:, t]
        at = alpha[:, t].unsqueeze(-1).unsqueeze(-1)
        bt = beta[:, t].unsqueeze(-1).unsqueeze(-1)
        S_dec = at * S
        Sk = torch.matmul(S_dec, kt.unsqueeze(-1)).squeeze(-1)
        err = vt - Sk
        S = S_dec + bt * (err.unsqueeze(-1) * kt.unsqueeze(-2))
        outs[:, t] = torch.matmul(S, qt.unsqueeze(-1)).squeeze(-1)
    return outs, S


@torch.jit.script
def _gla_recurrence(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    alpha: torch.Tensor,
    beta: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    B, T, H, dh = q.shape
    S = torch.zeros(B, H, dh, dh, device=q.device, dtype=q.dtype)
    outs = torch.empty(B, T, H, dh, device=q.device, dtype=q.dtype)
    for t in range(T):
        kt = k[:, t]
        vt = v[:, t]
        qt = q[:, t]
        at = alpha[:, t].unsqueeze(-1).unsqueeze(-1)
        bt = beta[:, t].unsqueeze(-1).unsqueeze(-1)
        S = at * S + bt * (vt.unsqueeze(-1) * kt.unsqueeze(-2))
        outs[:, t] = torch.matmul(S, qt.unsqueeze(-1)).squeeze(-1)
    return outs, S


class GatedDeltaNetBlock(nn.Module):
    """Exact PyTorch Gated DeltaNet recurrent attention block (Yang et al., 2024)."""

    def __init__(self, d_model: int, num_heads: int = 2) -> None:
        super().__init__()
        assert d_model % num_heads == 0
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_head = d_model // num_heads

        self.norm1 = nn.LayerNorm(d_model)
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)
        self.alpha_proj = nn.Linear(d_model, num_heads)
        self.beta_proj = nn.Linear(d_model, num_heads)
        # Initialize alpha bias high (~0.98) so memory starts retentive
        nn.init.constant_(self.alpha_proj.bias, 3.5)
        nn.init.constant_(self.beta_proj.bias, 0.0)

        self.norm2 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Linear(d_model * 2, d_model),
        )

    def forward(
        self, x: torch.Tensor, return_diagnostics: bool = False
    ) -> Tuple[torch.Tensor, Optional[Dict[str, torch.Tensor]]]:
        B, T, D = x.shape
        H, dh = self.num_heads, self.d_head
        h = self.norm1(x)

        q = F.normalize(self.q_proj(h).view(B, T, H, dh), p=2, dim=-1)
        k = F.normalize(self.k_proj(h).view(B, T, H, dh), p=2, dim=-1)
        v = self.v_proj(h).view(B, T, H, dh)
        alpha = torch.sigmoid(self.alpha_proj(h))  # (B, T, H)
        beta = 2.0 * torch.sigmoid(self.beta_proj(h))  # (B, T, H) in (0, 2)

        outs, S = _deltanet_recurrence(q, k, v, alpha, beta)
        out = outs.reshape(B, T, D)
        x = x + self.o_proj(out)
        x = x + self.mlp(self.norm2(x))

        diag = None
        if return_diagnostics:
            diag = {
                "final_S": S.detach(),
                "alpha_mean": alpha.detach().mean(),
                "alpha_std": alpha.detach().std(),
                "beta_mean": beta.detach().mean(),
            }
        return x, diag


class GLAMambaBlock(nn.Module):
    """Matched-parameter Gated Linear Attention / Mamba-style SSM block (no delta erasure)."""

    def __init__(self, d_model: int, num_heads: int = 2) -> None:
        super().__init__()
        assert d_model % num_heads == 0
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_head = d_model // num_heads

        self.norm1 = nn.LayerNorm(d_model)
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)
        self.alpha_proj = nn.Linear(d_model, num_heads)
        self.beta_proj = nn.Linear(d_model, num_heads)
        nn.init.constant_(self.alpha_proj.bias, 3.5)
        nn.init.constant_(self.beta_proj.bias, 0.0)

        self.norm2 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Linear(d_model * 2, d_model),
        )

    def forward(
        self, x: torch.Tensor, return_diagnostics: bool = False
    ) -> Tuple[torch.Tensor, Optional[Dict[str, torch.Tensor]]]:
        B, T, D = x.shape
        H, dh = self.num_heads, self.d_head
        h = self.norm1(x)

        q = F.normalize(self.q_proj(h).view(B, T, H, dh), p=2, dim=-1)
        k = F.normalize(self.k_proj(h).view(B, T, H, dh), p=2, dim=-1)
        v = self.v_proj(h).view(B, T, H, dh)
        alpha = torch.sigmoid(self.alpha_proj(h))
        beta = torch.sigmoid(self.beta_proj(h))

        outs, S = _gla_recurrence(q, k, v, alpha, beta)
        out = outs.reshape(B, T, D)
        x = x + self.o_proj(out)
        x = x + self.mlp(self.norm2(x))

        diag = None
        if return_diagnostics:
            diag = {
                "final_S": S.detach(),
                "alpha_mean": alpha.detach().mean(),
                "alpha_std": alpha.detach().std(),
                "beta_mean": beta.detach().mean(),
            }
        return x, diag


class SoftmaxKVCacheBlock(nn.Module):
    """Matched-parameter causal Softmax KV-Cache Transformer block."""

    def __init__(self, d_model: int, num_heads: int = 2) -> None:
        super().__init__()
        assert d_model % num_heads == 0
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_head = d_model // num_heads

        self.norm1 = nn.LayerNorm(d_model)
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)

        self.norm2 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Linear(d_model * 2, d_model),
        )

    def forward(
        self, x: torch.Tensor, return_diagnostics: bool = False
    ) -> Tuple[torch.Tensor, Optional[Dict[str, torch.Tensor]]]:
        B, T, D = x.shape
        H, dh = self.num_heads, self.d_head
        h = self.norm1(x)

        q = self.q_proj(h).view(B, T, H, dh).transpose(1, 2)  # (B, H, T, dh)
        k = self.k_proj(h).view(B, T, H, dh).transpose(1, 2)
        v = self.v_proj(h).view(B, T, H, dh).transpose(1, 2)

        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        out = out.transpose(1, 2).contiguous().reshape(B, T, D)
        x = x + self.o_proj(out)
        x = x + self.mlp(self.norm2(x))

        diag = None
        if return_diagnostics:
            diag = {"alpha_mean": torch.tensor(1.0, device=x.device)}
        return x, diag


class BytecodeLM(nn.Module):
    """2-layer matched-parameter sequence model for compiled composite bytecode execution."""

    def __init__(
        self,
        arch: str,
        d_model: int,
        num_heads: int = 1,
        num_layers: int = 2,
        max_seq_len: int = 512,
    ) -> None:
        super().__init__()
        self.arch = arch
        self.d_model = d_model
        self.op_emb = nn.Embedding(NUM_OPS_LM, d_model)
        self.reg_emb = nn.Embedding(MAX_REGS_LM, d_model)
        self.val_emb = nn.Embedding(VAL_MASK_LM + 1, d_model)
        self.pos_emb = nn.Embedding(max_seq_len, d_model)

        block_cls = {
            "deltanet": GatedDeltaNetBlock,
            "gla": GLAMambaBlock,
            "kvcache": SoftmaxKVCacheBlock,
        }[arch]
        self.blocks = nn.ModuleList([block_cls(d_model, num_heads=num_heads) for _ in range(num_layers)])
        self.norm_f = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, NUM_VALS_LM, bias=False)

    def count_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def forward(
        self,
        op_ids: torch.Tensor,
        reg_ids: torch.Tensor,
        val_ids: torch.Tensor,
        return_diagnostics: bool = False,
    ) -> Tuple[torch.Tensor, list]:
        B, T = op_ids.shape
        pos = torch.arange(T, device=op_ids.device).unsqueeze(0)
        x = self.op_emb(op_ids) + self.reg_emb(reg_ids) + self.val_emb(val_ids) + self.pos_emb(pos)
        diags = []
        for blk in self.blocks:
            x, d_out = blk(x, return_diagnostics=return_diagnostics)
            if return_diagnostics and d_out is not None:
                diags.append(d_out)
        logits = self.lm_head(self.norm_f(x))
        return logits, diags
