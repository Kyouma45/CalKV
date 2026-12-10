"""RoPE application and exact inversion (HF half-split convention).

RoPE is an orthogonal per-position rotation R(pos) = cos·I + sin·J with J = rotate_half,
J² = −I, Jᵀ = −J. Hence R(pos)⁻¹ = cos·I − sin·J and pre-RoPE keys can be recovered
exactly from a post-RoPE KV cache (ANALYSIS Issue 9) — no need to store them separately.
"""
import torch


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x[..., : x.shape[-1] // 2], x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """x: (B, H, N, d); cos/sin: (B, N, d) as produced by HF rotary embedding modules."""
    return x * cos.unsqueeze(1) + rotate_half(x) * sin.unsqueeze(1)


def invert_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Exact inverse of apply_rope (valid when attention_scaling == 1, i.e. cos²+sin² = 1)."""
    return x * cos.unsqueeze(1) - rotate_half(x) * sin.unsqueeze(1)
