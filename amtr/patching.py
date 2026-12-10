"""Instance-level override of Qwen3/Llama-style attention forward with per-layer hooks.

The patched forward recomputes q/k/v with the model's own projections and norms, exposes both pre- and
post-RoPE tensors to an optional per-layer hook, and otherwise runs exact causal attention. Simulation only
(teacher-forced full sequences, `use_cache=False`, no padding).
"""
from __future__ import annotations

import types
from dataclasses import dataclass
from typing import Callable

import torch
import torch.nn.functional as F

from .attention_math import windowed_sdpa
from .rope import apply_rope


@dataclass
class AttnContext:
    layer_idx: int
    hidden: torch.Tensor  # (B, N, D) attention input (post input_layernorm)
    q: torch.Tensor  # (B, Hq, N, d) pre-RoPE (after q_norm)
    k: torch.Tensor  # (B, Hkv, N, d) pre-RoPE (after k_norm)
    v: torch.Tensor  # (B, Hkv, N, d)
    q_r: torch.Tensor  # post-RoPE
    k_r: torch.Tensor
    cos: torch.Tensor
    sin: torch.Tensor
    scale: float

    def full_attention(self) -> torch.Tensor:
        long_n = self.q_r.shape[2] > AttentionPatcher.chunked_above
        if long_n or (AttentionPatcher.chunked_grad_attention and torch.is_grad_enabled() and self.q_r.requires_grad):
            from .attention_math import causal_attention_chunked  # memory-safe backward (joint calibration)
            return causal_attention_chunked(self.q_r, self.k_r, self.v, self.scale)
        G = self.q_r.shape[1] // self.k_r.shape[1]
        kk = self.k_r.repeat_interleave(G, 1) if G > 1 else self.k_r
        vv = self.v.repeat_interleave(G, 1) if G > 1 else self.v
        return F.scaled_dot_product_attention(self.q_r, kk, vv, is_causal=True, scale=self.scale)


Hook = Callable[[AttnContext], "torch.Tensor | None"]


class AttentionPatcher:
    chunked_grad_attention = False  # set True for end-to-end training through full-attention layers
    # exact chunked attention (never materializes N x N) for very long sequences (extreme-context runs)
    chunked_above = int(__import__("os").environ.get("AMTR_CHUNKED_ATTN_ABOVE", "32768"))
    """Usage:
        p = AttentionPatcher(model); p.hooks[layer] = fn; model(ids, use_cache=False); p.remove()
    A hook returns the attention output (B, Hq, N, d) before o_proj, or None for exact attention.
    """

    def __init__(self, model):
        self.model = model
        self.layers = model.model.layers
        cfg = model.config
        self.n_layers = cfg.num_hidden_layers
        self.n_q = cfg.num_attention_heads
        self.n_kv = cfg.num_key_value_heads
        self.head_dim = getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads
        self.hooks: dict[int, Hook] = {}
        self._install()

    def _install(self):
        patcher = self

        def forward(attn, hidden_states, position_embeddings=None, attention_mask=None, past_key_values=None, **kw):
            if past_key_values is not None:
                raise RuntimeError("AttentionPatcher supports simulation only: call the model with use_cache=False")
            B, N, _ = hidden_states.shape
            shp = (B, N, -1, attn.head_dim)
            q = attn.q_proj(hidden_states).view(shp)
            k = attn.k_proj(hidden_states).view(shp)
            if hasattr(attn, "q_norm"):
                q, k = attn.q_norm(q), attn.k_norm(k)
            q, k = q.transpose(1, 2), k.transpose(1, 2)
            v = attn.v_proj(hidden_states).view(shp).transpose(1, 2)
            cos, sin = position_embeddings
            ctx = AttnContext(attn.layer_idx, hidden_states, q, k, v, apply_rope(q, cos, sin),
                              apply_rope(k, cos, sin), cos, sin, attn.scaling)
            hook = patcher.hooks.get(attn.layer_idx)
            out = hook(ctx) if hook is not None else None
            if out is None:
                out = ctx.full_attention()
            out = out.to(hidden_states.dtype).transpose(1, 2).reshape(B, N, -1)
            return attn.o_proj(out), None

        for layer in self.layers:
            layer.self_attn.forward = types.MethodType(forward, layer.self_attn)

    def remove(self):
        for layer in self.layers:
            if "forward" in layer.self_attn.__dict__:
                del layer.self_attn.forward
        self.hooks.clear()

    # ---- common hooks ---------------------------------------------------------------------------
    def set_eviction(self, evict: torch.Tensor, W: int, n_sink: int):
        """evict: bool (n_layers, n_kv). Evicted KV heads (and all their query heads) attend only to
        sinks + the last W tokens (StreamingLLM-style); others attend exactly."""
        G = self.n_q // self.n_kv
        for layer in range(self.n_layers):
            heads = evict[layer].nonzero().flatten().tolist()
            if not heads:
                self.hooks.pop(layer, None)
                continue

            def hook(ctx: AttnContext, heads=heads):
                out = ctx.full_attention()
                kv = torch.tensor(heads, device=out.device)
                qh = (kv[:, None] * G + torch.arange(G, device=out.device)[None]).flatten()
                out[:, qh] = windowed_sdpa(ctx.q_r[:, qh], ctx.k_r[:, kv], ctx.v[:, kv], W, n_sink)
                return out

            self.hooks[layer] = hook
