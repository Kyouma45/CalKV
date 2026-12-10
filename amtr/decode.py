"""Real prompt-compression inference (PLAN, December items 1-2): exact prefill -> compress the prompt KV ONCE -> decode
over the compressed prompt KV + all generated tokens (causal).

Per layer and KV head the compressed cache holds the kept prompt keys (post-RoPE) / values, plus, depending on the
method, Razor's compensation token (mean key / value of the dropped tokens with a log n bias) or CalKV's evicted-set
statistics (n, k̄, v̄; NoStateComp.stats). Nothing else of the prompt is stored. This is the same semantics as the
simulation path used for every v2 result (SelectAllocation + masked_attention + compensation / SelectBank readout on
the full sequence with masks); scripts/decode_parity.py checks the logits position by position.

    eng = CompressedKV(model, patcher, policy)       # policy None = full attention
    eng = CompressedKV(model, patcher, policy, layout="packed")  # December item 2: heads bucketed by kept length
    logits_last = eng.prefill(prompt_ids)            # (V,) logits at the last prompt position
    logits = eng.step(next_ids)                      # (T, V) teacher-forced or one token at a time
    out = eng.generate(prompt_ids, max_new_tokens=64, stop_ids={eos})
"""
from __future__ import annotations

import torch

from .competitors import SelectAllocation, merge_compensation

_FUSED_CACHE: dict = {}  # (id(bank), mode) -> compiled FusedCalKV, shared across engines (compile once per layer)
from .patching import AttentionPatcher


class CompressedKV:
    def __init__(self, model, patcher: AttentionPatcher, policy=None, q_chunk: int = 256, layout: str = "padded",
                 fused: str = "none", lora: dict | None = None, lora_merged: bool = False):
        """layout: "padded" (every KV head padded to the layer's longest kept set + mask; the parity-tested original) or
        "packed" (December item 2: KV heads grouped into buckets of identical kept length, so nothing is padded:
        under Razor the protected heads keep the whole prompt while the others keep sinks + window)."""
        assert layout in ("padded", "packed") and fused in ("none", "default", "reduce-overhead")
        self.model, self.p, self.policy, self.q_chunk, self.layout = model, patcher, policy, q_chunk, layout
        self.fused, self.fused_mods = fused, {}  # optimized re-measurement: compiled CalKV readout (amtr/fused.py)
        self.lora_mods, self.merged = None, None  # M3a at decode time: unmerged hooks or merged decode-time weights
        if lora is not None:
            from types import SimpleNamespace
            self.lora_src = SimpleNamespace(P=None)  # None during the prefill (exact prompt); 0 during decode steps
            if lora_merged:
                from .fused import MergedLoRA
                self.merged = MergedLoRA(model, lora)
            else:
                self.lora_mods = lora
                for l, m in lora.items():
                    m.attach(model.model.layers[l].self_attn, patcher, l, self.lora_src)
        self.alloc = SelectAllocation(patcher, policy) if policy is not None else None
        self.bank = bool(getattr(policy, "bank_merge", False))
        self.cache: dict[int, dict] = {}
        self.P = self.pos = None

    # ------------------------------------------------------------------ prefill + compression
    def _prefill_hook(self, l: int, P: int):
        def hook(ctx):
            out = ctx.full_attention()  # exact prefill (as in the simulation)
            keep, comp = self.policy.select(l, ctx, P) if self.policy is not None else (None, None)
            Hkv, d = ctx.k.shape[1], ctx.k.shape[-1]
            # fresh empty tensors (NOT zero-length views of k_r / v, which would pin the full prompt KV of every layer
            # until the first decode step; registration 5 §5: peak memory must reflect the compressed method)
            c = {"Kg": ctx.k_r.new_empty((Hkv, 0, d)), "Vg": ctx.v.new_empty((Hkv, 0, d)), "mask": None, "comp": None,
                 "stats": None}
            if self.layout == "packed":
                c["buckets"] = self._buckets(ctx, keep, Hkv, d)
                c["Kp"] = c["Vp"] = None
            if keep is None:
                if self.layout == "padded":
                    c["Kp"], c["Vp"] = ctx.k_r[0], ctx.v[0]
            else:
                if self.layout == "padded":
                    cnt = keep.sum(1)
                    Lmax = max(1, int(cnt.max()))
                    idx = torch.argsort((~keep).to(torch.int8), dim=1, stable=True)[:, :Lmax]  # kept positions first
                    gi = idx[..., None].expand(Hkv, Lmax, d)
                    c["Kp"], c["Vp"] = ctx.k_r[0].gather(1, gi), ctx.v[0].gather(1, gi)
                    c["mask"] = torch.arange(Lmax, device=keep.device)[None] < cnt[:, None]
                if self.bank:
                    c["stats"] = self.policy.banks[l].stats(ctx.k_r[:, :, :P], ctx.v[:, :, :P], ~keep)
                    if self.fused != "none":  # data-dependent branches precomputed at compression time
                        G_ = ctx.q.shape[1] // Hkv
                        c["any_evict"] = bool(c["stats"][0].max() > 0)
                        c["empty"] = (c["stats"][0] == 0).repeat_interleave(G_)[None, :, None]
                elif comp is not None and comp.any():  # Razor's compensation token (SelectAllocation._hook, kind "mean")
                    drop = (~keep) & comp[:, None]
                    n = drop.sum(1).clamp_min(1).float()
                    k_c = (drop[None, :, :, None] * ctx.k_r[:, :, :P].float()).sum(2) / n[None, :, None]
                    v_c = (drop[None, :, :, None] * ctx.v[:, :, :P].float()).sum(2) / n[None, :, None]
                    log_n = torch.where(drop.any(1), n.log(), torch.full_like(n, float("-inf")))
                    c["comp"] = (comp, k_c, v_c, log_n)
            self.cache[l] = c
            return out
        return hook

    @staticmethod
    def _buckets(ctx, keep, Hkv: int, d: int) -> list:
        """Packed layout: [(kv head indices, K (h, L_b, d), V (h, L_b, d))], one bucket per distinct kept length L_b;
        kept positions in prompt order (as the padded layout). keep None (full attention): one bucket, the whole prompt."""
        P = ctx.k_r.shape[2] if keep is None else keep.shape[1]
        if keep is None:
            return [(torch.arange(Hkv, device=ctx.k.device), ctx.k_r[0, :, :P], ctx.v[0, :, :P])]
        cnt = keep.sum(1)
        out = []
        for L_b in sorted(set(cnt.tolist())):
            heads = (cnt == L_b).nonzero().squeeze(1)
            idx = torch.argsort((~keep[heads]).to(torch.int8), dim=1, stable=True)[:, :L_b]
            gi = idx[..., None].expand(len(heads), L_b, d)
            out.append((heads, ctx.k_r[0, heads, :P].gather(1, gi), ctx.v[0, heads, :P].gather(1, gi)))
        return out

    @torch.no_grad()
    def prefill(self, prompt_ids: torch.Tensor) -> torch.Tensor:
        import time
        sync = (lambda: torch.cuda.synchronize()) if torch.cuda.is_available() else (lambda: None)  # noqa: E731
        P = len(prompt_ids)
        self.P = self.pos = P
        self.cache.clear()
        sync()
        t0 = time.time()
        if self.alloc is not None:
            self.alloc.prepare(self.model, prompt_ids, P)  # budgets, CAKE layer statistics, KVzip scoring
        sync()
        self.t_prepare = time.time() - t0  # the selector's own extra passes (CAKE / KVzip); 0 for Razor / full
        self.p.hooks.clear()
        for l in range(self.p.n_layers):
            self.p.hooks[l] = self._prefill_hook(l, P)
        t1 = time.time()
        try:
            out = self.model(prompt_ids[None].to(self.model.device), use_cache=False, logits_to_keep=1).logits[0, -1]
        finally:
            self.p.hooks.clear()
        sync()
        self.t_forward = time.time() - t1  # exact prefill + selection + cache build (gather / statistics)
        return out

    # ------------------------------------------------------------------ decode
    def _decode_hook(self, l: int):
        def hook(ctx):
            c = self.cache[l]
            B, Hq, T, d = ctx.q_r.shape
            Hkv = ctx.k.shape[1]
            G = Hq // Hkv
            Kg = torch.cat([c["Kg"], ctx.k_r[0]], 1)  # generated so far + the new tokens
            Vg = torch.cat([c["Vg"], ctx.v[0]], 1)
            Tprev = c["Kg"].shape[1]
            if self.layout == "packed":
                o_t, lse_t = self._packed_attention(ctx, c, Kg, Vg, Tprev)
            else:
                o_t, lse_t = self._padded_attention(ctx, c, Kg, Vg, Tprev)
            if self.bank and c["stats"] is not None and self.fused != "none":
                if c["any_evict"]:
                    if l not in self.fused_mods:
                        from .fused import FusedCalKV, compile_module
                        key = (id(self.policy.banks[l]), self.fused)
                        if key not in _FUSED_CACHE:
                            _FUSED_CACHE[key] = compile_module(FusedCalKV(self.policy.banks[l], ctx.scale), self.fused)
                        self.fused_mods[l] = _FUSED_CACHE[key]
                    _, nn_, kbar, vbar = c["stats"]
                    o_t = self.fused_mods[l](ctx.q, ctx.q_r, o_t, lse_t, c["empty"], nn_, kbar, vbar)
            elif self.bank and c["stats"] is not None:
                o_t = self.policy.banks[l].readout(ctx.q, ctx.q_r, o_t, lse_t, ctx.scale, c["stats"])
            elif c["comp"] is not None:
                comp, k_c, v_c, log_n = c["comp"]
                o_c, _ = merge_compensation(o_t, lse_t, ctx.q_r, k_c, v_c, log_n, ctx.scale)
                o_t = torch.where(comp.repeat_interleave(G)[None, :, None, None], o_c, o_t)
            c["Kg"], c["Vg"] = Kg, Vg
            return o_t.to(ctx.q.dtype)
        return hook

    def _packed_attention(self, ctx, c, Kg, Vg, Tprev):
        """Per bucket: softmax over [its kept prompt keys, the generated keys (causal)], no padding or mask."""
        B, Hq, T, d = ctx.q_r.shape
        Hkv = ctx.k.shape[1]
        G = Hq // Hkv
        qf = ctx.q_r.float().view(B, Hkv, G, T, d)
        o = torch.empty(B, Hkv, G, T, d, device=qf.device)
        lse = torch.empty(B, Hkv, G, T, device=qf.device)
        jg = torch.arange(Kg.shape[1], device=qf.device)
        for heads, Kb, Vb in c["buckets"]:
            Kbf, Kgb = Kb.float(), Kg[heads].float()
            Vall = torch.cat([Vb.float(), Vg[heads].float()], 1)
            qb = qf[:, heads]
            for a in range(0, T, self.q_chunk):
                b = min(T, a + self.q_chunk)
                sp = torch.einsum("bhgtd,hkd->bhgtk", qb[:, :, :, a:b], Kbf) * ctx.scale
                sg = torch.einsum("bhgtd,hkd->bhgtk", qb[:, :, :, a:b], Kgb) * ctx.scale
                vis = jg[None, :] <= (Tprev + torch.arange(a, b, device=qf.device))[:, None]
                sg = sg.masked_fill(~vis[None, None, None], float("-inf"))
                s = torch.cat([sp, sg], -1)
                lv = torch.logsumexp(s, -1)
                o[:, heads, :, a:b] = torch.exp(s - lv[..., None]) @ Vall[None, :, None]
                lse[:, heads, :, a:b] = lv
        return o.reshape(B, Hq, T, d), lse.reshape(B, Hq, T)

    def _padded_attention(self, ctx, c, Kg, Vg, Tprev):
        B, Hq, T, d = ctx.q_r.shape
        Hkv = ctx.k.shape[1]
        G = Hq // Hkv
        if True:  # the original (parity-tested) padded computation, unchanged
            Kp, Vp = c["Kp"].float(), c["Vp"].float()
            Kgf, Vgf = Kg.float(), Vg.float()
            V_all = torch.cat([Vp, Vgf], 1)
            qf = ctx.q_r.float().view(B, Hkv, G, T, d)
            o = torch.empty(B, Hkv, G, T, d, device=qf.device)
            lse = torch.empty(B, Hkv, G, T, device=qf.device)
            jg = torch.arange(Kg.shape[1], device=qf.device)
            for a in range(0, T, self.q_chunk):
                b = min(T, a + self.q_chunk)
                sp = torch.einsum("bhgtd,hkd->bhgtk", qf[:, :, :, a:b], Kp) * ctx.scale
                if c["mask"] is not None:
                    sp = sp.masked_fill(~c["mask"][None, :, None, None], float("-inf"))
                sg = torch.einsum("bhgtd,hkd->bhgtk", qf[:, :, :, a:b], Kgf) * ctx.scale
                vis = jg[None, :] <= (Tprev + torch.arange(a, b, device=qf.device))[:, None]  # causal among decode tokens
                sg = sg.masked_fill(~vis[None, None, None], float("-inf"))
                s = torch.cat([sp, sg], -1)
                lv = torch.logsumexp(s, -1)
                o[:, :, :, a:b] = torch.exp(s - lv[..., None]) @ V_all[None, :, None]
                lse[:, :, :, a:b] = lv
            return o.reshape(B, Hq, T, d), lse.reshape(B, Hq, T)

    @torch.no_grad()
    def step(self, ids: torch.Tensor) -> torch.Tensor:
        """Feed T tokens (teacher-forced or one generated token); returns their logits (T, V)."""
        T = len(ids)
        pos = torch.arange(self.pos, self.pos + T, device=self.model.device)[None]
        self.p.hooks.clear()
        for l in range(self.p.n_layers):
            self.p.hooks[l] = self._decode_hook(l)
        if self.lora_mods is not None:
            self.lora_src.P = 0  # every token of a decode step is a decode position
        if self.merged is not None:
            self.merged.on()
        try:
            out = self.model(ids[None].to(self.model.device), position_ids=pos, use_cache=False).logits[0]
        finally:
            self.p.hooks.clear()
            if self.lora_mods is not None:
                self.lora_src.P = None
            if self.merged is not None:
                self.merged.off()
        self.pos += T
        return out

    @torch.no_grad()
    def generate(self, prompt_ids: torch.Tensor, max_new_tokens: int, stop_ids=()) -> list[int]:
        logits = self.prefill(prompt_ids)
        out: list[int] = []
        for _ in range(max_new_tokens):
            t = int(logits.argmax())
            if t in stop_ids:
                break
            out.append(t)
            logits = self.step(torch.tensor([t]))[-1]
        return out

    def kv_tokens(self) -> dict:
        """Stored prompt KV token-equivalents (kept tokens; + 1 per compensation token / CalKV head) vs full."""
        if self.layout == "packed":
            kept = sum(int(Kb.shape[0] * Kb.shape[1]) for c in self.cache.values() for _, Kb, _ in c["buckets"])
            n_kv = sum(int(heads.numel()) for heads, _, _ in next(iter(self.cache.values()))["buckets"])
        else:
            kept = sum(int(c["mask"].sum()) if c["mask"] is not None else c["Kp"].shape[0] * c["Kp"].shape[1]
                       for c in self.cache.values())
        extra = sum(int(c["comp"][0].sum()) if c["comp"] is not None else 0 for c in self.cache.values())
        if self.bank:  # CalKV: 1 token-equivalent per KV head that evicted something (n, k̄, v̄)
            extra += sum(int((c["stats"][0] > 0).sum()) for c in self.cache.values() if c["stats"] is not None)
        hkv = n_kv if self.layout == "packed" else next(iter(self.cache.values()))["Kp"].shape[0]
        full = len(self.cache) * hkv * self.P
        return {"kept": kept, "extra": extra, "full": full, "fraction": (kept + extra) / full}

    def close(self):
        """Detach decode-time LoRA hooks (unmerged) so the model is clean for the next engine."""
        if self.lora_mods is not None:
            for m in self.lora_mods.values():
                m.detach()

    def cache_bytes(self) -> dict:
        """Bytes actually held by the compressed cache: prompt K / V (as stored: padded or packed), generated K / V, and
        Razor's compensation token / CalKV's statistics."""
        prompt = gen = extra = 0
        for c in self.cache.values():
            if self.layout == "packed":
                prompt += sum(Kb.nbytes + Vb.nbytes for _, Kb, Vb in c["buckets"])
            else:
                prompt += c["Kp"].nbytes + c["Vp"].nbytes + (c["mask"].nbytes if c["mask"] is not None else 0)
            gen += c["Kg"].nbytes + c["Vg"].nbytes
            for t in (c["comp"] or ())[1:] if c["comp"] is not None else ():
                extra += t.nbytes
            if c["stats"] is not None:
                extra += sum(t.nbytes for t in c["stats"])
        return {"prompt": prompt, "generated": gen, "extra": extra, "total": prompt + gen + extra}
