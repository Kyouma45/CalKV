"""Registration 5 §5 (filed zcb89; PLAN 3a6ef29): real decoding from a compressed cache at batch size B.

B different prompts of the SAME length are each prefilled exactly and compressed one at a time (as amtr/decode.py:
exact prefill, the method's selection, Razor's compensation token or CalKV's evicted-set statistics); only the
compressed pieces are kept, so each prompt's full KV is released when its forward pass ends. The B compressed caches
are then merged into one batched layout and decoded together.

Batched layout, per layer: KV heads grouped into buckets by their kept length (as the packed layout of
amtr/decode.py). When kept counts differ across the batch (CAKE), each head is padded within the batch to the largest
kept count of that head, with a mask; the padding is reported (`padding()`). RazorAttention's kept sets are the same
for every prompt, so it needs no padding.

CalKV's readout skips the heads that evict nothing in every sequence of the batch (RazorAttention's protected heads):
`SkipCalKV` runs NoStateComp.readout's math on the remaining heads only; a skipped head's output is o_X, which is
exactly what the full readout gives it (lambda = 1 when n = 0).

Each changed path is checked for fp32 parity with the simulated evaluation before any timing (scripts/batch_parity.py):
KV release (B = 1), skip-protected readout (B = 1), batched layout (B = 2, each sequence vs its own simulation).

    eng = BatchedCompressedKV(model, patcher, policy_fn)   # policy_fn() -> a fresh policy per prompt (None: full)
    last = eng.prefill([ids_0, ids_1, ...])                # (B, V) logits at each prompt's last position
    logits = eng.step(next_ids)                            # next_ids (B, T) -> (B, T, V)
"""
from __future__ import annotations

import time

import torch
import torch.nn as nn
import torch.nn.functional as F

from .competitors import SelectAllocation
from .patching import AttentionPatcher

_SKIP_CACHE: dict = {}  # (id(bank), ev heads, mode) -> (compiled) SkipCalKV, shared across engines


class SkipCalKV(nn.Module):
    """NoStateComp.readout (the same math, per head) on the KV heads `ev` that evict something in at least one sequence
    of the batch, with per-sequence statistics; every other query head returns o_X unchanged."""

    def __init__(self, bank, scale: float, ev: torch.Tensor, G: int):
        super().__init__()
        ev = ev.to(bank.w1.device)
        qh = (ev[:, None] * G + torch.arange(G, device=ev.device)[None]).flatten()
        self.scale, self.G = float(scale), G
        self.register_buffer("ev", ev, persistent=False)
        self.register_buffer("qh", qh, persistent=False)
        for n in ("w1", "b1", "w2", "b2"):  # per KV head
            self.register_buffer(n, getattr(bank, n).detach()[ev], persistent=False)
        for n in ("z_w1", "z_b1", "z_w2", "z_b2"):  # per query head
            self.register_buffer(n, getattr(bank, n).detach()[qh], persistent=False)

    def forward(self, q_dec, q_r_dec, o_X, lse_X, empty, nn_, kbar, vbar):
        """q_dec / q_r_dec / o_X: (B, Hq, T, d); lse_X: (B, Hq, T); empty: (B, Hq) bool (n == 0 for that sequence);
        nn_: (B, Hkv) (n clamped >= 1); kbar / vbar: (B, Hkv, d). Returns (B, Hq, T, d) float."""
        qh, ev, G = self.qh, self.ev, self.G
        q, q_r = q_dec[:, qh].float(), q_r_dec[:, qh].float()
        oX, lX, emp = o_X[:, qh].float(), lse_X[:, qh].float(), empty[:, qh]
        nn_e, kb, vb = nn_[:, ev], kbar[:, ev], vbar[:, ev]
        B, Hq, Tq, d = q.shape
        Hkv = kb.shape[1]
        q_hat = F.normalize(q, dim=-1)
        rms = lambda x: x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-6)  # noqa: E731
        kq = kb[:, :, None, None].expand(B, Hkv, G, Tq, d)
        vq = vb[:, :, None, None].expand(B, Hkv, G, Tq, d)
        x = torch.cat([q_hat.view(B, Hkv, G, Tq, d), rms(vq), rms(kq)], -1)
        h = F.silu(torch.einsum("hid,bhgtd->bhgti", self.w1, x) + self.b1[None, :, None, None])
        corr = torch.einsum("hdi,bhgti->bhgtd", self.w2, h) + self.b2[None, :, None, None]
        oE = (vq + corr).reshape(B, Hq, Tq, d)
        sbar = self.scale * torch.einsum("bhgtd,bhd->bhgt", q_r.view(B, Hkv, G, Tq, d), kb).reshape(B, Hq, Tq)
        logn = torch.log(nn_e).repeat_interleave(G, 1)[:, :, None].expand(B, Hq, Tq)
        zf = torch.cat([q_hat, logn[..., None], sbar[..., None]], -1)
        hz = F.silu(torch.einsum("hid,bhtd->bhti", self.z_w1, zf) + self.z_b1[None, :, None])
        zeta = logn + sbar + torch.einsum("hi,bhti->bht", self.z_w2, hz) + self.z_b2[None, :, None]
        lam = torch.sigmoid(lX - zeta)
        lam = torch.where(emp[:, :, None], torch.ones_like(lam), lam)
        out = o_X.float().clone()
        out[:, qh] = lam[..., None] * oX + (1 - lam[..., None]) * oE
        return out


def merge_compensation_batched(o_t, lse_t, q_r, k_c, v_c, log_n, scale: float):
    """competitors.merge_compensation with per-sequence log n: k_c, v_c (B, Hkv, d); log_n (B, Hkv)."""
    B, Hq, Tq, _ = q_r.shape
    G = Hq // k_c.shape[1]
    kq = k_c.repeat_interleave(G, 1).float()
    vq = v_c.repeat_interleave(G, 1).float()
    s_c = torch.einsum("bhqd,bhd->bhq", q_r.float(), kq) * scale + log_n.repeat_interleave(G, 1)[:, :, None]
    lse = torch.logaddexp(lse_t, s_c)
    return torch.exp(lse_t - lse)[..., None] * o_t + torch.exp(s_c - lse)[..., None] * vq[:, :, None]


class BatchedCompressedKV:
    def __init__(self, model, patcher: AttentionPatcher, policy_fn, q_chunk: int = 256, fused: str = "none",
                 lora: dict | None = None, lora_merged: bool = False):
        """policy_fn: callable returning a fresh policy for each prompt (None: full attention). fused: compile mode of
        the skip-protected CalKV readout ("none" = eager; "default" = Inductor; "reduce-overhead" = CUDA graphs)."""
        assert fused in ("none", "default", "reduce-overhead")
        self.model, self.p, self.policy_fn, self.q_chunk, self.fused = model, patcher, policy_fn, q_chunk, fused
        self.lora_mods, self.merged = None, None
        if lora is not None:
            from types import SimpleNamespace
            self.lora_src = SimpleNamespace(P=None)  # None during the prefills (exact prompts); 0 during decode steps
            if lora_merged:
                from .fused import MergedLoRA
                self.merged = MergedLoRA(model, lora)
            else:
                self.lora_mods = lora
                for l, m in lora.items():
                    m.attach(model.model.layers[l].self_attn, patcher, l, self.lora_src)
        self.cache: dict[int, dict] = {}
        self.banks = None
        self.P = self.pos = None
        self.t_prefill: list[float] = []  # per prompt: selector passes + exact prefill + compression
        self.t_prepare: list[float] = []

    # ------------------------------------------------------------------ prefill + compression (one prompt at a time)
    def _prefill_hook(self, l: int, P: int, pol, store: dict):
        def hook(ctx):
            out = ctx.full_attention()  # exact prefill (as in the simulation)
            keep, comp = pol.select(l, ctx, P) if pol is not None else (None, None)
            Hkv = ctx.k.shape[1]
            e = {"comp": None, "stats": None}
            if keep is None:  # every prompt position kept (views of this prompt's K / V; copied at the merge)
                e["cnt"] = [P] * Hkv
                e["K"] = [ctx.k_r[0, h, :P] for h in range(Hkv)]
                e["V"] = [ctx.v[0, h, :P] for h in range(Hkv)]
            else:
                e["cnt"] = keep.sum(1).tolist()
                idx = [keep[h].nonzero().squeeze(1) for h in range(Hkv)]  # kept positions in prompt order
                e["K"] = [ctx.k_r[0, h, :P].index_select(0, idx[h]) for h in range(Hkv)]  # copies
                e["V"] = [ctx.v[0, h, :P].index_select(0, idx[h]) for h in range(Hkv)]
                if getattr(pol, "bank_merge", False):
                    e["stats"] = pol.banks[l].stats(ctx.k_r[:, :, :P], ctx.v[:, :, :P], ~keep)
                elif comp is not None and comp.any():  # Razor's compensation token (as amtr/decode.py)
                    drop = (~keep) & comp[:, None]
                    n = drop.sum(1).clamp_min(1).float()
                    k_c = (drop[None, :, :, None] * ctx.k_r[:, :, :P].float()).sum(2) / n[None, :, None]
                    v_c = (drop[None, :, :, None] * ctx.v[:, :, :P].float()).sum(2) / n[None, :, None]
                    log_n = torch.where(drop.any(1), n.log(), torch.full_like(n, float("-inf")))
                    e["comp"] = (comp, k_c, v_c, log_n)
            store[l] = e
            return out
        return hook

    @torch.no_grad()
    def prefill(self, prompts: list) -> torch.Tensor:
        cuda = torch.cuda.is_available()
        sync = torch.cuda.synchronize if cuda else (lambda: None)
        P = len(prompts[0])
        assert all(len(x) == P for x in prompts), "a batch holds prompts of the same length"
        self.P = self.pos = P
        self.cache.clear()
        per_seq, last = [], []
        for ids in prompts:
            pol = self.policy_fn()
            if pol is not None and getattr(pol, "bank_merge", False):
                self.banks = pol.banks
            sync()
            t0 = time.time()
            if pol is not None:
                SelectAllocation(self.p, pol).prepare(self.model, ids, P)  # budgets, CAKE layer statistics
            sync()
            t1 = time.time()
            store: dict = {}
            self.p.hooks.clear()
            for l in range(self.p.n_layers):
                self.p.hooks[l] = self._prefill_hook(l, P, pol, store)
            try:
                last.append(self.model(ids[None].to(self.model.device), use_cache=False, logits_to_keep=1).logits[0, -1])
            finally:
                self.p.hooks.clear()
            sync()
            self.t_prepare.append(t1 - t0)
            self.t_prefill.append(time.time() - t0)
            per_seq.append(store)
        for l in range(self.p.n_layers):  # merge layer by layer, releasing the per-prompt pieces as we go
            self.cache[l] = self._merge([s.pop(l) for s in per_seq], l)
        return torch.stack(last)

    def _merge(self, ents: list, l: int) -> dict:
        B, Hkv = len(ents), len(ents[0]["cnt"])
        k0, v0 = ents[0]["K"][0], ents[0]["V"][0]
        dev, d = k0.device, k0.shape[-1]
        cnt = torch.tensor([e["cnt"] for e in ents])  # (B, Hkv), CPU
        Lh = cnt.max(0).values
        buckets = []
        for L_b in sorted(set(Lh.tolist())):
            heads = (Lh == L_b).nonzero().squeeze(1)
            K = k0.new_zeros((B, len(heads), L_b, d))
            V = v0.new_zeros((B, len(heads), L_b, d))
            for i, e in enumerate(ents):
                for j, h in enumerate(heads.tolist()):
                    n = e["cnt"][h]
                    K[i, j, :n] = e["K"][h]
                    V[i, j, :n] = e["V"][h]
            c_b = cnt[:, heads]
            mask = None
            if bool((c_b < L_b).any()):
                mask = (torch.arange(L_b)[None, None] < c_b[..., None]).to(dev)  # (B, h, L_b)
            buckets.append((heads.to(dev), K, V, mask, int(c_b.sum())))
        for e in ents:
            e["K"] = e["V"] = None
        G = self.p.n_q // Hkv
        c = {"buckets": buckets, "cnt": cnt, "comp": None, "stats": None, "skip": None,
             "Kg": k0.new_empty((B, Hkv, 0, d)), "Vg": v0.new_empty((B, Hkv, 0, d))}
        del k0, v0
        if any(e["stats"] is not None for e in ents):
            zero = next(e["stats"] for e in ents if e["stats"] is not None)
            st = [e["stats"] if e["stats"] is not None else  # a prompt that kept everything in this layer: n = 0
                  (torch.zeros_like(zero[0]), torch.ones_like(zero[1]), torch.zeros_like(zero[2]), torch.zeros_like(zero[3]))
                  for e in ents]
            n_h = torch.stack([s[0] for s in st])  # (B, Hkv)
            nn_ = torch.stack([s[1] for s in st])
            kbar = torch.cat([s[2] for s in st])  # (B, Hkv, d)
            vbar = torch.cat([s[3] for s in st])
            c["stats"] = (n_h, nn_, kbar, vbar)
            c["empty"] = (n_h == 0).repeat_interleave(G, 1)  # (B, Hq)
            ev = (n_h > 0).any(0).nonzero().squeeze(1)
            if len(ev):
                key = (id(self.banks[l]), tuple(ev.tolist()), self.fused)
                if key not in _SKIP_CACHE:
                    from .fused import compile_module
                    m = SkipCalKV(self.banks[l], self._scale(), ev, G)
                    _SKIP_CACHE[key] = compile_module(m, self.fused)
                c["skip"] = _SKIP_CACHE[key]
        comps = [e["comp"] for e in ents]
        if any(x is not None for x in comps):
            assert all(x is not None and torch.equal(x[0], comps[0][0]) for x in comps), \
                "compensation heads must be the same across the batch (RazorAttention's static selection)"
            c["comp"] = (comps[0][0], torch.cat([x[1] for x in comps]), torch.cat([x[2] for x in comps]),
                         torch.stack([x[3] for x in comps]))
        return c

    def _scale(self) -> float:
        return float(self.model.model.layers[0].self_attn.scaling)

    # ------------------------------------------------------------------ decode (all B sequences together)
    def _decode_hook(self, l: int):
        def hook(ctx):
            c = self.cache[l]
            B, Hq, T, d = ctx.q_r.shape
            Hkv = ctx.k.shape[1]
            G = Hq // Hkv
            Kg = torch.cat([c["Kg"], ctx.k_r], 2)  # (B, Hkv, generated so far + T, d)
            Vg = torch.cat([c["Vg"], ctx.v], 2)
            Tprev = c["Kg"].shape[2]
            qf = ctx.q_r.float().view(B, Hkv, G, T, d)
            o = torch.empty(B, Hkv, G, T, d, device=qf.device)
            lse = torch.empty(B, Hkv, G, T, device=qf.device)
            jg = torch.arange(Kg.shape[2], device=qf.device)
            for heads, Kb, Vb, mb, _ in c["buckets"]:
                Kbf, Kgb = Kb.float(), Kg[:, heads].float()
                Vall = torch.cat([Vb.float(), Vg[:, heads].float()], 2)  # (B, h, L_b + Tg, d)
                qb = qf[:, heads]
                for a in range(0, T, self.q_chunk):
                    b = min(T, a + self.q_chunk)
                    sp = torch.einsum("bhgtd,bhkd->bhgtk", qb[:, :, :, a:b], Kbf) * ctx.scale
                    if mb is not None:
                        sp = sp.masked_fill(~mb[:, :, None, None], float("-inf"))
                    sg = torch.einsum("bhgtd,bhkd->bhgtk", qb[:, :, :, a:b], Kgb) * ctx.scale
                    vis = jg[None, :] <= (Tprev + torch.arange(a, b, device=qf.device))[:, None]
                    sg = sg.masked_fill(~vis[None, None, None], float("-inf"))
                    s = torch.cat([sp, sg], -1)
                    lv = torch.logsumexp(s, -1)
                    o[:, heads, :, a:b] = torch.exp(s - lv[..., None]) @ Vall[:, :, None]
                    lse[:, heads, :, a:b] = lv
            o_t, lse_t = o.reshape(B, Hq, T, d), lse.reshape(B, Hq, T)
            if c["stats"] is not None:
                if c["skip"] is not None:
                    _, nn_, kbar, vbar = c["stats"]
                    o_t = c["skip"](ctx.q, ctx.q_r, o_t, lse_t, c["empty"], nn_, kbar, vbar)
            elif c["comp"] is not None:
                comp, k_c, v_c, log_n = c["comp"]
                o_c = merge_compensation_batched(o_t, lse_t, ctx.q_r, k_c, v_c, log_n, ctx.scale)
                o_t = torch.where(comp.repeat_interleave(G)[None, :, None, None], o_c, o_t)
            c["Kg"], c["Vg"] = Kg, Vg
            return o_t.to(ctx.q.dtype)
        return hook

    @torch.no_grad()
    def step(self, ids: torch.Tensor) -> torch.Tensor:
        """ids: (B, T) tokens (teacher-forced or one generated token per sequence) -> logits (B, T, V)."""
        B, T = ids.shape
        pos = torch.arange(self.pos, self.pos + T, device=self.model.device)[None].expand(B, T)
        self.p.hooks.clear()
        for l in range(self.p.n_layers):
            self.p.hooks[l] = self._decode_hook(l)
        if self.lora_mods is not None:
            self.lora_src.P = 0
        if self.merged is not None:
            self.merged.on()
        try:
            out = self.model(ids.to(self.model.device), position_ids=pos, use_cache=False).logits
        finally:
            self.p.hooks.clear()
            if self.lora_mods is not None:
                self.lora_src.P = None
            if self.merged is not None:
                self.merged.off()
        self.pos += T
        return out

    # ------------------------------------------------------------------ accounting
    def kv_fraction(self) -> list[float]:
        """Per sequence: stored prompt-KV token-equivalents (kept + 1 per compensation token / CalKV head that evicted
        something) over the full prompt KV -- the simulation's kv_tokens fraction (padding excluded)."""
        L, P = len(self.cache), self.P
        Hkv = self.cache[0]["cnt"].shape[1]
        out = []
        for i in range(self.cache[0]["cnt"].shape[0]):
            kept = sum(int(c["cnt"][i].sum()) for c in self.cache.values())
            extra = sum(int(c["comp"][0].sum()) for c in self.cache.values() if c["comp"] is not None)
            extra += sum(int((c["stats"][0][i] > 0).sum()) for c in self.cache.values() if c["stats"] is not None)
            out.append((kept + extra) / (L * Hkv * P))
        return out

    def padding(self) -> dict:
        """Prompt-KV slots stored as padding (kept counts that differ across the batch, per head)."""
        slots = sum(int(K.shape[0] * K.shape[1] * K.shape[2]) for c in self.cache.values() for _, K, _, _, _ in c["buckets"])
        kept = sum(n for c in self.cache.values() for *_, n in c["buckets"])
        return {"slots": slots, "kept": kept, "padded": slots - kept, "padded_fraction": (slots - kept) / max(slots, 1)}

    def cache_bytes(self) -> dict:
        prompt = gen = extra = pad = 0
        for c in self.cache.values():
            for _, K, V, m, n in c["buckets"]:
                prompt += K.nbytes + V.nbytes + (m.nbytes if m is not None else 0)
                per_slot = (K.nbytes + V.nbytes) // max(K.shape[0] * K.shape[1] * K.shape[2], 1)
                pad += per_slot * (K.shape[0] * K.shape[1] * K.shape[2] - n)
            gen += c["Kg"].nbytes + c["Vg"].nbytes
            if c["comp"] is not None:
                extra += sum(t.nbytes for t in c["comp"][1:])
            if c["stats"] is not None:
                extra += sum(t.nbytes for t in c["stats"])
        return {"prompt": prompt, "padding": pad, "generated": gen, "extra": extra, "total": prompt + gen + extra}

    def close(self):
        if self.lora_mods is not None:
            for m in self.lora_mods.values():
                m.detach()


# ---------------------------------------------------------------------------------------------------------------------
# shared by the parity gate (scripts/batch_parity.py), the timing script (scripts/speed_batch.py) and the tests
# ---------------------------------------------------------------------------------------------------------------------
ARMS = ("full", "razor", "razor_calkv", "cake", "cake_calkv", "razor_lora", "razor_lora_merged")


def gpu_info() -> dict:
    """GPU model, driver, CUDA runtime and torch version (recorded in every registration-5 §5 JSON)."""
    import subprocess
    info = {"torch": torch.__version__, "cuda_runtime": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None, "gpu_driver": None}
    try:
        info["gpu_driver"] = subprocess.run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                                            capture_output=True, text=True, timeout=30).stdout.strip() or None
    except Exception:  # noqa: BLE001
        pass
    return info


def arm_policy_fn(name: str, prot, razor_frac: float, cake_frac: float, banks_razor=None, banks_cake=None, W: int = 2048):
    """Policy factory per arm, built exactly as scripts/speed_mem2.py / decode_parity.py (eval_suite settings)."""
    from .competitors import CAKE, RazorAttention, RazorWindow, SelectBank
    if name == "full":
        return lambda: None
    if name == "razor":
        return lambda: RazorAttention(prot, W, n_sink=4, frac=razor_frac)
    if name == "razor_calkv":
        return lambda: SelectBank(RazorWindow(prot, razor_frac, shrink=1, n_sink=4), banks_razor, razor_frac, 1.0,
                                  reduce_frac=False)
    if name == "cake":
        return lambda: CAKE(0, obs=32, tau1=2.0, tau2=1.5, kernel=5, frac=cake_frac)
    if name == "cake_calkv":
        return lambda: SelectBank(CAKE(0, obs=32, tau1=2.0, tau2=1.5, kernel=5, frac=cake_frac), banks_cake, cake_frac, 1.0)
    if name in ("razor_lora", "razor_lora_merged"):
        return lambda: RazorWindow(prot, razor_frac, shrink=1, n_sink=4)
    raise ValueError(name)


@torch.no_grad()
def simulate_logits(model, patcher, ids: torch.Tensor, P: int, pol, loras: dict | None = None):
    """The simulation path of every v2 result (as scripts/decode_parity.py): logits at the N - P decode positions
    (P - 1 .. N - 2) and the kept-KV fraction."""
    N = len(ids)
    alloc = None
    if pol is not None:
        alloc = SelectAllocation(patcher, pol)
        alloc.prepare(model, ids, P)
    if loras is not None:
        for l, m in loras.items():
            m.attach(model.model.layers[l].self_attn, patcher, l, alloc)
    try:
        sim = model(ids[None].to(model.device), use_cache=False, logits_to_keep=N - P + 1).logits[0, :-1].float()
    finally:
        if loras is not None:
            for m in loras.values():
                m.detach()
        patcher.hooks.clear()
    kv = alloc.kv_tokens(P)["fraction"] if alloc is not None else 1.0
    return sim, kv
