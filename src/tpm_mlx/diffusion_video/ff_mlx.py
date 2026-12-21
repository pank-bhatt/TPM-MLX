"""FastFrames-S on MLX, fast path. Same maths as ff_ref.py (the original port, kept as the
accuracy reference); this module reorganises the work for speed on Apple GPUs.

Components, as in the reference pipeline:
  * umT5-XXL text encoder (run once per prompt; embeddings cached by run.py / batch.py),
  * the frame-wise causal Wan2.1-1.3B DiT (Causal Forcing++ 2-step generator) with a per-layer
    KV cache of one 1560-token slot per latent frame,
  * the KV refinement network, which repairs each finished frame's cache slot,
  * the causal ConvNeXt pixel decoder, which replaces the Wan VAE.

`opts` switches individual optimisations off for measurement (see DEFAULT_OPTS).
"""
from __future__ import annotations

from functools import partial

import mlx.core as mx

try:
    from . import ff_kernels as K
    from . import ff_ref as R
    from .ff_ref import (BF16, DIM, FFN, FIRST_FRAME_T, FRAME_TOKENS, GH, GW, HD, HEADS, LAT_H,  # noqa: F401
                        LAT_W, LAYERS, REFINE_T, TIMESTEPS, Z, FlowMatch, gelu_tanh, layer_norm, rms_norm,
                        rope_tables, silu, sinusoidal)
except ImportError:
    import ff_kernels as K
    import ff_ref as R
    from ff_ref import (BF16, DIM, FFN, FIRST_FRAME_T, FRAME_TOKENS, GH, GW, HD, HEADS, LAT_H,  # noqa: F401
                        LAT_W, LAYERS, REFINE_T, TIMESTEPS, Z, FlowMatch, gelu_tanh, layer_norm, rms_norm,
                        rope_tables, silu, sinusoidal)

DEFAULT_OPTS = {
    "compile": "1",      # mx.compile the per-layer elementwise chains (norm+mod, rms+rope, gelu, gates)
    "qkv": "1",          # one fused QKV matmul instead of three
    "async": "0",        # async_eval per frame (graph building overlaps GPU work); off, no measurable gain
    "dwkernel": "1",     # decoder depthwise conv as one Metal kernel
    "addmm": "0",        # bias inside the GEMM (one bf16 rounding instead of two)
    "attn": "sdpa",      # self-attention kernel: sdpa (MLX) | flash2 (ff_kernels.flash2; slower, off)
    "skiplast": "1",     # skip the last frame's KV refinement (its cache is never read; output identical)
    "xcollapse": "1",    # cross-attention: the zero-padded text positions share one key/value, so attend to
                         # the real tokens + one padding key weighted by log(count), in fp32 (equal accuracy)
}


def _on(opts, k):
    return str(opts.get(k, DEFAULT_OPTS.get(k, "0"))) not in ("0", "", "false", "False")


# ---------------------------------------------------------------------------- fused pieces
def _mm_bias(x, w, b):
    """Reference rounding: bf16 matmul, then the bias add (two roundings)."""
    return x @ w.T + b


def _addmm(x, w, b):
    """Bias folded into the GEMM epilogue (one rounding)."""
    return mx.addmm(b, x, w.T)


def _rope_bhnd(x, cos, sin):
    """x [N, H, D] bf16 -> rotated, fp32 maths, returned [1, H, N, D] in x.dtype."""
    N, H, D = x.shape
    p = x.astype(mx.float32).reshape(N, H, D // 2, 2)
    re, im = p[..., 0], p[..., 1]
    out = mx.stack([re * cos - im * sin, re * sin + im * cos], axis=-1)
    return out.reshape(N, H, D).astype(x.dtype).transpose(1, 0, 2)[None]


def _self_in(x, e, wqkv, bqkv, nq, nk, cos, sin, lin=_mm_bias):
    """LayerNorm + modulation + fused QKV + RMSNorm(q, k) + RoPE. e = modulation + e0 [1, 6, C]."""
    sh1, sc1 = e[:, 0:1], e[:, 1:2]
    h = layer_norm(x, 1e-6) * (1 + sc1) + sh1
    qkv = lin(h, wqkv, bqkv)
    q, k, v = qkv[..., :DIM], qkv[..., DIM:2 * DIM], qkv[..., 2 * DIM:]
    q = rms_norm(q, nq, 1e-6)
    k = rms_norm(k, nk, 1e-6)
    q = _rope_bhnd(q.reshape(FRAME_TOKENS, HEADS, HD), cos, sin)
    k = _rope_bhnd(k.reshape(FRAME_TOKENS, HEADS, HD), cos, sin)
    v = v.reshape(FRAME_TOKENS, HEADS, HD).transpose(1, 0, 2)[None]
    return q, k, v


def _self_in_split(x, e, wq, bq, wk, bk, wv, bv, nq, nk, cos, sin, lin=_mm_bias):
    sh1, sc1 = e[:, 0:1], e[:, 1:2]
    h = layer_norm(x, 1e-6) * (1 + sc1) + sh1
    q = rms_norm(lin(h, wq, bq), nq, 1e-6)
    k = rms_norm(lin(h, wk, bk), nk, 1e-6)
    v = lin(h, wv, bv)
    q = _rope_bhnd(q.reshape(FRAME_TOKENS, HEADS, HD), cos, sin)
    k = _rope_bhnd(k.reshape(FRAME_TOKENS, HEADS, HD), cos, sin)
    v = v.reshape(FRAME_TOKENS, HEADS, HD).transpose(1, 0, 2)[None]
    return q, k, v


def _self_out_cross_ffn(x, y, e, wo, bo, n3w, n3b, wcq, bcq, ncq, kc, vc, wco, bco, w1, b1, w2, b2,
                        lin=_mm_bias):
    """Self-attn output projection + gate, cross-attention block, FFN block."""
    g1, sh2, sc2, g2 = e[:, 2:3], e[:, 3:4], e[:, 4:5], e[:, 5:6]
    y = y.transpose(0, 2, 1, 3).reshape(1, FRAME_TOKENS, DIM)
    x = x + lin(y, wo, bo) * g1
    hn = layer_norm(x, 1e-6, n3w, n3b)
    qc = rms_norm(lin(hn, wcq, bcq), ncq, 1e-6)
    qc = qc.reshape(1, FRAME_TOKENS, HEADS, HD).transpose(0, 2, 1, 3)
    yc = mx.fast.scaled_dot_product_attention(qc, kc, vc, scale=HD ** -0.5)
    x = x + lin(yc.transpose(0, 2, 1, 3).reshape(1, FRAME_TOKENS, DIM), wco, bco)
    h = layer_norm(x, 1e-6) * (1 + sc2) + sh2
    y = lin(gelu_tanh(lin(h, w1, b1)), w2, b2)
    return x + y * g2


def _cross_collapsed(qc, kc, vc, lc):
    """Softmax attention over the real text tokens + one padding key with multiplicity, fp32 maths."""
    s = (qc.astype(mx.float32) @ kc.transpose(0, 1, 3, 2)) * (HD ** -0.5) + lc
    return (mx.softmax(s, axis=-1) @ vc).astype(qc.dtype)


def _self_out_cross_ffn_c(x, y, e, wo, bo, n3w, n3b, wcq, bcq, ncq, kc, vc, lc, wco, bco, w1, b1, w2, b2,
                          lin=_mm_bias):
    g1, sh2, sc2, g2 = e[:, 2:3], e[:, 3:4], e[:, 4:5], e[:, 5:6]
    y = y.transpose(0, 2, 1, 3).reshape(1, FRAME_TOKENS, DIM)
    x = x + lin(y, wo, bo) * g1
    hn = layer_norm(x, 1e-6, n3w, n3b)
    qc = rms_norm(lin(hn, wcq, bcq), ncq, 1e-6)
    qc = qc.reshape(1, FRAME_TOKENS, HEADS, HD).transpose(0, 2, 1, 3)
    yc = _cross_collapsed(qc, kc, vc, lc)
    x = x + lin(yc.transpose(0, 2, 1, 3).reshape(1, FRAME_TOKENS, DIM), wco, bco)
    h = layer_norm(x, 1e-6) * (1 + sc2) + sh2
    y = lin(gelu_tanh(lin(h, w1, b1)), w2, b2)
    return x + y * g2


def _head(x, eh, wh, bh):
    out = layer_norm(x, 1e-6) * (1 + eh[:, 1:2]) + eh[:, 0:1]
    out = out @ wh.T + bh
    return out.reshape(GH, GW, 2, 2, Z).transpose(4, 0, 2, 1, 3).reshape(Z, LAT_H, LAT_W)


# ---------------------------------------------------------------------------- Wan DiT
class WanDiT(R.WanDiT):

    def __init__(self, W, num_frames=21, opts=None):
        super().__init__(W, num_frames)
        self.opts = dict(DEFAULT_OPTS, **(opts or {}))
        comp = _on(self.opts, "compile")
        cf = mx.compile if comp else (lambda f: f)
        self.qkv = _on(self.opts, "qkv")
        self.attn = str(self.opts.get("attn", "sdpa"))
        lin = _addmm if _on(self.opts, "addmm") else _mm_bias
        self._self_in = cf(partial(_self_in if self.qkv else _self_in_split, lin=lin))
        self.xcollapse = _on(self.opts, "xcollapse")
        self._rest = cf(partial(_self_out_cross_ffn_c if self.xcollapse else _self_out_cross_ffn, lin=lin))
        self._head = cf(_head)
        self.L = []
        for i in range(LAYERS):
            p = f"blocks.{i}"
            sa, ca = p + ".self_attn", p + ".cross_attn"
            d = {"mod": W[p + ".modulation"]}
            if self.qkv:
                d["wqkv"] = mx.concatenate([W[sa + ".q.weight"], W[sa + ".k.weight"], W[sa + ".v.weight"]], 0)
                d["bqkv"] = mx.concatenate([W[sa + ".q.bias"], W[sa + ".k.bias"], W[sa + ".v.bias"]], 0)
            d["in"] = ((d["wqkv"], d["bqkv"]) if self.qkv else
                       (W[sa + ".q.weight"], W[sa + ".q.bias"], W[sa + ".k.weight"], W[sa + ".k.bias"],
                        W[sa + ".v.weight"], W[sa + ".v.bias"])) + (W[sa + ".norm_q.weight"], W[sa + ".norm_k.weight"])
            d["rest"] = (W[sa + ".o.weight"], W[sa + ".o.bias"], W[p + ".norm3.weight"], W[p + ".norm3.bias"],
                         W[ca + ".q.weight"], W[ca + ".q.bias"], W[ca + ".norm_q.weight"])
            d["ffn"] = (W[ca + ".o.weight"], W[ca + ".o.bias"], W[p + ".ffn.0.weight"], W[p + ".ffn.0.bias"],
                        W[p + ".ffn.2.weight"], W[p + ".ffn.2.bias"])
            self.L.append(d)
        if self.qkv:
            mx.eval([d["wqkv"] for d in self.L], [d["bqkv"] for d in self.L])
            for i in range(LAYERS):   # the separate q/k/v weights are no longer needed
                sa = f"blocks.{i}.self_attn"
                for n in ("q", "k", "v"):
                    W.pop(sa + f".{n}.weight", None)
                    W.pop(sa + f".{n}.bias", None)

    def text_cache(self, prompt_embeds):
        tc = super().text_cache(prompt_embeds)
        if not self.xcollapse:
            return tc
        import math
        import numpy as np
        nz = np.flatnonzero(np.array(mx.abs(prompt_embeds.astype(mx.float32)).sum(-1) > 0))
        n = int(nz[-1]) + 1 if nz.size else 0
        if n >= 512:          # no padding: plain fp32 attention over all keys
            lc = mx.zeros((512,), dtype=mx.float32)
            return [(k.astype(mx.float32), v.astype(mx.float32), lc) for k, v in tc]
        lc = mx.array([0.0] * n + [math.log(512 - n)], dtype=mx.float32)
        return [(k[:, :, :n + 1].astype(mx.float32), v[:, :, :n + 1].astype(mx.float32), lc) for k, v in tc]

    def forward_frame(self, latent, t_cond, text_cache, kv_cache, frame):
        W = self.W
        e0, e_head = t_cond
        x = self.patch_embed(latent)
        start, end = frame * FRAME_TOKENS, (frame + 1) * FRAME_TOKENS
        cos, sin = self.rope[frame]
        for i, d in enumerate(self.L):
            e = d["mod"] + e0
            q, k, v = self._self_in(x, e, *d["in"], cos, sin)
            c = kv_cache[i]
            c["k"][:, :, start:end] = k
            c["v"][:, :, start:end] = v
            if self.attn == "flash2":
                y = K.flash2(q, c["k"], c["v"], end)
            else:
                y = mx.fast.scaled_dot_product_attention(q, c["k"][:, :, :end], c["v"][:, :, :end], scale=HD ** -0.5)
            x = self._rest(x, y, e, *d["rest"], *text_cache[i], *d["ffn"])
        eh = W["head.modulation"] + e_head
        flow = self._head(x, eh, W["head.head.weight"], W["head.head.bias"])
        return flow, x


# ---------------------------------------------------------------------------- pixel decoder
def _dec_block_rest(x, y, nw, nb, w1, b1, w2, b2):
    y = layer_norm(y, 1e-6, nw, nb)
    y = R.gelu_exact(y @ w1.T + b1)
    return x + (y @ w2.T + b2)


class PixelDecoder(R.PixelDecoder):
    """Depthwise 3x3x3 causal conv as one Metal kernel (the reference does 27 shifted adds)."""

    def __init__(self, W, dtype=mx.float32, opts=None):
        super().__init__(W, dtype)
        self.opts = dict(DEFAULT_OPTS, **(opts or {}))
        self.fast_dw = _on(self.opts, "dwkernel") and dtype == mx.float32
        self._rest = mx.compile(_dec_block_rest) if _on(self.opts, "compile") else _dec_block_rest
        C = DIM
        for p in {k.rsplit(".", 2)[0] for k in self.W if ".pw1." in k}:   # 1x1x1 convs as matrices
            self.W[p + ".pw1.mat"] = self.W[p + ".pw1.weight"].reshape(-1, C)
            self.W[p + ".pw2.mat"] = self.W[p + ".pw2.weight"].reshape(C, -1)

    def _block(self, x, p):
        if not self.fast_dw:
            return super()._block(x, p)
        W = self.W
        y = K.depthwise3(x, W[p + ".dw.weight"], W[p + ".dw.bias"])
        return self._rest(x, y, W[p + ".norm.weight"], W[p + ".norm.bias"], W[p + ".pw1.mat"],
                          W[p + ".pw1.bias"], W[p + ".pw2.mat"], W[p + ".pw2.bias"])


# ---------------------------------------------------------------------------- KV refiner
class KVRefiner(R.KVRefiner):
    """Same maths; the stem and the 30-layer grouped repair are compiled (fixed shapes)."""

    def __init__(self, W, opts=None):
        super().__init__(W)
        if _on(dict(DEFAULT_OPTS, **(opts or {})), "compile"):
            self.compute_phi = mx.compile(super().compute_phi)
            # repair_all compiled is not bit-exact (fused fp32 norm ratio), so it stays eager


# ---------------------------------------------------------------------------- pipeline
class FastFramesS(R.FastFramesS):

    def __init__(self, dit_w, refiner_w, decoder_w, num_frames=21, decoder_dtype=mx.float32, opts=None):
        self.opts = dict(DEFAULT_OPTS, **(opts or {}))
        self.dit = WanDiT(dit_w, num_frames, self.opts)
        self.refiner = KVRefiner(refiner_w, self.opts)
        self.decoder = PixelDecoder(decoder_w, decoder_dtype, self.opts)
        self.sched = FlowMatch()
        self.num_frames = num_frames
        self._tc = {}
        self._ref_e = None

    def rollout(self, prompt_embeds, noise, transition, on_frame=None):
        text_cache = self.dit.text_cache(prompt_embeds)
        mx.eval(text_cache)
        kv = self.dit.new_kv_cache()
        feats, mods = [], []
        use_async = _on(self.opts, "async")
        skiplast = _on(self.opts, "skiplast")
        for f in range(self.num_frames):
            sched = FIRST_FRAME_T if f == 0 else TIMESTEPS
            x = noise[f]
            for step, t in enumerate(sched):
                x0, feat, mod = self.predict(x, t, f, text_cache, kv)
                if step + 1 < len(sched):
                    sig = self.sched.sigma(sched[step + 1])
                    eps = transition(step, f)
                    x = ((1 - sig) * x0.astype(mx.float32) + sig * eps.astype(mx.float32)).astype(noise.dtype)
            feats.append(feat[0])
            mods.append(mod[0])
            if f == 0:
                self.predict(x0, 0.0, f, text_cache, kv)
            elif f + 1 < self.num_frames or not skiplast:
                self.refine(x0, f, kv)
            outs = [feats[-1], mods[-1], [c["k"] for c in kv], [c["v"] for c in kv]]
            if use_async:
                mx.async_eval(outs)
            else:
                mx.eval(outs)
            if on_frame is not None:
                if use_async:
                    mx.eval(outs)
                on_frame(f)
        return mx.stack(feats), mx.stack(mods)


# The text encoder stays the reference one over all 512 positions: running only the real tokens
# is mathematically equivalent but changed the bf16 embeddings by 2-3 % relative (different GEMM
# shapes, amplified over 24 layers), for under a second saved per prompt. Embeddings are cached.
UMT5Encoder = R.UMT5Encoder
