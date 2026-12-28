"""Sparse-autoencoder loading and SAE-feature selection for the three signals.

Supported checkpoints
  * EleutherAI `sparsify` format (e.g. EleutherAI/sae-llama-3-8b-32x):
    <repo>/layers.<i>/{cfg.json, sae.safetensors} with encoder.weight [M,D],
    encoder.bias [M], W_dec [M,D], b_dec [D]; TopK activation (cfg["k"]).
  * SAELens-style safetensors: W_enc [D,M], b_enc [M], W_dec [M,D], b_dec [D]; ReLU.
  * A local directory with either of the above per layer (for the authors' own SAEs):
    <dir>/layers.<i>/sae.safetensors (+ cfg.json).
If no SAE is available, `--subspace-source probe` builds the subspaces from
class-mean (difference-of-means) directions instead; the paper must then say so.
"""
from __future__ import annotations

import json
import os
from typing import Dict, List

import torch

from .data import SIGNALS


class SAE:
    """TopK (sparsify), ReLU (SAELens standard) or JumpReLU (Gemma Scope) SAE."""

    def __init__(self, W_enc, b_enc, W_dec, b_dec, k=None, threshold=None, subtract_b_dec=True):
        self.W_enc, self.b_enc, self.W_dec, self.b_dec, self.k = W_enc, b_enc, W_dec, b_dec, k
        self.threshold, self.subtract_b_dec = threshold, subtract_b_dec

    def to(self, dev, dtype=torch.float32):
        # Only the encoder goes to the GPU; decoder rows are needed on CPU only
        # for the selected features (saves memory on 8 GB cards). float32 because
        # Gemma residual norms are large enough to lose precision in fp16.
        for n in ("W_enc", "b_enc", "b_dec", "threshold"):
            if getattr(self, n) is not None:
                setattr(self, n, getattr(self, n).to(dev, dtype))
        return self

    @torch.no_grad()
    def encode(self, x):  # x [..., D]
        x = x.to(self.W_enc.dtype)
        if self.subtract_b_dec:
            x = x - self.b_dec
        pre = x @ self.W_enc + self.b_enc
        if self.threshold is not None:
            a = pre * (pre > self.threshold)
        else:
            a = torch.relu(pre)
        if self.k:
            v, i = a.topk(self.k, dim=-1)
            a = torch.zeros_like(a).scatter_(-1, i, v)
        return a

    @property
    def n_features(self):
        return self.W_dec.shape[0]


def _from_tensors(t, cfg):
    if "encoder.weight" in t:
        return SAE(t["encoder.weight"].T.contiguous(), t["encoder.bias"], t["W_dec"], t["b_dec"], cfg.get("k"))
    low = {k.lower(): v for k, v in t.items()}
    if "w_enc" in low:
        W_enc, W_dec = low["w_enc"], low["w_dec"]
        if W_enc.shape[0] > W_enc.shape[1]:   # stored as [M, D]
            W_enc = W_enc.T.contiguous()
        if W_dec.shape[0] < W_dec.shape[1]:   # stored as [D, M]
            W_dec = W_dec.T.contiguous()
        thr = low.get("threshold")
        # Gemma Scope JumpReLU SAEs do not subtract b_dec before encoding
        sub = cfg.get("apply_b_dec_to_input", thr is None)
        return SAE(W_enc, low["b_enc"], W_dec, low["b_dec"], cfg.get("k"), thr, sub)
    raise KeyError(f"Unrecognised SAE keys: {list(t)[:8]}")


_REPO_FILES = {}


def resolve_sae_dir(source: str, layer: int, site="resid_post_all", width="16k", l0="medium") -> str:
    """Find and download one SAE folder. For Gemma Scope 2 repos the folder is
    <site>/layer_<L>_width_<W>_l0_<K>[...]; other repos use layers.<L>/."""
    from huggingface_hub import snapshot_download, list_repo_files
    if source not in _REPO_FILES:
        _REPO_FILES[source] = list_repo_files(source)
    files = _REPO_FILES[source]
    dirs = sorted({os.path.dirname(f) for f in files if f.endswith(".safetensors")})
    pref = [d for d in dirs if d.startswith(site + "/") and os.path.basename(d).startswith(f"layer_{layer}_width_{width}_l0_{l0}")]
    if not pref:
        pref = [d for d in dirs if d.startswith(site + "/") and os.path.basename(d).startswith(f"layer_{layer}_width_{width}_")]
    if not pref:
        pref = [d for d in dirs if d.startswith(site + "/") and os.path.basename(d).startswith(f"layer_{layer}_")]
    if not pref:
        pref = [d for d in dirs if d.endswith(f"layers.{layer}") or os.path.basename(d) == f"layer_{layer}"]
    if not pref:
        raise FileNotFoundError(f"No SAE for layer {layer} ({site}, {width}, {l0}) in {source}")
    pref = sorted(pref, key=lambda d: ("seed" in d, len(d)))
    sub = pref[0]
    # weights + config only (Gemma Scope 2 folders also hold a large examples.safetensors)
    root = snapshot_download(source, allow_patterns=[f"{sub}/params.safetensors", f"{sub}/sae.safetensors", f"{sub}/*.json"])
    return os.path.join(root, sub)


def load_sae(source: str, layer: int, site="resid_post_all", width="16k", l0="medium") -> SAE:
    from safetensors.torch import load_file
    if os.path.isdir(source):
        d = os.path.join(source, f"layers.{layer}")
    else:
        d = resolve_sae_dir(source, layer, site, width, l0)
    sts = [f for f in os.listdir(d) if f.endswith(".safetensors") and f != "examples.safetensors"]
    st = "params.safetensors" if "params.safetensors" in sts else ("sae.safetensors" if "sae.safetensors" in sts else sts[0])
    cfg = {}
    for c in ("cfg.json", "config.json"):
        if os.path.exists(os.path.join(d, c)):
            cfg = json.load(open(os.path.join(d, c)))
    sae = _from_tensors(load_file(os.path.join(d, st)), cfg)
    sae.source_dir = d
    return sae


@torch.no_grad()
def feature_stats(model, tok, texts: List[str], groups: List[str], layers: List[int], saes: Dict[int, SAE],
                  batch_size=16):
    """Mean-pooled SAE feature activations per text, aggregated into per-group
    sums / sums of squares / counts. Returns {layer: {group: (mean[M], var[M], n)}}."""
    from .model import decoder_layers, model_device
    dev = model_device(model)
    gnames = sorted(set(groups))
    acc = {l: {g: [None, None, 0] for g in gnames} for l in layers}
    cache = {}
    hs = [decoder_layers(model)[l].register_forward_hook(
        (lambda l: (lambda m, i, o: cache.__setitem__(l, o[0] if isinstance(o, tuple) else o)))(l)) for l in layers]
    try:
        for i in range(0, len(texts), batch_size):
            T = texts[i:i + batch_size]
            G = groups[i:i + batch_size]
            enc = tok([(tok.bos_token or "") + t for t in T], return_tensors="pt", padding=True,
                      add_special_tokens=False).to(dev)
            model(**enc)
            from .model import throttle
            throttle()
            mask = enc["attention_mask"].clone()
            # drop BOS position (attention sink, huge norm)
            first = mask.float().argmax(1)
            mask[torch.arange(len(T)), first] = 0
            m = mask.float()[..., None]
            for l in layers:
                f = saes[l].encode(cache[l]).float()
                pooled = (f * m).sum(1) / m.sum(1)            # [B, M]
                for g in set(G):
                    idx = [j for j, gg in enumerate(G) if gg == g]
                    p = pooled[idx]
                    a = acc[l][g]
                    a[0] = p.sum(0) if a[0] is None else a[0] + p.sum(0)
                    a[1] = (p ** 2).sum(0) if a[1] is None else a[1] + (p ** 2).sum(0)
                    a[2] += len(idx)
    finally:
        for h in hs:
            h.remove()
    out = {}
    for l in layers:
        out[l] = {}
        for g, (s, ss, n) in acc[l].items():
            mean = s / n
            out[l][g] = (mean.cpu(), (ss / n - mean ** 2).clamp_min(0).cpu(), n)
    return out


def select_features(stats, k_per_attr=8, min_effect=0.0):
    """For each attribute, choose the k features with the largest standardised
    mean difference (attribute vs. all other groups). Returns
    {layer: {signal: [feature ids]}, ...} and per-attribute lists for reporting."""
    sel, per_attr = {}, {}
    for l, g in stats.items():
        sel[l], per_attr[l] = {}, {}
        for sig, attrs in SIGNALS.items():
            feats = []
            for a in attrs:
                m1, v1, n1 = g[a]
                others = [x for x in g if x != a]
                n0 = sum(g[x][2] for x in others)
                m0 = sum(g[x][0] * g[x][2] for x in others) / n0
                v0 = sum((g[x][1] + (g[x][0] - m0) ** 2) * g[x][2] for x in others) / n0
                d = (m1 - m0) / torch.sqrt(0.5 * (v1 + v0) + 1e-6)
                d[m1 <= 0] = -1e9
                top = torch.topk(d, k_per_attr)
                ids = [int(i) for i, v in zip(top.indices, top.values) if v > min_effect]
                per_attr[l][a] = list(zip(ids, [float(v) for v in top.values[:len(ids)]]))
                feats += ids
            sel[l][sig] = sorted(set(feats))
    return sel, per_attr


def bases_from_sae(saes: Dict[int, SAE], sel) -> Dict[int, Dict[str, torch.Tensor]]:
    """Decoder atoms of the selected features span each signal subspace (D x k)."""
    return {l: {s: saes[l].W_dec[ids].float().T.cpu() for s, ids in sel[l].items()} for l in sel}


def bases_from_means(acts: Dict[int, torch.Tensor], attrs: List[str]) -> Dict[int, Dict[str, torch.Tensor]]:
    """Fallback without SAEs: each attribute contributes its class-mean minus the
    neutral mean (difference of means)."""
    out = {}
    for l, X in acts.items():
        X = X.float()
        neutral = X[[i for i, a in enumerate(attrs) if a == "neutral"]].mean(0)
        out[l] = {}
        for sig, al in SIGNALS.items():
            cols = [X[[i for i, a in enumerate(attrs) if a == at]].mean(0) - neutral for at in al]
            out[l][sig] = torch.stack(cols, 1)
    return out
