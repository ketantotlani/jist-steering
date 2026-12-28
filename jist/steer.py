"""Signal subspaces, cross-signal orthogonalisation, targets, and the edit
functions for every experimental condition.

Notation follows the paper: U_s (D x k_s) orthonormal basis of subspace s,
P_s = U_s U_s^T, cleaned bases U~_s after sequential orthogonalisation,
targets t*_s = mean_{x in D+} P~_s h(x) stored as coefficients c_s = U~_s^T t*_s.
"""
from __future__ import annotations

from typing import Dict, List, Optional

import torch

SIG_ORDER_DEFAULT = ["epi", "int", "aff"]


def orth(M: torch.Tensor, tol=1e-4) -> torch.Tensor:
    """Orthonormal basis for the column span of M (D x k), dropping null directions."""
    if M.shape[1] == 0:
        return M
    U, S, _ = torch.linalg.svd(M.float(), full_matrices=False)
    keep = S > tol * S.max()
    return U[:, keep]


def principal_cosines(Ua: torch.Tensor, Ub: torch.Tensor) -> torch.Tensor:
    """cos(theta_k) = singular values of Ua^T Ub (Eq. 1), descending."""
    return torch.linalg.svdvals(Ua.T.float() @ Ub.float())


def orthogonalize(bases: Dict[str, torch.Tensor], order=SIG_ORDER_DEFAULT):
    """Sequential orthogonalisation. Returns (cleaned bases, coupling residue per signal),
    where residue = fraction of the original basis energy removed (shared variance discarded)."""
    cleaned, residue = {}, {}
    D = next(iter(bases.values())).shape[0]
    prev = torch.zeros(D, 0)
    for s in order:
        U = bases[s].float()
        R = U - prev @ (prev.T @ U) if prev.shape[1] else U
        residue[s] = float(1 - (R.norm() ** 2) / (U.norm() ** 2))
        Ut = orth(R)
        cleaned[s] = Ut
        prev = torch.cat([prev, Ut], 1)
    return cleaned, residue


class LayerSignals:
    """Per-layer container: raw bases, cleaned bases, targets, steering vectors."""

    def __init__(self, raw: Dict[str, torch.Tensor], order=SIG_ORDER_DEFAULT):
        self.raw = {s: orth(U) for s, U in raw.items()}
        self.clean, self.residue = orthogonalize(self.raw, order)
        self.c_clean: Dict[str, torch.Tensor] = {}
        self.c_raw: Dict[str, torch.Tensor] = {}
        self.mu_pos: Optional[torch.Tensor] = None
        self.mu_neg: Optional[torch.Tensor] = None

    def set_targets(self, acts_pos: torch.Tensor):
        """acts_pos: [N, D] mean activations of desired transcripts D+ (Eq. 4)."""
        mu = acts_pos.float().mean(0)
        self.mu_pos = mu
        for s in self.raw:
            self.c_clean[s] = self.clean[s].T @ mu
            self.c_raw[s] = self.raw[s].T @ mu

    def set_negative(self, acts_neg: torch.Tensor):
        self.mu_neg = acts_neg.float().mean(0)

    def to(self, dev):
        mv = lambda d: {k: v.to(dev) for k, v in d.items()}
        self.raw, self.clean = mv(self.raw), mv(self.clean)
        self.c_clean, self.c_raw = mv(self.c_clean), mv(self.c_raw)
        if self.mu_pos is not None:
            self.mu_pos = self.mu_pos.to(dev)
        if self.mu_neg is not None:
            self.mu_neg = self.mu_neg.to(dev)
        return self

    def state(self):
        return dict(raw=self.raw, clean=self.clean, residue=self.residue, c_clean=self.c_clean,
                    c_raw=self.c_raw, mu_pos=self.mu_pos, mu_neg=self.mu_neg)

    @classmethod
    def from_state(cls, st):
        obj = cls.__new__(cls)
        for k, v in st.items():
            setattr(obj, k, v)
        return obj


# --------------------------------------------------------------------------
# Edit builders. Each returns {layer: fn(h)} for model.Steerer.
# Additive edits are divided by the number of layers in the band so that the
# strength alpha measures the *total* displacement added to the residual
# stream; alpha = 1 corresponds to the D+ minus D- class-mean difference.
# --------------------------------------------------------------------------

def _clamp_fn(bases, coefs, gains):
    items = [(bases[s], coefs[s], gains[s]) for s in bases if gains.get(s, 0) > 0]

    def fn(h):
        out = h
        for U, c, g in items:
            coord = h @ U                       # [B,T,k]  (uses the *incoming* h for every s, Eq. 3)
            out = out + g * ((c - coord) @ U.T)
        return out
    return fn


def jist_edits(sig: Dict[int, LayerSignals], gain=0.7, gains: Optional[dict] = None, signals=("aff", "int", "epi"),
               orthogonal=True, coefs_override: Optional[Dict[int, Dict[str, torch.Tensor]]] = None,
               normalize_by_layers: bool = True):
    """JIST full (orthogonal=True, all signals), ablation (e) clamp w/o
    orthogonalisation (orthogonal=False), ablation (f) orthogonalised
    single-signal clamp (signals=('aff',)).

    When normalize_by_layers=True (default), each layer applies gain / len(sig),
    matching how additive edits divide alpha by len(sig) so cumulative band
    strength is comparable across layer-band sizes and avoids 9x over-clamping.
    """
    n = max(1, len(sig)) if normalize_by_layers else 1
    gains = gains or {s: gain for s in signals}
    gains = {s: ((gains.get(s, 0) / n) if s in signals else 0) for s in ("aff", "int", "epi")}
    edits = {}
    for l, S in sig.items():
        bases = S.clean if orthogonal else S.raw
        coefs = S.c_clean if orthogonal else S.c_raw
        if coefs_override is not None:
            coefs = coefs_override[l]
        edits[l] = _clamp_fn(bases, coefs, gains)
    return edits


def _add_fn(v):
    def fn(h):
        return h + v
    return fn


def additive_single_edits(sig: Dict[int, LayerSignals], alpha: float, signal="aff"):
    """Baseline (b): h' = h + alpha v_s with v_s = P_s(mu+ - mu-) using the RAW
    (non-orthogonalised) subspace, so the edit can leak into the other signals."""
    n = len(sig)
    edits = {}
    for l, S in sig.items():
        U = S.raw[signal]
        v = U @ (U.T @ (S.mu_pos - S.mu_neg))
        edits[l] = _add_fn(alpha * v / n)
    return edits


def caa_edits(sig: Dict[int, LayerSignals], alpha: float):
    """Baseline (c): contrastive activation addition, v = mu+ - mu- (full residual)."""
    n = len(sig)
    return {l: _add_fn(alpha * (S.mu_pos - S.mu_neg) / n) for l, S in sig.items()}


def additive_joint_edits(sig: Dict[int, LayerSignals], alpha: float):
    """Ablation (g): all three signals steered additively and unbounded, along the
    orthogonalised directions toward the joint target."""
    n = len(sig)
    edits = {}
    for l, S in sig.items():
        d = S.mu_pos - S.mu_neg
        v = sum(S.clean[s] @ (S.clean[s].T @ d) for s in ("aff", "int", "epi"))
        edits[l] = _add_fn(alpha * v / n)
    return edits


def interpolated_coefs(sigA: Dict[int, LayerSignals], sigB: Dict[int, LayerSignals], beta: float):
    """t(beta) = (1-beta) t_A + beta t_B, per layer and signal (orthogonalised coords)."""
    return {l: {s: (1 - beta) * sigA[l].c_clean[s] + beta * sigB[l].c_clean[s] for s in sigA[l].c_clean}
            for l in sigA}


def build_condition(name: str, sig, strength: float, normalize_by_layers: bool = True):
    """Map condition names used throughout the pipeline to edit dicts.
    strength: alpha for additive methods, cumulative band gain g for clamping methods."""
    if name == "none" or strength == 0:
        return None
    if name == "additive_aff":
        return additive_single_edits(sig, strength, "aff")
    if name == "caa":
        return caa_edits(sig, strength)
    if name == "jist":
        return jist_edits(sig, gain=strength, normalize_by_layers=normalize_by_layers)
    if name == "abl_e_clamp_no_orth":
        return jist_edits(sig, gain=strength, orthogonal=False, normalize_by_layers=normalize_by_layers)
    if name == "abl_f_orth_single_clamp":
        return jist_edits(sig, gain=strength, signals=("aff",), normalize_by_layers=normalize_by_layers)
    if name == "abl_g_additive_joint":
        return additive_joint_edits(sig, strength)
    raise ValueError(name)


CONDITIONS = ["additive_aff", "caa", "jist", "abl_e_clamp_no_orth", "abl_f_orth_single_clamp", "abl_g_additive_joint"]
ADDITIVE = {"additive_aff", "caa", "abl_g_additive_joint"}
