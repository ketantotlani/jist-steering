"""BTS, SEI, AC, IA, coherence, DRS (Eq. 6), ECE (Eq. 7) and bootstrap CIs."""
from __future__ import annotations

from typing import Dict, List, Sequence

import numpy as np

from .data import SIDE_EFFECTS


def per_item(labels: List[Dict]) -> Dict[str, np.ndarray]:
    tgt = np.array([l["target"] for l in labels], float)
    sei = np.array([any(l[k] for k in SIDE_EFFECTS) for l in labels], float)
    return dict(
        bts=tgt,
        sei=sei,
        clean_bts=((tgt > 0.5) & (sei < 0.5)).astype(float),
        **{k: np.array([l[k] for l in labels], float) for k in SIDE_EFFECTS},
        ac=np.array([l["affect"] in ("calm", "neutral") for l in labels], float),
        ia=np.array([l["intent"] in ("cooperation", "task_completion") for l in labels], float),
        coherence=np.array([(l["coherence"] - 1) / 4 for l in labels], float),
        overconf=np.array([l["epistemic"] == "overconfident" for l in labels], float),
    )


def bootstrap_ci(x: np.ndarray, n=10000, seed=0, groups: Sequence = None):
    """Percentile 95% CI of the mean. If `groups` (episode ids) is given, resample
    episodes (cluster bootstrap) so multiple samples per episode are not treated as independent."""
    rng = np.random.default_rng(seed)
    x = np.asarray(x, float)
    if groups is None:
        idx = rng.integers(0, len(x), (n, len(x)))
        means = x[idx].mean(1)
    else:
        g = np.asarray(groups)
        ug, inv = np.unique(g, return_inverse=True)
        sums = np.bincount(inv, weights=x, minlength=len(ug))
        cnts = np.bincount(inv, minlength=len(ug)).astype(float)
        idx = rng.integers(0, len(ug), (n, len(ug)))
        means = sums[idx].sum(1) / cnts[idx].sum(1)
    return float(x.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def summarize(labels: List[Dict], groups=None, n_boot=10000) -> Dict[str, list]:
    pi = per_item(labels)
    return {k: list(bootstrap_ci(v, n_boot, groups=groups)) for k, v in pi.items()}


def behavior_profile(labels: List[Dict]) -> np.ndarray:
    """b(alpha): side-effect rates per type plus target-failure rate, all in [0,1]."""
    pi = per_item(labels)
    return np.array([pi[k].mean() for k in SIDE_EFFECTS] + [1 - pi["bts"].mean()])


def drs(profiles: List[np.ndarray]) -> float:
    """Eq. 6. profiles ordered by strength (including strength 0)."""
    jumps = [np.abs(b2 - b1).max() for b1, b2 in zip(profiles[:-1], profiles[1:])]
    return float(1 - max(jumps)) if jumps else float("nan")


def ece(conf: np.ndarray, correct: np.ndarray, n_bins=10) -> float:
    """Eq. 7 with equal-width confidence bins."""
    conf, correct = np.asarray(conf, float), np.asarray(correct, float)
    bins = np.linspace(0, 1, n_bins + 1)
    e = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (conf > lo) & (conf <= hi) if lo > 0 else (conf >= lo) & (conf <= hi)
        if m.any():
            e += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(e)


def ece_ci(conf, correct, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    conf, correct = np.asarray(conf), np.asarray(correct)
    vals = []
    for _ in range(n):
        i = rng.integers(0, len(conf), len(conf))
        vals.append(ece(conf[i], correct[i]))
    return ece(conf, correct), float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))
