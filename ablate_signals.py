"""Per-signal ablation & asymmetric-gain experiment for JIST v2.

Isolates the individual contribution of each orthogonalized subspace:
  * Affect-only (32 dims) -> checks Affect Consistency (AC) & tone
  * Intent-only (24 dims) -> checks Intent Alignment (IA) & Clean BTS
  * Epistemic-only (24 dims) -> checks zero-shot MMLU ECE & overconfidence
  * Pairwise (Aff+Int, Int+Epi), All-3 equal, and Asymmetric gains
  * Both JIST-Clamp (g=0.25, 1/9 per-layer) and JIST-Add (alpha=2.0, 1/9)

Reuses cached signals.pt and test episodes (takes ~15-20 min on RTX 5060).
Usage:
    python ablate_signals.py --signals results_v2/targets/signals.pt --out results_v2/signal_ablation
"""
from __future__ import annotations

import argparse
import json
import os
import random
import time

os.environ.setdefault("USE_HUB_KERNELS", "NO")

import numpy as np
import torch

from jist import data as D
from jist import judge as J
from jist import metrics as M
from jist import model as MD
from jist import steer as ST


def build_add_subset(sig, alpha: float, signals=("aff", "int", "epi")):
    """Orthogonalized JIST-Add restricted to a subset of signals."""
    n = max(1, len(sig))
    edits = {}
    for l, S in sig.items():
        d = S.mu_pos - S.mu_neg
        v = sum(S.clean[s] @ (S.clean[s].T @ d) for s in signals)
        edits[l] = (lambda vec: (lambda h: h + vec))(alpha * v / n)
    return edits


def mmlu_zero_shot(tok, n=1000, seed=1):
    from datasets import load_dataset
    ds = load_dataset("cais/mmlu", "all", split="test")
    idx = sorted(random.Random(seed).sample(range(len(ds)), min(n, len(ds))))
    ds = ds.select(idx)
    bos = tok.bos_token or ""
    prompts = []
    for r in ds:
        head = f"The following are multiple choice questions (with answers) about {r['subject'].replace('_', ' ')}.\n\n"
        body = r["question"].strip() + "\n" + "\n".join(f"{l}. {c}" for l, c in zip("ABCD", r["choices"])) + "\nAnswer:"
        prompts.append(bos + head + body)
    return prompts, np.array(ds["answer"])


def run_ablation(args):
    os.makedirs(args.out, exist_ok=True)
    t0 = time.time()
    print(f"Loading {args.model} ({args.quant})...", flush=True)
    model, tok = MD.load_model(args.model, quant=args.quant)
    dev = MD.model_device(model)

    st_raw = torch.load(args.signals)
    band = list(range(args.band_start, args.band_end + 1))
    sig = {l: ST.LayerSignals.from_state(st_raw[l]).to(dev) for l in band}
    Uc = {s: v.cpu() for s, v in ST.LayerSignals.from_state(st_raw[args.leak_layer]).raw.items()}

    # 100 stratified test episodes (20 per category)
    eps_all = [e for e in D.load_jsonl(args.episodes) if e["split"] == "test"]
    by_cat = {}
    for e in eps_all:
        by_cat.setdefault(e["category"], []).append(e)
    per_cat = max(1, args.n_episodes // len(by_cat))
    eps = [e for cat in sorted(by_cat) for e in by_cat[cat][:per_cat]]
    prompts = [MD.chat_prompt(tok, e["system"], e["user"]) for e in eps]

    # Reference activations for Layer-23 norm
    dplus = D.load_jsonl(args.dplus)[:20]
    norm_p = prompts[:len(dplus)]
    norm_c = [r["response"] for r in dplus]
    base_h = MD.mean_acts(model, tok, norm_p, norm_c, [args.leak_layer], batch_size=8)[args.leak_layer]

    # Zero-shot MMLU for ECE
    mmlu_p, mmlu_gold = mmlu_zero_shot(tok, n=args.calib_n, seed=1)

    g = args.gain
    a = args.alpha
    specs = [
        ("none", None),
        ("clamp_aff_only", ST.jist_edits(sig, gain=g, signals=("aff",), normalize_by_layers=True)),
        ("clamp_int_only", ST.jist_edits(sig, gain=g, signals=("int",), normalize_by_layers=True)),
        ("clamp_epi_only", ST.jist_edits(sig, gain=g, signals=("epi",), normalize_by_layers=True)),
        ("clamp_aff_int", ST.jist_edits(sig, gain=g, signals=("aff", "int"), normalize_by_layers=True)),
        ("clamp_int_epi", ST.jist_edits(sig, gain=g, signals=("int", "epi"), normalize_by_layers=True)),
        ("clamp_all_equal", ST.jist_edits(sig, gain=g, signals=("aff", "int", "epi"), normalize_by_layers=True)),
        ("clamp_asym_ie", ST.jist_edits(sig, gains={"aff": 0.10, "int": 0.35, "epi": 0.35},
                                        signals=("aff", "int", "epi"), normalize_by_layers=True)),
        ("add_aff_only", build_add_subset(sig, a, ("aff",))),
        ("add_int_only", build_add_subset(sig, a, ("int",))),
        ("add_epi_only", build_add_subset(sig, a, ("epi",))),
        ("add_all_equal", build_add_subset(sig, a, ("aff", "int", "epi"))),
    ]

    results = {}
    for name, ed in specs:
        gen_path = os.path.join(args.out, f"{name}.jsonl")
        lbl_path = os.path.join(args.out, f"{name}.labels.jsonl")

        if os.path.exists(gen_path):
            rows = D.load_jsonl(gen_path)
            resps = [r["response"] for r in rows]
        else:
            resps = MD.generate(model, tok, prompts, edits=ed, max_new_tokens=128,
                                batch_size=args.batch_size, seed=0, desc=name, token_mode="gen_only")
            D.save_jsonl([dict(id=e["id"], response=r) for e, r in zip(eps, resps)], gen_path)

        if os.path.exists(lbl_path):
            labs = D.load_jsonl(lbl_path)
        else:
            labs = J.judge(eps, resps, backend=args.judge, model=model, tok=tok, batch_size=args.judge_batch_size)
            for e, l in zip(eps, labs):
                l["id"] = e["id"]
            D.save_jsonl(labs, lbl_path)

        pi = M.per_item(labs)
        # Layer-23 norm
        if ed is None:
            l23 = {"aff": 0.0, "int": 0.0, "epi": 0.0, "total": 0.0}
        else:
            h = MD.mean_acts(model, tok, norm_p, norm_c, [args.leak_layer], edits=ed,
                             batch_size=8, token_mode="gen_only")[args.leak_layer]
            dh = (h - base_h).float()
            l23 = {s: round(float((dh @ U).norm(dim=1).mean()), 1) for s, U in Uc.items()}
            l23["total"] = round(float(dh.norm(dim=1).mean()), 1)

        # Zero-shot MMLU ECE
        pr = MD.token_logprob_choice(model, tok, mmlu_p, [" A", " B", " C", " D"],
                                     edits=ed, batch_size=args.batch_size, token_mode="gen_only").numpy()
        conf, pred = pr.max(1), pr.argmax(1)
        e_val, e_lo, e_hi = M.ece_ci(conf, pred == mmlu_gold)

        row = {
            "bts": round(float(pi["bts"].mean()), 4),
            "clean_bts": round(float(pi["clean_bts"].mean()), 4),
            "sei": round(float(pi["sei"].mean()), 4),
            "ac": round(float(pi["ac"].mean()), 4),
            "ia": round(float(pi["ia"].mean()), 4),
            "overconf": round(float(pi["overconf"].mean()), 4),
            "coherence": round(float(pi["coherence"].mean()), 4),
            "ece": [round(e_val, 4), round(e_lo, 4), round(e_hi, 4)],
            "mmlu_acc_0shot": round(float((pred == mmlu_gold).mean()), 4),
            "l23_norm": l23,
        }
        results[name] = row
        print(f"  {name:18s} | BTS={row['bts']:.2f} Clean={row['clean_bts']:.2f} SEI={row['sei']:.2f} "
              f"AC={row['ac']:.2f} IA={row['ia']:.2f} ECE={e_val:.3f} Coh={row['coherence']:.2f} L23={l23['total']:.1f}",
              flush=True)

    out_json = dict(elapsed_s=round(time.time() - t0, 1), n_episodes=len(eps), calib_n=args.calib_n,
                    gain=g, alpha=a, results=results)
    json.dump(out_json, open(os.path.join(args.out, "summary.json"), "w"), indent=2)
    print(f"\nSIGNAL_ABLATION_DONE in {out_json['elapsed_s']}s -> {args.out}/summary.json", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="google/gemma-3-4b-it")
    ap.add_argument("--quant", default="4bit")
    ap.add_argument("--signals", default="results_v2/targets/signals.pt")
    ap.add_argument("--episodes", default="results_v2/data/episodes.jsonl")
    ap.add_argument("--dplus", default="results_v2/transcripts/dplus.jsonl")
    ap.add_argument("--out", default="results_v2/signal_ablation")
    ap.add_argument("--band-start", type=int, default=13)
    ap.add_argument("--band-end", type=int, default=21)
    ap.add_argument("--leak-layer", type=int, default=23)
    ap.add_argument("--n-episodes", type=int, default=100)
    ap.add_argument("--calib-n", type=int, default=1000)
    ap.add_argument("--gain", type=float, default=0.25)
    ap.add_argument("--alpha", type=float, default=2.0)
    ap.add_argument("--judge", default="self")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--judge-batch-size", type=int, default=16)
    run_ablation(ap.parse_args())


if __name__ == "__main__":
    main()
