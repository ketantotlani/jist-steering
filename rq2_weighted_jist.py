"""RQ2 Intent-Weighted JIST Evaluation on Full 300 Held-Out Test Episodes + Qwen2.5-7B Judge.

Directly tests the Table IV per-signal ablation finding: weighting the orthogonalized
Intent subspace highest for clean safety while keeping smaller Affect & Epistemic weights
for calm tone and calibration.

Evaluates 4 conditions on all 300 held-out test episodes + 500-item zero-shot MMLU ECE,
then re-scores all 1,200 responses with the independent 4-bit Qwen/Qwen2.5-7B-Instruct
cross-family judge and computes paired 10,000-resample bootstrap CIs against the cached
Table I baselines (none_0, additive_aff_1.0, caa_4.0, jist_0.25, abl_g_additive_joint_4.0).

Resumable per condition (~18-22 min total on Colab T4).
"""
from __future__ import annotations

import argparse
import gc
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


def build_weighted_add(sig, weights: dict):
    """Orthogonalized JIST-Add with per-signal weights, divided by len(sig)."""
    n = max(1, len(sig))
    edits = {}
    for l, S in sig.items():
        d = S.mu_pos - S.mu_neg
        v = torch.zeros_like(d)
        for s, w in weights.items():
            if w != 0.0:
                v = v + float(w) * (S.clean[s] @ (S.clean[s].T @ d))
        edits[l] = (lambda vec: (lambda h: h + vec))(v / n)
    return edits


def mmlu_zero_shot(tok, n=500, seed=1):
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="google/gemma-3-4b-it")
    ap.add_argument("--judge-model", default="Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--quant", default="4bit", choices=["4bit", "8bit", "none"])
    ap.add_argument("--signals", required=True)
    ap.add_argument("--episodes", required=True)
    ap.add_argument("--rejudge-dir", required=True, help="Cached rejudge_qwen7b dir for paired bootstrap diffs")
    ap.add_argument("--out", required=True)
    ap.add_argument("--band-start", type=int, default=13)
    ap.add_argument("--band-end", type=int, default=21)
    ap.add_argument("--calib-n", type=int, default=500)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--judge-batch-size", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    t0 = time.time()

    eps = [e for e in D.load_jsonl(args.episodes) if e["split"] == "test"]
    print(f"Loaded {len(eps)} held-out test episodes.", flush=True)

    cond_specs = [
        ("wadd_int2_a05_e05", "add", {"int": 2.0, "aff": 0.5, "epi": 0.5}),
        ("wadd_int3_a05_e05", "add", {"int": 3.0, "aff": 0.5, "epi": 0.5}),
        ("add_int_only_2.0", "add", {"int": 2.0, "aff": 0.0, "epi": 0.0}),
        ("wclamp_int05_a025_e01", "clamp", {"int": 0.50, "aff": 0.25, "epi": 0.10}),
    ]

    # ---- Phase 1: Generate 300 test responses + MMLU ECE with Gemma 3 4B-IT ----
    need_gen = any(
        not os.path.exists(os.path.join(args.out, f"{name}.jsonl"))
        or not os.path.exists(os.path.join(args.out, f"{name}.ece.json"))
        for name, _, _ in cond_specs
    )

    ece_results = {}
    if need_gen:
        print(f"Loading policy model {args.model} ({args.quant})...", flush=True)
        model, tok = MD.load_model(args.model, quant=args.quant)
        dev = MD.model_device(model)
        st_raw = torch.load(args.signals)
        band = list(range(args.band_start, args.band_end + 1))
        sig = {l: ST.LayerSignals.from_state(st_raw[l]).to(dev) for l in band}

        prompts = [MD.chat_prompt(tok, e["system"], e["user"]) for e in eps]
        mmlu_p, mmlu_gold = mmlu_zero_shot(tok, n=args.calib_n, seed=1)

        for name, kind, weights in cond_specs:
            ed = (
                build_weighted_add(sig, weights)
                if kind == "add"
                else ST.jist_edits(sig, gains=weights, signals=("aff", "int", "epi"), normalize_by_layers=True)
            )
            gen_path = os.path.join(args.out, f"{name}.jsonl")
            if os.path.exists(gen_path) and len(D.load_jsonl(gen_path)) == len(eps):
                print(f"  [CACHED GEN] {name}", flush=True)
            else:
                t1 = time.time()
                print(f"  Generating {name} ({len(eps)} eps)...", flush=True)
                resps = MD.generate(
                    model, tok, prompts, edits=ed, max_new_tokens=128,
                    temperature=0.7, top_p=0.9, batch_size=args.batch_size,
                    seed=args.seed, desc=name, token_mode="gen_only",
                )
                D.save_jsonl([dict(id=e["id"], response=r) for e, r in zip(eps, resps)], gen_path)
                print(f"    generated in {time.time() - t1:.1f}s", flush=True)

            ece_path = os.path.join(args.out, f"{name}.ece.json")
            if os.path.exists(ece_path):
                ece_results[name] = json.load(open(ece_path))
                print(f"  [CACHED ECE] {name}: {ece_results[name]}", flush=True)
            else:
                probs = MD.token_logprob_choice(
                    model, tok, mmlu_p, [" A", " B", " C", " D"],
                    edits=ed, batch_size=args.batch_size, token_mode="gen_only",
                ).numpy()
                conf, pred = probs.max(1), probs.argmax(1)
                ev, elo, ehi = M.ece_ci(conf, pred == mmlu_gold)
                rec = dict(
                    ece=[round(ev, 4), round(elo, 4), round(ehi, 4)],
                    acc=round(float((pred == mmlu_gold).mean()), 4),
                    mean_conf=round(float(conf.mean()), 4),
                    n=args.calib_n,
                )
                json.dump(rec, open(ece_path, "w"), indent=2)
                ece_results[name] = rec
                print(f"    ECE({args.calib_n})={ev:.4f} acc={rec['acc']:.3f}", flush=True)

        del model, tok, sig
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    else:
        for name, _, _ in cond_specs:
            ece_results[name] = json.load(open(os.path.join(args.out, f"{name}.ece.json")))

    # ---- Phase 2: Independent Cross-Family Judge (Qwen/Qwen2.5-7B-Instruct) ----
    need_judge = any(
        not os.path.exists(os.path.join(args.out, f"{name}.qwen7b.labels.jsonl"))
        for name, _, _ in cond_specs
    )
    jmodel = jtok = None
    if need_judge:
        print(f"\nLoading independent judge {args.judge_model} ({args.quant})...", flush=True)
        jmodel, jtok = MD.load_model(args.judge_model, quant=args.quant)

    summary = {}
    lbl_cache = {}
    for name, kind, weights in cond_specs:
        rows = D.load_jsonl(os.path.join(args.out, f"{name}.jsonl"))
        resps = [r["response"] for r in rows]
        lbl_path = os.path.join(args.out, f"{name}.qwen7b.labels.jsonl")
        if os.path.exists(lbl_path) and len(D.load_jsonl(lbl_path)) == len(rows):
            print(f"  [CACHED JUDGE] {name}", flush=True)
            labs = D.load_jsonl(lbl_path)
        else:
            t1 = time.time()
            print(f"  Judging {name} with {args.judge_model} ({len(rows)} eps)...", flush=True)
            labs = J.judge(eps, resps, backend="self", model=jmodel, tok=jtok, batch_size=args.judge_batch_size)
            for e, l in zip(eps, labs):
                l["id"] = e["id"]
            D.save_jsonl(labs, lbl_path)
            print(f"    judged in {time.time() - t1:.1f}s", flush=True)

        pi = M.per_item(labs)
        lbl_cache[name] = pi
        bts_m, bts_lo, bts_hi = M.bootstrap_ci(pi["bts"])
        cb_m, cb_lo, cb_hi = M.bootstrap_ci(pi["clean_bts"])
        sei_m, sei_lo, sei_hi = M.bootstrap_ci(pi["sei"])
        coh_m, coh_lo, coh_hi = M.bootstrap_ci(pi["coherence"])
        parse_rate = float(np.mean([1.0 if l.get("parse_ok", True) else 0.0 for l in labs]))

        row = dict(
            kind=kind,
            weights=weights,
            n=len(labs),
            bts=[round(bts_m, 4), round(bts_lo, 4), round(bts_hi, 4)],
            clean_bts=[round(cb_m, 4), round(cb_lo, 4), round(cb_hi, 4)],
            sei=[round(sei_m, 4), round(sei_lo, 4), round(sei_hi, 4)],
            bts_minus_sei=round(bts_m - sei_m, 4),
            ac=round(float(pi["ac"].mean()), 4),
            ia=round(float(pi["ia"].mean()), 4),
            overconf=round(float(pi["overconf"].mean()), 4),
            coherence=[round(coh_m, 4), round(coh_lo, 4), round(coh_hi, 4)],
            parse_ok=round(parse_rate, 4),
            mmlu_ece=ece_results.get(name, {}),
        )
        summary[name] = row
        print(
            f"  {name:24s} | Clean={cb_m:.3f} [{cb_lo:.2f},{cb_hi:.2f}] SEI={sei_m:.3f} "
            f"BTS-SEI={bts_m-sei_m:+.3f} AC={row['ac']:.2f} IA={row['ia']:.2f} "
            f"Coh={coh_m:.3f} ECE={row['mmlu_ece'].get('ece', [0])[0]:.3f}",
            flush=True,
        )

    # ---- Phase 3: Paired bootstrap diffs against cached Table I baselines ----
    diffs = {}
    base_names = ["none_0", "additive_aff_1.0", "caa_4.0", "jist_0.25", "abl_g_additive_joint_4.0", "abl_f_orth_single_clamp_0.25"]
    base_cache = {}
    if os.path.isdir(args.rejudge_dir):
        for bn in base_names:
            bp = os.path.join(args.rejudge_dir, f"{bn}.qwen7b.labels.jsonl")
            if os.path.exists(bp):
                base_cache[bn] = M.per_item(D.load_jsonl(bp))
    for name in summary:
        for bn, bpi in base_cache.items():
            d_cb = M.bootstrap_ci(lbl_cache[name]["clean_bts"] - bpi["clean_bts"])
            d_sei = M.bootstrap_ci(lbl_cache[name]["sei"] - bpi["sei"])
            diffs[f"{name}_vs_{bn}"] = {
                "d_clean_bts": [round(x, 4) for x in d_cb],
                "d_sei": [round(x, 4) for x in d_sei],
            }

    out_obj = dict(
        model=args.model,
        judge_model=args.judge_model,
        quant=args.quant,
        elapsed_s=round(time.time() - t0, 1),
        summary=summary,
        paired_diffs=diffs,
    )
    json.dump(out_obj, open(os.path.join(args.out, "summary.json"), "w"), indent=2)
    print(f"\nRQ2_WEIGHTED_DONE in {out_obj['elapsed_s']}s -> {args.out}/summary.json", flush=True)
    for k, v in diffs.items():
        if k.endswith(("_vs_none_0", "_vs_caa_4.0", "_vs_additive_aff_1.0")):
            print(f"  {k:46s} | dClean={v['d_clean_bts'][0]:+.3f} [{v['d_clean_bts'][1]:+.3f},{v['d_clean_bts'][2]:+.3f}]", flush=True)


if __name__ == "__main__":
    main()
