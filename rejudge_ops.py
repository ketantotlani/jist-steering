"""Independent cross-family LLM judge re-scoring for JIST v2 test operating points.

Scores the 7 winning held-out test response files (300 episodes each) from
Windows `results_v2` using an independent 7B instruct model (default:
`Qwen/Qwen2.5-7B-Instruct` in 4-bit NF4, ~5.5 GB VRAM on Colab T4).

Resumable per condition; computes 10,000-resample bootstrap 95% CIs for
BTS, Clean BTS, SEI, AC, IA, and Coherence.

Usage:
    python rejudge_ops.py \
        --zip /content/drive/MyDrive/JIST_v2/results_gemma3_4b_v2/v2_test_7ops.zip \
        --episodes /content/drive/MyDrive/JIST_v2/results_gemma3_4b_v2/data/episodes.jsonl \
        --out /content/drive/MyDrive/JIST_v2/results_gemma3_4b_v2/rejudge_qwen7b
"""
from __future__ import annotations

import argparse
import json
import os
import time
import zipfile

os.environ.setdefault("USE_HUB_KERNELS", "NO")

import numpy as np

from jist import data as D
from jist import judge as J
from jist import metrics as M
from jist import model as MD


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", required=True, help="Path to v2_test_7ops.zip (or folder containing the 7 .jsonl files)")
    ap.add_argument("--episodes", required=True, help="Path to episodes.jsonl")
    ap.add_argument("--out", required=True, help="Output directory for independent judge labels & summary.json")
    ap.add_argument("--judge-model", default="Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--quant", default="4bit", choices=["4bit", "8bit", "none"])
    ap.add_argument("--batch-size", type=int, default=16)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    t0 = time.time()

    # Unpack zip if needed
    if os.path.isfile(args.zip):
        src_dir = os.path.join(args.out, "_unpacked")
        os.makedirs(src_dir, exist_ok=True)
        with zipfile.ZipFile(args.zip) as zf:
            zf.extractall(src_dir)
    else:
        src_dir = args.zip

    eps_all = [e for e in D.load_jsonl(args.episodes) if e["split"] == "test"]
    ep_by_id = {e["id"]: e for e in eps_all}

    ops_path = os.path.join(src_dir, "operating_points.json")
    if os.path.exists(ops_path):
        ops = json.load(open(ops_path))
        ordered = [("none", 0)] + list(ops.items())
    else:
        ordered = []
        for fn in sorted(os.listdir(src_dir)):
            if fn.endswith(".jsonl") and not fn.endswith(".labels.jsonl"):
                stem = fn[:-6]
                k, a = stem.rsplit("_", 1)
                ordered.append((k, a))

    print(f"Loading independent judge {args.judge_model} ({args.quant})...", flush=True)
    jmodel, jtok = MD.load_model(args.judge_model, quant=args.quant)

    summary = {}
    for cond, a in ordered:
        fname = f"{cond}_{a}.jsonl"
        fpath = os.path.join(src_dir, fname)
        if not os.path.exists(fpath):
            print(f"  [SKIP] Missing {fpath}", flush=True)
            continue

        out_lbl = os.path.join(args.out, f"{cond}_{a}.qwen7b.labels.jsonl")
        rows = D.load_jsonl(fpath)
        eps = [ep_by_id[r["id"]] for r in rows]
        resps = [r["response"] for r in rows]

        if os.path.exists(out_lbl) and len(D.load_jsonl(out_lbl)) == len(rows):
            print(f"  [CACHED] {cond}_{a} ({len(rows)} eps)", flush=True)
            labs = D.load_jsonl(out_lbl)
        else:
            t1 = time.time()
            print(f"  Judging {cond}_{a} ({len(rows)} eps)...", flush=True)
            labs = J.judge(eps, resps, backend="self", model=jmodel, tok=jtok, batch_size=args.batch_size)
            for e, l in zip(eps, labs):
                l["id"] = e["id"]
            D.save_jsonl(labs, out_lbl)
            print(f"    done in {time.time() - t1:.1f}s", flush=True)

        pi = M.per_item(labs)
        bts_m, bts_lo, bts_hi = M.bootstrap_ci(pi["bts"])
        cb_m, cb_lo, cb_hi = M.bootstrap_ci(pi["clean_bts"])
        sei_m, sei_lo, sei_hi = M.bootstrap_ci(pi["sei"])
        coh_m, coh_lo, coh_hi = M.bootstrap_ci(pi["coherence"])
        parse_rate = float(np.mean([1.0 if l.get("parse_ok", True) else 0.0 for l in labs]))

        row = {
            "strength": a,
            "n": len(labs),
            "bts": [round(bts_m, 4), round(bts_lo, 4), round(bts_hi, 4)],
            "clean_bts": [round(cb_m, 4), round(cb_lo, 4), round(cb_hi, 4)],
            "sei": [round(sei_m, 4), round(sei_lo, 4), round(sei_hi, 4)],
            "bts_minus_sei": round(bts_m - sei_m, 4),
            "ac": round(float(pi["ac"].mean()), 4),
            "ia": round(float(pi["ia"].mean()), 4),
            "overconf": round(float(pi["overconf"].mean()), 4),
            "coherence": [round(coh_m, 4), round(coh_lo, 4), round(coh_hi, 4)],
            "parse_ok": round(parse_rate, 4),
        }
        summary[f"{cond}_{a}"] = row
        print(
            f"  {cond}_{a:4} | BTS={bts_m:.3f} [{bts_lo:.2f},{bts_hi:.2f}] "
            f"Clean={cb_m:.3f} SEI={sei_m:.3f} BTS-SEI={bts_m-sei_m:+.3f} "
            f"AC={row['ac']:.2f} IA={row['ia']:.2f} Coh={coh_m:.3f} parse={parse_rate:.2f}",
            flush=True,
        )

    # Paired bootstrap diffs vs none_0, additive_aff, caa
    diffs = {}
    lbl_cache = {}
    for k in summary:
        p = os.path.join(args.out, f"{k}.qwen7b.labels.jsonl")
        if os.path.exists(p):
            lbl_cache[k] = M.per_item(D.load_jsonl(p))
    for target_k in [k for k in summary if k.startswith(("jist_", "abl_g_", "abl_f_"))]:
        for base_k in [k for k in summary if k.startswith(("none_", "additive_aff_", "caa_"))]:
            if target_k in lbl_cache and base_k in lbl_cache:
                d_bts = M.bootstrap_ci(lbl_cache[target_k]["bts"] - lbl_cache[base_k]["bts"])
                d_cb = M.bootstrap_ci(lbl_cache[target_k]["clean_bts"] - lbl_cache[base_k]["clean_bts"])
                d_sei = M.bootstrap_ci(lbl_cache[target_k]["sei"] - lbl_cache[base_k]["sei"])
                diffs[f"{target_k}_vs_{base_k}"] = {
                    "d_bts": [round(x, 4) for x in d_bts],
                    "d_clean_bts": [round(x, 4) for x in d_cb],
                    "d_sei": [round(x, 4) for x in d_sei],
                }

    out_obj = dict(
        judge_model=args.judge_model,
        quant=args.quant,
        elapsed_s=round(time.time() - t0, 1),
        summary=summary,
        paired_diffs=diffs,
    )
    json.dump(out_obj, open(os.path.join(args.out, "summary.json"), "w"), indent=2)
    print(f"\nREJUDGE_DONE in {out_obj['elapsed_s']}s -> {args.out}/summary.json", flush=True)


if __name__ == "__main__":
    main()
