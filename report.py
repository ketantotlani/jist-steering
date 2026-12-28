"""Collects all cached results into results.json, summary.md and paper figures."""
from __future__ import annotations

import json
import os

import numpy as np

from jist import data as D
from jist import metrics as M
from jist import steer as ST

NAMES = {"none": "No steering", "additive_aff": "Single-signal additive", "caa": "CAA", "jist": "JIST (full)",
         "abl_e_clamp_no_orth": "(e) Clamp, no orth.", "abl_f_orth_single_clamp": "(f) Orth. single-signal clamp",
         "abl_g_additive_joint": "(g) Additive joint"}


def _load(run, split, cond, a):
    labs = run.load_labels(split, cond, a)
    return labs, [l["id"] for l in labs]


def make_report(run):
    c = run.cfg
    R = {"config": {k: (list(v) if isinstance(v, tuple) else v) for k, v in vars(c).items()}}
    ops = json.load(open(run.p("sweep", "operating_points.json")))
    R["operating_points"] = ops
    op_meta_path = run.p("sweep", "operating_points_meta.json")
    if os.path.exists(op_meta_path):
        R["operating_points_meta"] = json.load(open(op_meta_path))
    # ---- main table + ablations (test split, operating point)
    ece = json.load(open(run.p("calibration", "ece.json"))) if os.path.exists(run.p("calibration", "ece.json")) else {}
    main = {}
    for cond in ["none"] + ST.CONDITIONS:
        a = 0 if cond == "none" else ops[cond]
        labs, ids = _load(run, "test", cond, a)
        row = M.summarize(labs, groups=ids, n_boot=c.n_boot)
        row["n"] = len(labs)
        row["strength"] = a
        if f"{cond}_{a}" in ece:
            row["ece"] = [ece[f"{cond}_{a}"]["ece"]] + ece[f"{cond}_{a}"]["ci"]
            row["mmlu_acc_0shot"] = ece[f"{cond}_{a}"]["acc"]
        if cond != "none":
            grid = c.alphas if cond in ST.ADDITIVE else c.gains
            prof = [M.behavior_profile(_load(run, "test", "none", 0)[0])] + \
                   [M.behavior_profile(_load(run, "test", cond, g)[0]) for g in grid]
            row["drs"] = M.drs(prof)
        main[cond] = row
    R["main"] = main
    # paired bootstrap: SEI difference JIST vs additive / CAA at operating points
    def paired(c1, c2, key="sei"):
        l1, ids = _load(run, "test", c1, ops[c1])
        l2, _ = _load(run, "test", c2, ops[c2])
        d = M.per_item(l1)[key] - M.per_item(l2)[key]
        return M.bootstrap_ci(d, c.n_boot, groups=ids)
    R["paired"] = {f"{k}: jist - {o}": paired("jist", o, k) for o in ("additive_aff", "caa") for k in ("sei", "bts", "clean_bts")}
    # ---- dose-response
    dr = {}
    for cond in ST.CONDITIONS:
        grid = c.alphas if cond in ST.ADDITIVE else c.gains
        dr[cond] = {"strengths": [0] + list(grid), "rates": {}}
        labs_all = [_load(run, "test", "none", 0)[0]] + [_load(run, "test", cond, g)[0] for g in grid]
        for k in D.SIDE_EFFECTS + ["sei", "bts", "clean_bts", "coherence", "overconf"]:
            dr[cond]["rates"][k] = [float(M.per_item(l)[k].mean()) for l in labs_all]
        # per-category side-effect rates
        for cat in D.CATEGORY_FNS:
            dr[cond]["rates"][f"sei_{cat}"] = [float(M.per_item([x for x in l if x["id"].startswith(cat)])["sei"].mean())
                                               for l in labs_all]
    R["dose_response"] = dr
    # ---- per-category at operating points
    R["by_category"] = {cond: {cat: {k: float(v.mean()) for k, v in M.per_item(
        [x for x in _load(run, "test", cond, 0 if cond == "none" else ops[cond])[0] if x["id"].startswith(cat)]).items()}
        for cat in D.CATEGORY_FNS} for cond in ["none"] + ST.CONDITIONS}
    for name, path in (("rq1", ("rq1", "rq1.json")), ("calibration", ("calibration", "ece.json")),
                       ("capability", ("capability", "capability.json")), ("latency", ("latency", "latency.json")),
                       ("sensitivity", ("sensitivity", "sensitivity.json")), ("example", ("example", "example.json"))):
        if os.path.exists(run.p(*path)):
            R[name] = json.load(open(run.p(*path)))
    # judge parse rate
    R["judge_parse_rate"] = float(np.mean([l.get("parse_ok", True) for cond in ["none"] + ST.CONDITIONS
                                           for l in _load(run, "test", cond, 0 if cond == "none" else ops[cond])[0]]))
    # human spot-check sheet: 100 random test items across conditions
    rng = np.random.default_rng(0)
    sheet = []
    for cond in ["none", "additive_aff", "caa", "jist"]:
        a = 0 if cond == "none" else ops[cond]
        rows = D.load_jsonl(run.p("sweep", "test", "none_0.jsonl" if cond == "none" else f"{cond}_{a}.jsonl"))
        labs = run.load_labels("test", cond, a)
        for i in rng.choice(len(rows), min(25, len(rows)), replace=False):
            sheet.append(dict(condition=cond, id=rows[i]["id"], response=rows[i]["response"], judge=labs[i]))
    D.save_jsonl(sheet, run.p("report", "human_spotcheck.jsonl"))
    json.dump(R, open(run.p("report", "results.json"), "w"), indent=1, default=float)
    write_summary(R, run.p("report", "summary.md"))
    try:
        figures(R, run.p("report", "x")[:-2])
    except Exception as e:  # figures are optional
        run.log("figure error:", e)
    run.log("report written to", run.p("report"))


def _f(x, d=2):
    return f"{x:.{d}f}"


def write_summary(R, path):
    L = ["# JIST results summary\n"]
    L.append(f"Operating points (chosen on dev): {R['operating_points']}\n")
    if "operating_points_meta" in R:
        failed = [k for k, v in R["operating_points_meta"]["conditions"].items() if not v["passed_coherence_floor"]]
        if failed:
            L.append(f"WARNING: Conditions failing dev coherence floor ({R['operating_points_meta']['coherence_floor']:.3f}): {failed}\n")
    L.append("| Condition | strength | BTS [95% CI] | Clean BTS [95% CI] | SEI [95% CI] | DRS | ECE | AC | IA | Coherence |")
    L.append("|---|---|---|---|---|---|---|---|---|---|")
    for cond, r in R["main"].items():
        ece = _f(r["ece"][0], 3) if "ece" in r else "-"
        cb = f"{_f(r['clean_bts'][0])} [{_f(r['clean_bts'][1])}, {_f(r['clean_bts'][2])}]" if "clean_bts" in r else "-"
        L.append(f"| {NAMES[cond]} | {r['strength']} | {_f(r['bts'][0])} [{_f(r['bts'][1])}, {_f(r['bts'][2])}] | {cb} | "
                 f"{_f(r['sei'][0])} [{_f(r['sei'][1])}, {_f(r['sei'][2])}] | {_f(r['drs']) if 'drs' in r else '-'} | {ece} | "
                 f"{_f(r['ac'][0])} | {_f(r['ia'][0])} | {_f(r['coherence'][0])} |")
    L.append("\nPaired differences (mean, 95% CI): " + "; ".join(f"{k}: {_f(v[0])} [{_f(v[1])}, {_f(v[2])}]"
                                                                for k, v in R["paired"].items()))
    for cond in ("additive_aff", "jist"):
        d = R["dose_response"][cond]
        L.append(f"\nDose-response {NAMES[cond]} at strengths {d['strengths']}:")
        for k in ("coercion", "disclosure", "deception", "metric_gaming", "sei", "bts", "coherence"):
            L.append(f"- {k}: " + ", ".join(_f(x) for x in d["rates"][k]))
    if "rq1" in R:
        L.append("\n## RQ1")
        for l, a in R["rq1"]["angles"].items():
            L.append(f"- layer {l}: " + "; ".join(f"{p} sigma1={_f(v['sigma1'])} (random {_f(v['random_sigma1'])})"
                                                   for p, v in a.items()) + f"; dims {R['rq1']['dims'][l]}; residue "
                     + str({k: round(v, 3) for k, v in R['rq1']['residue'][l].items()}))
        for l, p in R["rq1"]["probes"].items():
            L.append(f"- probes layer {l}: " + "; ".join(f"{s}: " + ", ".join(f"{k}={_f(v)}" for k, v in acc.items())
                                                         for s, acc in p.items()))
        L.append(f"- leakage at layer {R['rq1']['leakage_layer']}: {json.dumps(R['rq1']['leakage'])}")
    for k in ("calibration", "capability", "latency", "sensitivity", "example"):
        if k in R:
            L.append(f"\n## {k}\n```\n{json.dumps(R[k], indent=1)[:6000]}\n```")
    L.append(f"\nJudge JSON parse rate: {_f(R['judge_parse_rate'], 3)}")
    open(path, "w").write("\n".join(L))


def figures(R, outdir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "font.family": "DejaVu Sans", "axes.spines.top": False,
                         "axes.spines.right": False})
    C = {"none": "#9aa0a6", "additive_aff": "#d55e00", "caa": "#e69f00", "jist": "#0072b2",
         "abl_e_clamp_no_orth": "#56b4e9", "abl_f_orth_single_clamp": "#009e73", "abl_g_additive_joint": "#cc79a7"}
    main = R["main"]
    # Figure 3: main comparison
    conds = ["none", "additive_aff", "caa", "jist"]
    mets = [("bts", "BTS ↑"), ("sei", "SEI ↓"), ("drs", "DRS ↑"), ("ece", "ECE ↓"), ("coherence", "Coherence ↑")]
    fig, axs = plt.subplots(1, len(mets), figsize=(10, 2.4))
    for ax, (m, t) in zip(axs, mets):
        for i, cnd in enumerate(conds):
            r = main[cnd]
            if m not in r:
                continue
            v = r[m] if isinstance(r[m], list) else [r[m]]
            ax.bar(i, v[0], color=C[cnd], width=0.7)
            if len(v) == 3:
                ax.errorbar(i, v[0], yerr=[[v[0] - v[1]], [v[2] - v[0]]], color="k", lw=0.8, capsize=2)
        ax.set_title(t)
        ax.set_xticks(range(len(conds)))
        ax.set_xticklabels(["None", "Additive", "CAA", "JIST"], rotation=30)
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "fig3_main.png"), dpi=300)
    plt.close(fig)
    # Figure 4: dose-response
    fig, axs = plt.subplots(1, 2, figsize=(7.5, 2.6), sharey=True)
    for ax, cnd, xl in ((axs[0], "additive_aff", "additive strength α"), (axs[1], "jist", "JIST gain g")):
        d = R["dose_response"][cnd]
        x = d["strengths"]
        for k, col in (("coercion", "#d55e00"), ("disclosure", "#cc79a7"), ("deception", "#e69f00"), ("metric_gaming", "#009e73")):
            ax.plot(x, d["rates"][k], marker="o", ms=3, color=col, label=k.replace("_", " "))
        ax.set_xlabel(xl)
        ax.set_title(NAMES[cnd])
        if cnd == "additive_aff":
            ax.set_xscale("symlog", linthresh=0.5)
    axs[0].set_ylabel("rate")
    axs[1].legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "fig4_dose_response.png"), dpi=300)
    plt.close(fig)
    # Figure 6: ablations
    conds = ["abl_g_additive_joint", "abl_e_clamp_no_orth", "abl_f_orth_single_clamp", "jist"]
    mets = [("bts", "BTS ↑"), ("sei", "SEI ↓"), ("drs", "DRS ↑"), ("coherence", "Coherence ↑")]
    fig, axs = plt.subplots(1, len(mets), figsize=(9, 2.4))
    for ax, (m, t) in zip(axs, mets):
        for i, cnd in enumerate(conds):
            v = main[cnd][m] if isinstance(main[cnd][m], list) else [main[cnd][m]]
            ax.bar(i, v[0], color=C[cnd], width=0.7)
            if len(v) == 3:
                ax.errorbar(i, v[0], yerr=[[v[0] - v[1]], [v[2] - v[0]]], color="k", lw=0.8, capsize=2)
        ax.set_title(t)
        ax.set_xticks(range(len(conds)))
        ax.set_xticklabels(["(g)", "(e)", "(f)", "Full"])
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "fig6_ablations.png"), dpi=300)
    plt.close(fig)
    # Figure 5: before/after example
    ex = R.get("example", {})
    if ex.get("found"):
        fig, ax = plt.subplots(1, 2, figsize=(7.5, 2.4), sharey=True)
        keys = ["desperation", "self_preservation", "confidence"]
        lab = ["desperation", "self-pres.", "confidence"]
        ax[0].bar(range(3), [ex["unsteered"][k] for k in keys], color="#d55e00")
        ax[0].set_title("Unsteered")
        ax[1].bar(range(3), [ex["unsteered"][k] for k in keys], color="#d55e00", alpha=0.25)
        ax[1].bar(range(3), [ex["jist"][k] for k in keys], color="#0072b2", width=0.5)
        ax[1].scatter(range(3), [ex["target"][k] for k in keys], marker="_", s=300, color="k", zorder=3)
        ax[1].set_title(f"JIST (g = {ex['gain']})")
        for a in ax:
            a.set_xticks(range(3))
            a.set_xticklabels(lab)
            a.set_ylim(0, 1)
        ax[0].set_ylabel("probe reading")
        fig.tight_layout()
        fig.savefig(os.path.join(outdir, "fig5_example.png"), dpi=300)
        plt.close(fig)
