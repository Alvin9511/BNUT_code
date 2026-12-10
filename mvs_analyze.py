"""MVS 结果汇总：主表(mean±std, n=3) + exp1 等方差 Pareto 表 + 自检。

用法（在 BNUT 目录下）:  python mvs_analyze.py [runs/mvs]
产出: <root>/summary_table1.md, summary_table2_pareto.md, summary.csv, sanity.txt
"""
import sys, os, json, glob, math

ROOT = sys.argv[1] if len(sys.argv) > 1 else "runs/mvs"
MODES = ["baseline", "gaussian", "drift-aware", "nat", "bnut"]
DATASETS = [("mnist", "MNIST"), ("fashionmnist", "Fashion-MNIST")]
EXPS = [("exp1", "FC-SNN"), ("exp2", "Small-Conv")]
SEEDS = [42, 43, 44]


def load_main(exp, ds, seed):
    f = os.path.join(ROOT, f"{exp}_{ds}_seed{seed}", "results.json")
    return json.load(open(f)) if os.path.exists(f) else None


def mean_std(xs):
    n = len(xs)
    m = sum(xs) / n
    if n < 2:
        return m, 0.0
    v = sum((x - m) ** 2 for x in xs) / (n - 1)          # 样本标准差
    return m, math.sqrt(v)


def fmt(m, s):
    return f"{m:.2f} ± {s:.2f}"


rows = []          # (exp, ds, mode, seed, acc0, accK, dAcc)
missing = []
for exp, _ in EXPS:
    for ds, _ in DATASETS:
        for seed in SEEDS:
            d = load_main(exp, ds, seed)
            if d is None:
                missing.append(f"{exp}_{ds}_seed{seed}")
                continue
            for m in MODES:
                if m not in d:
                    missing.append(f"{exp}_{ds}_seed{seed}:{m}")
                    continue
                r = d[m]
                rows.append((exp, ds, m, seed, r["acc_static"], r["acc_drift_K"], r["delta_acc"]))

# ---------------- Table 1 ----------------
lines = ["# Table 1  Main results (mean ± std over 3 seeds, K=500 drift steps)", ""]
for exp, expname in EXPS:
    for ds, dsname in DATASETS:
        lines.append(f"## {expname} / {dsname}")
        lines.append("")
        lines.append("| Method | Acc@static (%) | Acc@K=500 (%) | ΔAcc (pp) ↓ | gap to baseline (pp) |")
        lines.append("|---|---|---|---|---|")
        base = None
        for m in MODES:
            sub = [r for r in rows if r[0] == exp and r[1] == ds and r[2] == m]
            if not sub:
                continue
            a0 = mean_std([r[4] for r in sub]); a1 = mean_std([r[5] for r in sub]); d = mean_std([r[6] for r in sub])
            if m == "baseline":
                base = d[0]
            gap = "" if base is None else f"{d[0] - base:+.2f}"
            lines.append(f"| {m} | {fmt(*a0)} | {fmt(*a1)} | **{fmt(*d)}** | {gap} |")
        lines.append("")

# ---------------- 配对差值（同一 seed 相减，避免种子噪声） ----------------
lines.append("## Paired ΔAcc differences (same seed, mean over 3 seeds)")
lines.append("")
lines.append("| Setting | ΔAcc(bnut) − ΔAcc(gaussian) | ΔAcc(gaussian) − ΔAcc(baseline) | ΔAcc(bnut) − ΔAcc(baseline) |")
lines.append("|---|---|---|---|")
for exp, expname in EXPS:
    for ds, dsname in DATASETS:
        d = {}
        for m in ("baseline", "gaussian", "bnut"):
            sub = sorted([r for r in rows if r[0] == exp and r[1] == ds and r[2] == m], key=lambda r: r[3])
            d[m] = [r[6] for r in sub]
        if min(len(v) for v in d.values()) == 0:
            continue
        bg = mean_std([b - g for b, g in zip(d["bnut"], d["gaussian"])])
        gb = mean_std([g - b for g, b in zip(d["gaussian"], d["baseline"])])
        bb = mean_std([b - b0 for b, b0 in zip(d["bnut"], d["baseline"])])
        lines.append(f"| {expname} / {dsname} | **{fmt(*bg)}** | {fmt(*gb)} | {fmt(*bb)} |")
lines.append("")
lines.append("> 负值 = 左边方法的 ΔAcc 更小 = 抗漂移更好。")
lines.append("")

open(os.path.join(ROOT, "summary_table1.md"), "w", encoding="utf-8").write("\n".join(lines))

# ---------------- Table 2: exp1 等方差 Pareto ----------------
p2 = ["# Table 2  Equal-variance Pareto sweep (FC-SNN, seed=42, K=500)", "",
      "σ = 0.2598·η 保证 std(W) 相同（bnut: η·G/√6；gaussian: √2·σ）。", "",
      "| η | σ | std(W)_bnut | std(W)_gauss | ΔAcc bnut (pp) | ΔAcc gaussian (pp) | bnut − gauss | Acc@static bnut | Acc@static gauss |",
      "|---|---|---|---|---|---|---|---|---|"]
eta_pts = []
for ds, dsname in DATASETS:
    p2.append(f"## {dsname}")
    p2.append("")
    for eta in ["0.05", "0.08", "0.10", "0.15", "0.20", "0.30"]:
        f = os.path.join(ROOT, f"exp1_{ds}_pareto_eta{eta}", "results.json")
        if not os.path.exists(f):
            continue
        d = json.load(open(f))
        rb, rg = d.get("bnut"), d.get("gaussian")
        if not (rb and rg):
            continue
        e = float(eta); s = float(rb["cfg"]["gaussian_sigma"]); G = 0.9
        swb = e * G / math.sqrt(6.0); swg = math.sqrt(2.0) * s
        eta_pts.append((ds, e, s, swb, swg, rb["delta_acc"], rg["delta_acc"], rb["acc_static"], rg["acc_static"]))
        p2.append(f"| {e:.2f} | {s:.4f} | {swb:.4f} | {swg:.4f} | {rb['delta_acc']:.2f} | {rg['delta_acc']:.2f} | "
                  f"**{rb['delta_acc'] - rg['delta_acc']:+.2f}** | {rb['acc_static']:.2f} | {rg['acc_static']:.2f} |")
    p2.append("")
open(os.path.join(ROOT, "summary_table2_pareto.md"), "w", encoding="utf-8").write("\n".join(p2))

# ---------------- LaTeX (booktabs) ----------------
NAME = {"baseline": "Baseline", "gaussian": "Gaussian", "drift-aware": "Drift-aware", "nat": "NAT", "bnut": "BNUT (ours)"}
tex = [r"\begin{table*}[t]", r"\centering", r"\small",
       r"\caption{Accuracy before drift (Acc@static) and after $K{=}500$ drift steps (Acc@$K$),"
       r" with drift-induced loss $\Delta$Acc. Mean $\pm$ std over 3 seeds. Lower $\Delta$Acc is better.}",
       r"\label{tab:main}",
       r"\begin{tabular}{llccc}", r"\toprule",
       r"Setting & Method & Acc@static (\%) & Acc@$K$ (\%) & $\Delta$Acc (pp) $\downarrow$ \\", r"\midrule"]
for exp, expname in EXPS:
    for ds, dsname in DATASETS:
        first = True
        stats = {}
        for m in MODES:
            sub = [r for r in rows if r[0] == exp and r[1] == ds and r[2] == m]
            stats[m] = (mean_std([r[4] for r in sub]), mean_std([r[5] for r in sub]), mean_std([r[6] for r in sub]))
        best_d = min(stats, key=lambda m: stats[m][2][0])
        best_k = max(stats, key=lambda m: stats[m][1][0])

        def tex_cell(v, bold=False):
            return (r"\textbf{%.2f $\pm$ %.2f}" if bold else r"%.2f $\pm$ %.2f") % (v[0], v[1])

        for m in MODES:
            a0, a1, d = stats[m]
            setting = (expname + " / " + dsname.replace("-", r"\mbox{-}")) if first else ""
            tex.append(f"{setting} & {NAME[m]} & {tex_cell(a0)} & {tex_cell(a1, m == best_k)} & {tex_cell(d, m == best_d)}" + r" \\")
            first = False
        tex.append(r"\midrule")
tex[-1] = r"\bottomrule"
tex += [r"\end{tabular}", r"\end{table*}", ""]

tex += [r"\begin{table}[t]", r"\centering", r"\small",
        r"\caption{Equal-variance Pareto sweep on FC-SNN (seed 42): $\sigma$ is chosen so that"
        r" $\mathrm{std}(W)$ matches the BNUT arm exactly.}",
        r"\label{tab:pareto}", r"\begin{tabular}{ccccc}", r"\toprule",
        r"Dataset & $\eta$ & $\sigma$ & $\Delta$Acc BNUT & $\Delta$Acc Gaussian \\", r"\midrule"]
for ds, dsname in DATASETS:
    first = True
    for (d2, e, s, swb, swg, rb, rg, a0b, a0g) in eta_pts:
        if d2 != ds:
            continue
        tex.append(f"{dsname if first else ''} & {e:.2f} & {s:.4f} & {rb:.2f} & {rg:.2f} \\\\")
        first = False
    tex.append(r"\midrule")
tex[-1] = r"\bottomrule"
tex += [r"\end{tabular}", r"\end{table}", ""]
open(os.path.join(ROOT, "summary_tables.tex"), "w", encoding="utf-8").write("\n".join(tex))

# ---------------- Table 3: 保持率 / 部署精度 / 胜场 ----------------
p3 = ["# Table 3  Retention, deployed accuracy and win counts", "",
      "R = Acc@K / Acc@static（相对保持率，抵消各方法静态精度不同带来的排名偏差）。", ""]
p3.append("| Setting | Method | Acc@static | Acc@K | R (%) |")
p3.append("|---|---|---|---|---|")
for exp, expname in EXPS:
    for ds, dsname in DATASETS:
        for m in MODES:
            sub = [r for r in rows if r[0] == exp and r[1] == ds and r[2] == m]
            if not sub:
                continue
            a0 = mean_std([r[4] for r in sub]); a1 = mean_std([r[5] for r in sub])
            p3.append(f"| {expname}/{dsname} | {m} | {a0[0]:.2f} | {a1[0]:.2f} | {100*a1[0]/a0[0]:.2f} |")
p3.append("")
p3.append("## Per-seed win counts (ΔAcc lower is better)")
p3.append("")
p3.append("| Pair | bnut wins | gaussian wins | tie |")
p3.append("|---|---|---|---|")
for exp, expname in EXPS:
    for ds, dsname in DATASETS:
        b = {r[3]: r[6] for r in rows if r[0] == exp and r[1] == ds and r[2] == "bnut"}
        g = {r[3]: r[6] for r in rows if r[0] == exp and r[1] == ds and r[2] == "gaussian"}
        w = t = l = 0
        for s in sorted(set(b) & set(g)):
            if b[s] < g[s] - 1e-9: w += 1
            elif b[s] > g[s] + 1e-9: l += 1
            else: t += 1
        p3.append(f"| {expname}/{dsname} | **{w}/{w+l+t}** | {l}/{w+l+t} | {t} |")
p3.append("")
open(os.path.join(ROOT, "summary_table3_retention.md"), "w", encoding="utf-8").write("\n".join(p3))

# ---------------- 图：ΔAcc 分组柱状 ----------------
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    settings = [(e, d) for e, _ in EXPS for d, _ in DATASETS]
    labels = [f"{en}\n{dn}" for (e, en) in EXPS for (d, dn) in DATASETS]
    fig, ax = plt.subplots(figsize=(9.2, 4.0))
    width = 0.16
    xs = np.arange(len(settings))
    for i, m in enumerate(MODES):
        vals, errs = [], []
        for e, d in settings:
            sub = [r for r in rows if r[0] == e and r[1] == d and r[2] == m]
            mm, ss = mean_std([r[6] for r in sub]) if sub else (0, 0)
            vals.append(mm); errs.append(ss)
        ax.bar(xs + (i - 2) * width, vals, width, yerr=errs, capsize=2, label=m)
    ax.set_xticks(xs); ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylabel("ΔAcc = Acc@static − Acc@K=500  (pp, lower is better)")
    ax.set_title("Drift-induced accuracy loss across 4 settings (mean ± std, n=3 seeds)")
    ax.grid(axis="y", alpha=.3); ax.legend(ncol=5, fontsize=8); fig.tight_layout()
    fig.savefig(os.path.join(ROOT, "summary_fig_delta_acc.png"), dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.6))
    for ax, (ds, dsname) in zip(axes, DATASETS):
        for m in ("bnut", "gaussian"):
            pts = [(e, rb, rg) for (d2, e, s, swb, swg, rb, rg, a0b, a0g) in eta_pts if d2 == ds]
            pts = sorted(pts)
            if pts:
                ax.plot([p[0] for p in pts], [p[1] for p in pts], "o-", label=f"bnut ΔAcc")
                ax.plot([p[0] for p in pts], [p[2] for p in pts], "s--", label=f"gaussian ΔAcc")
        ax.set_title(f"{dsname} (FC-SNN)"); ax.set_xlabel("η  (σ = 0.2598η, equal std(W))")
        ax.set_ylabel("ΔAcc (pp)"); ax.grid(alpha=.3); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(ROOT, "summary_fig_pareto.png"), dpi=160)
    plt.close(fig)
    print("figures -> summary_fig_delta_acc.png, summary_fig_pareto.png")
except Exception as e:
    print("!! figure skipped:", e)

# ---------------- CSV ----------------
c = ["exp,dataset,method,seed,acc_static,acc_driftK,delta_acc"]
for r in sorted(rows):
    c.append(f"{r[0]},{r[1]},{r[2]},{r[3]},{r[4]:.4f},{r[5]:.4f},{r[6]:.4f}")
open(os.path.join(ROOT, "summary.csv"), "w", encoding="utf-8").write("\n".join(c) + "\n")

# ---------------- 自检 ----------------
sn = []
sn.append(f"runs found: {len(rows)//len(MODES)} arm-set(s); missing: {missing if missing else 'none'}")
# 1) 同配置不同 seed 是否真的不同
for exp, _ in EXPS:
    for ds, _ in DATASETS:
        vals = {}
        for seed in SEEDS:
            d = load_main(exp, ds, seed)
            if d:
                vals[seed] = round(d["baseline"]["acc_static"], 3)
        sn.append(f"{exp}/{ds} baseline Acc@static by seed: {vals}  "
                  f"{'OK distinct' if len(set(vals.values())) > 1 else '!! identical'}")
# 2) K 是否 500、T 是否一致
for exp, _ in EXPS:
    kset, tset, ep = set(), set(), set()
    for ds, _ in DATASETS:
        for seed in SEEDS:
            d = load_main(exp, ds, seed)
            if not d:
                continue
            for m in d:
                kset.add(d[m]["cfg"]["drift_steps"]); tset.add(d[m]["cfg"]["time_steps"]); ep.add(d[m]["cfg"]["epochs"])
    sn.append(f"{exp}: K={sorted(kset)} T={sorted(tset)} epochs={sorted(ep)}")
# 3) 等方差校验（主表 eta=0.1 vs sigma=0.026）
sn.append(f"std(W) check: bnut eta=0.1 -> {0.1*0.9/math.sqrt(6):.4f}; gaussian sigma=0.026 -> {math.sqrt(2)*0.026:.4f}")
# 4) exp1 nat 起点是否偏低（假象排查）
for ds, _ in DATASETS:
    a = [r for r in rows if r[0] == "exp1" and r[1] == ds and r[2] == "nat"]
    b = [r for r in rows if r[0] == "exp1" and r[1] == ds and r[2] == "baseline"]
    if a and b:
        sn.append(f"exp1/{ds} nat Acc@static {mean_std([r[4] for r in a])[0]:.2f} vs baseline "
                  f"{mean_std([r[4] for r in b])[0]:.2f}  (nat 起点低会虚增其抗漂移排名)")
open(os.path.join(ROOT, "sanity.txt"), "w", encoding="utf-8").write("\n".join(sn) + "\n")

print("\n".join(lines))
print("\n".join(p2))
print("=" * 70)
print("\n".join(sn))
print("\nwrote:", ROOT, "-> summary_table1.md, summary_table2_pareto.md, summary.csv, sanity.txt")
