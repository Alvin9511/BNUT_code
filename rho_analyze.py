#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""rho（器件间漂移指数散布）消融结果汇总。

读取 run_rho_ablation.sh 产出的 runs/rho/<net>_<ds>_seed<S>/results.json，
每个 results.json 的每个臂下带 "rho_ablation" 字段（rho -> 指标）。

产出：
  rho_summary.md   人读表格（行=臂，列=rho，格=ΔAcc mean±std）
  rho_table.tex    LaTeX 表（可直接 \\input）
  rho_gap.csv      逐种子配对差（Gaussian−BNUT、NAT−BNUT 等）
  rho_gap.pdf/png  配对差随 rho 的曲线（论文图）

用法：
  python rho_analyze.py --root runs/rho
"""
import argparse, csv, glob, json, os, statistics as st
from collections import defaultdict

ORDER = ["baseline", "gaussian", "bnut", "drift-aware", "nat"]
NETNAME = {"exp1": "FC-SNN", "exp2": "Small-Conv", "exp3": "VGG5"}
DSNAME = {"mnist": "MNIST", "fashionmnist": "Fashion-MNIST", "cifar10": "CIFAR-10"}
ARMNAME = {"baseline": "Baseline", "gaussian": "Gaussian", "bnut": "BNUT (ours)",
           "drift-aware": "Drift-aware", "nat": "NAT"}


def disp(net, ds):
    return f"{NETNAME.get(net, net)}/{DSNAME.get(ds, ds)}"


def load(root):
    """返回 recs[(net, ds, arm)][rho][seed] = dict(static, end, dacc, R)，以及观测到的 K 集合。"""
    recs = defaultdict(lambda: defaultdict(dict))
    ks = set()
    for f in sorted(glob.glob(os.path.join(root, "*", "results.json"))):
        d = json.load(open(f))
        tag = os.path.basename(os.path.dirname(f))
        parts = tag.split("_")
        if len(parts) < 3 or not parts[-1].startswith("seed"):
            continue
        net, ds, seed = parts[0], "_".join(parts[1:-1]), int(parts[-1][4:])
        for arm, r in d.items():
            if not isinstance(r, dict) or "rho_ablation" not in r:
                continue
            if isinstance(r.get("cfg"), dict) and "drift_steps" in r["cfg"]:
                ks.add(int(r["cfg"]["drift_steps"]))
            for rho, v in r["rho_ablation"].items():
                recs[(net, ds, arm)][float(rho)][seed] = dict(
                    static=v["acc_static"], end=v["acc_drift_K"],
                    dacc=v["delta_acc"], R=v.get("retention", 100.0 * v["acc_drift_K"] / max(v["acc_static"], 1e-9)))
    return recs, (sorted(ks)[0] if len(ks) == 1 else (sorted(ks) if ks else None))


def ms(vals):
    vals = [v for v in vals if v is not None]
    if not vals:
        return None, None, 0
    m = sum(vals) / len(vals)
    s = st.stdev(vals) if len(vals) > 1 else 0.0
    return m, s, len(vals)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="runs/rho")
    ap.add_argument("--no-fig", action="store_true")
    a = ap.parse_args()

    recs, K = load(a.root)
    if not recs:
        print(f"[rho_analyze] {a.root} 下没有带 rho_ablation 的结果，先跑 run_rho_ablation.sh")
        return
    Kstr = (str(K) if isinstance(K, int) else ("/" .join(map(str, K)) if K else "?"))

    keys = sorted(recs.keys(), key=lambda k: (k[0], k[1], ORDER.index(k[2]) if k[2] in ORDER else 99))
    rhos = sorted({r for k in recs for r in recs[k]})

    # ---------- Markdown：每个 (net, ds) 一张 ΔAcc 表 ----------
    md = ["# rho（器件间漂移指数散布）消融\n",
          "口径：同一训练好的模型，仅改变部署侧 $\\nu_i=\\nu(1+\\rho u)$ 的散布幅度后重测；"
          "训练不含 $\\rho$，故各 $\\rho$ 点之间为严格单变量。数值为 ΔAcc（pp，mean±std，n=种子数）。\n"]
    tex_rows = []
    for (net, ds) in sorted({(k[0], k[1]) for k in keys}):
        arms = [k[2] for k in keys if k[0] == net and k[1] == ds]
        md.append(f"\n## {disp(net,ds)}\n")
        md.append("| 臂 | " + " | ".join(f"ρ={r:g}" for r in rhos) + " |")
        md.append("|---|" + "---|" * len(rhos))
        for arm in arms:
            cells = []
            for r in rhos:
                m, s, n = ms([recs[(net, ds, arm)][r][sd]["dacc"]
                              for sd in recs[(net, ds, arm)].get(r, {})])
                cells.append("—" if m is None else f"{m:.2f}±{s:.2f}")
            md.append(f"| {ARMNAME.get(arm,arm)} | " + " | ".join(cells) + " |")
            tex_rows.append((net, ds, arm, [ms([recs[(net, ds, arm)][r][sd]["dacc"]
                                                for sd in recs[(net, ds, arm)].get(r, {})])
                                            for r in rhos]))
        # 配对差（同种子）
        md.append("\n配对差（同种子，正值=BNUT 更优）：\n")
        md.append("| 对比 | " + " | ".join(f"ρ={r:g}" for r in rhos) + " |")
        md.append("|---|" + "---|" * len(rhos))
        for base in ["gaussian", "baseline", "drift-aware", "nat"]:
            if (net, ds, base) not in recs or (net, ds, "bnut") not in recs:
                continue
            cells = []
            for r in rhos:
                b = recs[(net, ds, base)].get(r, {})
                u = recs[(net, ds, "bnut")].get(r, {})
                common = sorted(set(b) & set(u))
                m, s, n = ms([b[sd]["dacc"] - u[sd]["dacc"] for sd in common])
                cells.append("—" if m is None else f"{m:+.2f}±{s:.2f}")
            md.append(f"| {ARMNAME.get(base,base)} − BNUT | " + " | ".join(cells) + " |")

    open(os.path.join(a.root, "rho_summary.md"), "w").write("\n".join(md) + "\n")

    # ---------- LaTeX ----------
    lines = [r"\begin{table}[htbp]", r"\centering",
             r"\caption{器件间漂移指数散布 $\rho$ 的消融：漂移致精度衰减 $\Delta$Acc（pp，mean$\pm$std，$K=%s$）。"
             r"同一模型仅改部署侧散布幅度，训练不变，故各列为严格单变量。}" % Kstr,
             r"\label{tab:rho}", r"\small", r"\setlength{\tabcolsep}{5pt}",
             r"\begin{tabular}{ll" + "c" * len(rhos) + "}", r"\toprule",
             r"\textbf{设置} & \textbf{方法} & " + " & ".join(r"$\rho=%g$" % r for r in rhos) + r" \\", r"\midrule"]
    for net, ds, arm, cells in tex_rows:
        nm = disp(net, ds)
        cs = " & ".join("--" if c[0] is None else
                        (r"$\mathbf{%.2f{\pm}%.2f}$" % (c[0], c[1]) if arm == "bnut"
                         else r"$%.2f{\pm}%.2f$" % (c[0], c[1]))
                        for c in cells)
        lines.append(f"{nm} & {ARMNAME.get(arm, arm)} & {cs} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    open(os.path.join(a.root, "rho_table.tex"), "w").write("\n".join(lines) + "\n")

    # ---------- 逐种子配对差 CSV ----------
    with open(os.path.join(a.root, "rho_gap.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["net", "dataset", "seed", "rho", "arm", "acc_static", "acc_end", "delta_acc", "retention",
                    "gap_gauss_minus_bnut", "gap_baseline_minus_bnut"])
        for (net, ds, arm), byrho in sorted(recs.items()):
            for r, byseed in sorted(byrho.items()):
                for sd, v in sorted(byseed.items()):
                    gg = gb = ""
                    if arm == "bnut":
                        o = recs.get((net, ds, "gaussian"), {}).get(r, {}).get(sd)
                        if o: gg = f"{o['dacc'] - v['dacc']:.4f}"
                        o = recs.get((net, ds, "baseline"), {}).get(r, {}).get(sd)
                        if o: gb = f"{o['dacc'] - v['dacc']:.4f}"
                    w.writerow([net, ds, sd, r, arm, f"{v['static']:.4f}", f"{v['end']:.4f}",
                                f"{v['dacc']:.4f}", f"{v['R']:.2f}", gg, gb])

    # ---------- 关键数字 ----------
    print(f"\n=== rho 消融关键数字（{a.root}）===")
    for (net, ds) in sorted({(k[0], k[1]) for k in keys}):
        if (net, ds, "gaussian") not in recs or (net, ds, "bnut") not in recs:
            continue
        for r in rhos:
            b = recs[(net, ds, "gaussian")].get(r, {})
            u = recs[(net, ds, "bnut")].get(r, {})
            common = sorted(set(b) & set(u))
            if not common:
                continue
            gaps = [b[sd]["dacc"] - u[sd]["dacc"] for sd in common]
            m, s, n = ms(gaps)
            wins = sum(1 for g in gaps if g > 0)
            print(f"  {disp(net,ds):20s} rho={r:<4g} gap(Gauss-BNUT)={m:+.2f}±{s:.2f}  BNUT胜 {wins}/{n}")

    # ---------- 图 ----------
    if not a.no_fig:
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            groups = sorted({(k[0], k[1]) for k in keys})
            fig, axs = plt.subplots(1, len(groups), figsize=(4.0 * len(groups), 3.4), squeeze=False)
            for ax, (net, ds) in zip(axs[0], groups):
                for base, style in [("gaussian", "o-"), ("baseline", "s--"), ("drift-aware", "^:"), ("nat", "d-.")]:
                    if (net, ds, base) not in recs or (net, ds, "bnut") not in recs:
                        continue
                    xs, mm, ss = [], [], []
                    for r in rhos:
                        b = recs[(net, ds, base)].get(r, {})
                        u = recs[(net, ds, "bnut")].get(r, {})
                        common = sorted(set(b) & set(u))
                        if not common:
                            continue
                        m, s, _ = ms([b[sd]["dacc"] - u[sd]["dacc"] for sd in common])
                        xs.append(r); mm.append(m); ss.append(s)
                    ax.errorbar(xs, mm, yerr=ss, fmt=style, capsize=3, lw=1.4, ms=4, label=f"{base} − BNUT")
                ax.axhline(0, color="k", lw=0.8, alpha=0.5)
                ax.set_xlabel(r"$\rho$ (device-to-device spread)")
                ax.set_ylabel(r"$\Delta$Acc gap (pp)")
                ax.set_title(disp(net, ds))
                ax.grid(alpha=0.3); ax.legend(fontsize=7)
            fig.tight_layout()
            for ext in ("pdf", "png"):
                fig.savefig(os.path.join(a.root, f"rho_gap.{ext}"), dpi=160)
            print(f"  图：{a.root}/rho_gap.pdf|png")
        except Exception as e:
            print(f"  [warn] 画图失败（缺 matplotlib？）：{e}")

    print(f"\n已写出：{a.root}/rho_summary.md  {a.root}/rho_table.tex  {a.root}/rho_gap.csv")


if __name__ == "__main__":
    main()
