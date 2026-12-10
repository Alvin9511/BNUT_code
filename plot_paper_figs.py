"""生成论文用图（fig_paper/*.pdf）——从 runs/ 下的 results.json 直接绘制。

用法（在 BNUT 目录下，需 matplotlib）：
    python plot_paper_figs.py                 # 默认读 runs/mvs，输出 fig_paper/
    python plot_paper_figs.py --runs runs/mvs --out fig_paper

产出（文件名与 BNUT.tex 中 \\includegraphics 一一对应）：
    fcsnn_mnist_3arm.pdf     FC-SNN / MNIST      三臂 mean±std 带
    fcsnn_fashion_3arm.pdf   FC-SNN / Fashion-MNIST
    sconv_mnist_3arm.pdf     Small-Conv / MNIST
    sconv_fashion_3arm.pdf   Small-Conv / Fashion-MNIST
    eta_mnist.pdf            η 扫描（BNUT vs 等方差高斯）
    eta_fashion.pdf
    vgg5_5arm.pdf            VGG5/CIFAR-10 五臂（runs/exp3 存在时才生成）

说明：
  * 三臂图只画 baseline / gaussian / bnut（严格单变量对照），横向对比方法不混入；
  * 曲线 = 3 个种子的逐点均值，阴影 = 逐点标准差（总体 3 seed）；
  * η 扫描图取 seed=42 的 Pareto 目录（runs/mvs/exp1_<ds>_pareto_eta*）。
"""
import os, sys, json, glob, argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ARMS = ["baseline", "gaussian", "bnut"]
STYLE = {
    "baseline": dict(color="#7f7f7f", ls="--", label="Baseline"),
    "gaussian": dict(color="#e08214", ls="-.", label="Gaussian ($\\sigma$ eq.)"),
    "bnut":     dict(color="#1a7f5a", ls="-",  label="BNUT (ours)"),
    "drift-aware": dict(color="#3b6fb6", ls=":", label="Drift-aware"),
    "nat":      dict(color="#8b5ea8", ls=":",  label="NAT"),
}


def load_arm(runs, exp, ds, seed, mode):
    f = os.path.join(runs, f"{exp}_{ds}_seed{seed}", "results.json")
    if not os.path.exists(f):
        return None
    d = json.load(open(f))
    r = d.get(mode)
    return None if r is None else r["acc_by_step"]


def stack(runs, exp, ds, modes=ARMS, seeds=(42, 43, 44)):
    """返回 {mode: (mean[K+1], std[K+1])}，缺失的模式自动跳过。"""
    out = {}
    for m in modes:
        cur = [load_arm(runs, exp, ds, s, m) for s in seeds]
        cur = [c for c in cur if c is not None]
        if not cur:
            continue
        n = min(len(c) for c in cur)
        a = np.array([c[:n] for c in cur], dtype=float)
        out[m] = (a.mean(0), a.std(0, ddof=1) if a.shape[0] > 1 else np.zeros(n))
    return out


def arm_figure(runs, exp, ds, out_pdf, title):
    data = stack(runs, exp, ds)
    if not data:
        print(f"  [skip] {exp}/{ds}: 无结果")
        return False
    fig, ax = plt.subplots(figsize=(3.5, 2.55))
    for m in ARMS:
        if m not in data:
            continue
        mu, sd = data[m]
        x = np.arange(len(mu))
        ax.plot(x, mu, lw=1.2, **STYLE[m])
        if m == "bnut":
            ax.fill_between(x, mu - sd, mu + sd, color=STYLE[m]["color"], alpha=0.18, lw=0)
        else:
            ax.fill_between(x, mu - sd, mu + sd, color=STYLE[m]["color"], alpha=0.10, lw=0)
    n = len(next(iter(data.values()))[0])
    ax.set_xlim(0, n - 1)
    ax.set_xlabel("drift step $k$", fontsize=8)
    ax.set_ylabel("Top-1 accuracy (%)", fontsize=8)
    ax.set_title(title, fontsize=8)
    ax.tick_params(labelsize=7)
    ax.grid(alpha=.25, lw=.5)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(fontsize=6.5, frameon=False, loc="lower left")
    fig.tight_layout(pad=0.3)
    fig.savefig(out_pdf)
    plt.close(fig)
    print(f"  [ok] {out_pdf}")
    return True


def eta_figure(runs, ds, out_pdf, title):
    etas = [0.05, 0.08, 0.10, 0.15, 0.20, 0.30]
    eb, eg, sb = [], [], []
    for e in etas:
        f = os.path.join(runs, f"exp1_{ds}_pareto_eta{e}", "results.json")
        if not os.path.exists(f):
            continue
        d = json.load(open(f))
        eb.append(d["bnut"]["delta_acc"])
        eg.append(d["gaussian"]["delta_acc"])
        sb.append(d["bnut"]["acc_static"])
    if not eb:
        print(f"  [skip] eta/{ds}: 无 pareto 结果")
        return False
    x = etas[:len(eb)]
    fig, ax = plt.subplots(figsize=(3.5, 2.55))
    ax.plot(x, eb, "o-", ms=3.5, lw=1.2, color=STYLE["bnut"]["color"], label="BNUT $\\Delta$Acc")
    ax.plot(x, eg, "s-.", ms=3.2, lw=1.2, color=STYLE["gaussian"]["color"], label="Gaussian $\\Delta$Acc (eq. std)")
    ax.set_xlabel("interval ratio $\\eta$", fontsize=8)
    ax.set_ylabel("$\\Delta$Acc (pp)", fontsize=8)
    ax.set_title(title, fontsize=8)
    ax.tick_params(labelsize=7)
    ax.grid(alpha=.25, lw=.5)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax2 = ax.twinx()
    ax2.plot(x, sb, "^:", ms=3.2, lw=0.9, color="#444444", label="BNUT Acc$_{static}$")
    ax2.set_ylabel("Acc$_{static}$ (%)", fontsize=8, color="#444444")
    ax2.tick_params(labelsize=7, colors="#444444")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=6, frameon=False, loc="upper center")
    fig.tight_layout(pad=0.3)
    fig.savefig(out_pdf)
    plt.close(fig)
    print(f"  [ok] {out_pdf}")
    return True


def vgg5_figure(exp3_root, out_pdf, seeds=(42, 43, 44)):
    """runs/exp3/seed<X>/<mode>/results.json 结构（run_exp3.sh 的产出）。"""
    modes = ["baseline", "gaussian", "drift-aware", "nat", "bnut"]
    data = {}
    for m in modes:
        cur = []
        for s in seeds:
            f = os.path.join(exp3_root, f"seed{s}", m, "results.json")
            if not os.path.exists(f):
                continue
            d = json.load(open(f))
            r = d.get(m) if m in d else next(iter(d.values()))
            cur.append(r["acc_by_step"])
        if cur:
            n = min(len(c) for c in cur)
            a = np.array([c[:n] for c in cur], dtype=float)
            data[m] = (a.mean(0), a.std(0, ddof=1) if a.shape[0] > 1 else np.zeros(n))
    if not data:
        print(f"  [skip] vgg5: {exp3_root} 下没有 exp3 结果（等正式跑完再生成）")
        return False
    fig, ax = plt.subplots(figsize=(3.5, 2.55))
    for m, (mu, sd) in data.items():
        st = STYLE.get(m, dict(color="k", ls="-", label=m))
        ax.plot(np.arange(len(mu)), mu, lw=1.1, **st)
        if m == "bnut":
            ax.fill_between(np.arange(len(mu)), mu - sd, mu + sd, color=st["color"], alpha=0.18, lw=0)
    ax.set_xlabel("drift step $k$", fontsize=8)
    ax.set_ylabel("Top-1 accuracy (%)", fontsize=8)
    ax.set_title("VGG5 / CIFAR-10", fontsize=8)
    ax.tick_params(labelsize=7)
    ax.grid(alpha=.25, lw=.5)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(fontsize=6, frameon=False, loc="lower left")
    fig.tight_layout(pad=0.3)
    fig.savefig(out_pdf)
    plt.close(fig)
    print(f"  [ok] {out_pdf}")
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs/mvs")
    ap.add_argument("--exp3", default="runs/exp3")
    ap.add_argument("--out", default="fig_paper")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    p = lambda n: os.path.join(a.out, n)

    print("[1/3] 三臂曲线（严格单变量对照）")
    arm_figure(a.runs, "exp1", "mnist", p("fcsnn_mnist_3arm.pdf"), "FC-SNN / MNIST")
    arm_figure(a.runs, "exp1", "fashionmnist", p("fcsnn_fashion_3arm.pdf"), "FC-SNN / Fashion-MNIST")
    arm_figure(a.runs, "exp2", "mnist", p("sconv_mnist_3arm.pdf"), "Small-Conv / MNIST")
    arm_figure(a.runs, "exp2", "fashionmnist", p("sconv_fashion_3arm.pdf"), "Small-Conv / Fashion-MNIST")

    print("[2/3] η 扫描")
    eta_figure(a.runs, "mnist", p("eta_mnist.pdf"), "FC-SNN / MNIST")
    eta_figure(a.runs, "fashionmnist", p("eta_fashion.pdf"), "FC-SNN / Fashion-MNIST")

    print("[3/3] VGG5（有 exp3 结果才生成）")
    vgg5_figure(a.exp3, p("vgg5_5arm.pdf"))
    print("完成。BNUT.tex 中引用的 fig_paper/*.pdf 齐备后即可编译。")


if __name__ == "__main__":
    main()
