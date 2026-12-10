#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
exp3（VGG-5 / CIFAR-10）逐层信号诊断 —— 只前向、不训练，CPU 也能跑（约 1~3 分钟）。

回答一个问题：去掉 BN 后，各层"电流/阈值"是否失衡？
  · 电流 std 远大于 1（V_th）→ 该层几乎每个时间步都发放（rate→1），脉冲退化为常数，
    替代梯度在 v≫V_th 处趋近 0，该层此后基本学不动（深层"信号弱"的真实成因）；
  · 电流 std 远小于 1 → 该层几乎不发放，同样没有梯度。

用法（云端）：
    python diag_exp3_signal.py                      # 默认对比 legacy 与 fanin(1.0/1.5/2.0/3.0)
    python diag_exp3_signal.py --init-stds 1.5 2.0  # 只测指定值
    python diag_exp3_signal.py --steps 100          # 再加 100 步真实训练后复测（GPU 上很快）
"""
import argparse
import numpy as np
import torch

from bnut_exp3_vgg5_cifar10 import Config, build_model, get_dataloaders


def build(init_mode, init_std, args):
    cfg = Config(model="vgg5", dataset="cifar10", mode="baseline", device="cpu",
                 epochs=1, eta=0.0, use_bn=False, pool_mode="max",
                 readout_mode="spike", batch_size=args.batch, time_steps=args.T,
                 init_mode=init_mode, init_std=init_std)
    torch.manual_seed(args.seed)
    return cfg, build_model(cfg)


def probe(model, batches, steps=0, lr=1e-3):
    """跑前向收集每层电流/发放；steps>0 时先做几步真实训练再复测。"""
    rec = {}
    state = {"on": False}

    def pre(m, a, i):
        if state["on"]:
            rec.setdefault(i, {"cur": [], "spk": []})["cur"].append(a[0].detach())

    def post(m, a, out, i):
        if state["on"]:
            rec[i]["spk"].append(out.detach())

    handles = []
    for i, lif in enumerate(model.lifs):
        handles.append(lif.register_forward_pre_hook(lambda m, a, i=i: pre(m, a, i)))
        handles.append(lif.register_forward_hook(lambda m, a, out, i=i: post(m, a, out, i)))

    if steps > 0:
        model.train()
        opt = torch.optim.Adam(model.parameters(), lr=lr)
        crit = torch.nn.CrossEntropyLoss()
        for s in range(steps):
            x, y = batches[s % len(batches)]
            opt.zero_grad()
            loss = crit(model(x, train=True), y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            model.clamp_centers()

    model.eval()
    state["on"] = True
    logits_all, y_all = [], []
    with torch.no_grad():
        for x, y in batches:
            logits_all.append(model(x, train=False))
            y_all.append(y)
    state["on"] = False
    for h in handles:
        h.remove()

    rows = []
    for i in range(len(model.lifs)):
        cur = torch.cat(rec[i]["cur"], dim=1)          # [T, sumB, ...]
        spk = torch.cat(rec[i]["spk"], dim=1)
        rows.append({
            "layer": i,
            "z_mean": float(cur.mean()),
            "z_std": float(cur.std()),
            "rate": float(spk.mean()),
        })
    lg = torch.cat(logits_all)
    yy = torch.cat(y_all)
    return rows, float(lg.std()), float((lg.argmax(1) == yy).float().mean() * 100)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init-modes", nargs="*", default=["legacy", "fanin"])
    ap.add_argument("--init-stds", nargs="*", type=float, default=[1.0, 1.5, 2.0, 3.0])
    ap.add_argument("--T", type=int, default=20)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--batches", type=int, default=4)
    ap.add_argument("--steps", type=int, default=0, help="先训练 N 步再复测（0=只看初始化）")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    cfg0 = Config(dataset="cifar10", batch_size=a.batch, time_steps=a.T, num_workers=2)
    trl, _ = get_dataloaders(cfg0)
    batches = []
    for i, b in enumerate(trl):
        if i >= a.batches:
            break
        batches.append(b)

    combos = []
    for m in a.init_modes:
        if m == "legacy":
            combos.append(("legacy", 0.0))
        else:
            for s in a.init_stds:
                combos.append(("fanin", s))

    print("\n各层 fan-in / 初始 std(W) / 电流 std(z) / 发放率（T=%d, batch=%d, %d 批）" % (a.T, a.batch, a.batches))
    if a.steps:
        print("（已先训练 %d 步再复测）" % a.steps)

    for mode, std in combos:
        cfg, model = build(mode, std, a)
        wstd = [float(m_.mem.effective_weight(False).std()) for m_ in model.mem_layers]
        fanin = [m_.mem.fan_in for m_ in model.mem_layers]
        rows, lg_std, acc = probe(model, batches, steps=a.steps)
        tag = "legacy" if mode == "legacy" else "fanin@%.1f" % std
        print("\n" + "=" * 78)
        print("[%s]  未训练精度 %.2f%%   logits std %.3f" % (tag, acc, lg_std))
        print("%-6s %-8s %-10s %-10s %-10s %-10s" % ("层", "fan-in", "std(W)", "mean(z)", "std(z)", "rate"))
        warn = []
        for r, fi, ws in zip(rows, fanin, wstd):
            print("%-6d %-8d %-10.4f %-10.3f %-10.3f %-10.3f" % (
                r["layer"], fi, ws, r["z_mean"], r["z_std"], r["rate"]))
            if r["rate"] > 0.95:
                warn.append("L%d 饱和(rate=%.2f)" % (r["layer"], r["rate"]))
            elif r["rate"] < 0.02:
                warn.append("L%d 静默(rate=%.3f)" % (r["layer"], r["rate"]))
        print("判读:", "；".join(warn) if warn else "各层发放率均在 0.02~0.95，梯度通路健康")

    print("\n提示：std(z) 落在 0.5~2.0、rate 落在 0.05~0.5 的层才学得动；"
          "\n      若 legacy 下深层 rate≈1.00 而 fanin 回落，说明修复有效。"
          "\n      选定 --init-std 后，把 exp3 正式跑起来（run_exp3.sh 默认已用 fanin + 1.5）。")


if __name__ == "__main__":
    main()
