"""exp3 干净精度快速扫描：对比不同初始化/gain 配置对收敛的影响。

背景：runs/exp3 的 44% 干净精度是旧代码(legacy + gain=1)跑的，loss 卡在 1.88 几乎没收敛。
本脚本用【小子集 + 短 epoch】快速筛选能让网络正常学习的配置，只评估静态精度(K=0)，
不做漂移扫描，因此每臂只需十几分钟。找到最佳配置后再改正式脚本跑完整 80ep。

用法（云端，CUDA）：
    cd /opt/DK/dys
    python -u exp3_clean_acc_scan.py

可调环境变量（不改文件）：
    N_TRAIN=6000   训练子集大小（默认 6000）
    EP=12          每配置训练轮数（默认 12）
    N_TEST=2000    测试子集大小（默认 2000）
    MODES="baseline bnut"   要测的模式（默认两个：base 看收敛，bnut 看本方法）

结果：屏幕表格 + clean_acc_scan.json（把两者贴回来即可）
"""
import os, json, time, argparse
import numpy as np
import torch, torch.nn as nn, torch.optim as optim
from torch.utils.data import DataLoader, Subset

import bnut_exp3_vgg5_cifar10 as E
import torchvision as tv
import torchvision.transforms as T

N_TRAIN = int(os.environ.get("N_TRAIN", "6000"))
EP = int(os.environ.get("EP", "12"))
N_TEST = int(os.environ.get("N_TEST", "2000"))
MODES = os.environ.get("MODES", "baseline bnut").split()

# 候选配置：(名字, init_mode, init_std, input_gain)
CANDIDATES = [
    ("legacy_g1",   "legacy", 1.5, 1.0),   # 旧配置基线，预期 ~44%（短程会更低，作参照）
    ("legacy_g3",   "legacy", 1.5, 3.0),
    ("legacy_g5",   "legacy", 1.5, 5.0),
    ("fanin_std3",  "fanin",  3.0, 1.0),
    ("fanin_std15", "fanin",  1.5, 1.0),   # 当前代码默认，验证是否真的深层静默
]


def layer_rates(model, x):
    """记录各 LIF 层平均发放率 + 末层 logits 标准差（诊断网络是否健康）。"""
    rates = {}
    hooks = []
    for i, lif in enumerate(model.lifs):
        hooks.append(lif.register_forward_hook(
            lambda mod, inp, out, i=i: rates.__setitem__(i, float(out.detach().mean()))))
    with torch.no_grad():
        y = model(x, train=False)
    for h in hooks:
        h.remove()
    return [round(rates.get(i, -1), 4) for i in range(len(model.lifs))], round(float(y.std()), 4)


def run_one(name, init, std, gain, mode, trl, tel, dev, probe_x):
    cfg = E.Config(mode=mode, init_mode=init, init_std=std, input_gain=gain,
                   device="cuda", seed=42, time_steps=20, epochs=EP, batch_size=32,
                   drift_steps=100)
    torch.manual_seed(42)
    model = E.build_model(cfg).to(dev)
    r_init, s_init = layer_rates(model, probe_x)

    opt = optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EP, eta_min=cfg.min_lr)
    crit = nn.CrossEntropyLoss()
    t0 = time.time()
    for ep in range(EP):
        model.train()
        for x, y in trl:
            x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
            opt.zero_grad()
            loss = crit(model(x, train=True), y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            opt.step()
            model.clamp_centers()
        sched.step()
        if (ep + 1) % 4 == 0 or ep == 0:
            # 训练子集上的进度（粗略）
            model.eval(); c = n = 0
            with torch.no_grad():
                for x, y in tel:
                    c += (model(x.to(dev), False).argmax(1) == y.to(dev)).sum().item(); n += y.size(0)
            print(f"    {name:12s} ep{ep+1:2d}: test {c/n*100:5.2f}%  loss {loss.item():.4f}", flush=True)

    model.eval(); c = n = 0
    with torch.no_grad():
        for x, y in tel:
            c += (model(x.to(dev), False).argmax(1) == y.to(dev)).sum().item(); n += y.size(0)
    acc = c / n * 100
    r_end, s_end = layer_rates(model, probe_x)
    dt = time.time() - t0
    print(f"  >> {name:12s} {mode:8s} acc={acc:6.2f}%  {dt:.0f}s  "
          f"rates_init={r_init} rates_end={r_end} logit_std={s_init}->{s_end}", flush=True)
    return {"config": name, "mode": mode, "init_mode": init, "init_std": std,
            "gain": gain, "acc_static": acc, "sec": dt,
            "rates_init": r_init, "rates_end": r_end, "logit_std_init": s_init, "logit_std_end": s_end}


def main():
    dev = torch.device("cuda")
    tf = T.Compose([T.ToTensor()])
    tr = tv.datasets.CIFAR10("data", train=True, download=True, transform=tf)
    te = tv.datasets.CIFAR10("data", train=False, download=True, transform=tf)
    trl = DataLoader(Subset(tr, range(N_TRAIN)), batch_size=32, shuffle=True,
                     num_workers=2, drop_last=True, pin_memory=True)
    tel = DataLoader(Subset(te, range(N_TEST)), batch_size=256, shuffle=False,
                     num_workers=2, pin_memory=True)
    probe_x = torch.rand(6, 3, 32, 32).to(dev)  # 固定探针，比较各配置发放率

    print(f"=== exp3 clean-acc scan | N_TRAIN={N_TRAIN} EP={EP} N_TEST={N_TEST} MODES={MODES} ===", flush=True)
    rows = []
    for mode in MODES:
        for name, init, std, gain in CANDIDATES:
            rows.append(run_one(name, init, std, gain, mode, trl, tel, dev, probe_x))

    print("\n=== 汇总（按 acc_static 排序）===", flush=True)
    print(f"{'config':14s} {'mode':9s} {'acc%':>7s} {'logit_std':>10s}  rates_end")
    for r in sorted(rows, key=lambda d: -d["acc_static"]):
        print(f"{r['config']:14s} {r['mode']:9s} {r['acc_static']:7.2f} {r['logit_std_end']:10.3f}  {r['rates_end']}", flush=True)
    json.dump(rows, open("clean_acc_scan.json", "w"), indent=2)
    print("\n结果已存 clean_acc_scan.json —— 把上面的汇总表贴回来即可。", flush=True)


if __name__ == "__main__":
    main()
