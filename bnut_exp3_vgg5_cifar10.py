
"""BNUT 对照实验（自包含单文件）—— VGG-5 / CIFAR-10 【收敛修复版】。

相对原版的修复（仅修训练收敛，五臂唯一变量=训练前向是否开启有界区间采样，方法不变）：
  [FIX-1] CosineAnnealingLR 的 sched.step() 从【每个 batch】移到【每个 epoch】。
  [FIX-2] 去 BN 默认（use_bn=False，与 exp1/exp2 对齐）；如需旧结构可用 --bn 恢复
          （4×BN2d + 1×BN1d，插在 conv/linear 与 LIF 之间）。
  [FIX-3] 末层默认过 LIF、以 T 步发放率作 logits（readout_mode="spike"，与 exp1/exp2 对齐）；
          --readout current 可回到旧的"膜电流均值"读出。
  [FIX-4] 默认 epochs=Config.epochs=80、time_steps=Config.time_steps=20（与冒烟验证一致）；
          --time-steps 100 可提高低发放率层时间分辨率，但耗时/显存约 5 倍，尚无正式验证。
  [FIX-5] 权重初始化与输入增益的默认值由云端 clean-acc 扫描实测确定（exp3_clean_acc_scan.py，
          12 epoch / 6000 训练 / 2000 测试）：最终采用 legacy 初始化 + input_gain=3.0。
          实测（baseline / bnut 干净精度）：legacy_g3 48.05/38.40、legacy_g5 48.55/36.70、
          fanin_std3 44.90/37.30、legacy_g1 41.85/40.30、fanin_std15 35.00/32.30。
          g3 在 baseline 接近最优（距 g5 仅 0.5pp，噪声范围）的同时 bnut 少掉 1.7pp，为最佳折中；
          fanin 各配置均不优于 legacy，故默认回退 legacy。
          --init-mode fanin / --input-gain 5.0 仍可复现其它配置。
  [注] 去 BN 且未显式传 --input-gain 时自动取 3.0（与实测最优默认一致）；
       run_exp3.sh 显式传 GAIN=3.0，确保五臂口径一致。
覆盖项（不传则回落 Config，行为与不加参数时完全一致）：
  --gaussian-sigma 0.026   覆盖无界高斯臂扰动标准差 σ（等预算对照用）
  --seed 43                覆盖随机种子（多种子重复实验）
  --drift-steps 50         覆盖漂移仿真总步数 K（冒烟与正式实验默认均为 100；50 仅用于调试）
其余(baseline/gaussian/drift-aware/nat/bnut 五臂、漂移仿真、钳位、消融)逻辑保持不变。
"""
import os, sys, json, time, argparse
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import CosineAnnealingLR
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

from dataclasses import dataclass
@dataclass
class Config:
    # --- SNN 神经元(LIF + 替代梯度) ---
    time_steps: int = 20        # 默认 T=20（冒烟已验证：baseline/gaussian/bnut 三臂 dAcc 9.86/8.44/5.54）
                                  # --time-steps 100 可提高低发放率层分辨率，但耗时/显存约 5 倍，尚未正式验证
    v_threshold: float = 1.0
    v_reset: float = 0.0
    tau: float = 2.0
    surrogate_beta: float = 2.0
    # --- 忆阻电导模型 ---
    g_min: float = 0.1; g_max: float = 1.0
    sign_pair: bool = True
    # --- BNUT 区间采样 ---
    eta: float = 0.1
    mode: str = "bnut"
    gaussian_sigma: float = 0.026
    pool_mode: str = "max"        # max=2x2 最大池化（默认；脉冲上等价 2x2 的 OR，保留稀疏发放）| avg=均值池化（旧行为）
    use_bn: bool = False          # False=去掉全部 BN（与 exp1/exp2 默认一致）；True=旧结构（4×BN2d + 1×BN1d）
    readout_mode: str = "spike"   # [方案B] spike=末层过 LIF 取发放率（与 exp1/exp2 对齐）| current=末层膜电流（旧行为）
    input_gain: float = 3.0       # 首层输入增益。云端扫描实测：g3 baseline 48.05/bnut 38.40，为最佳折中（g5 48.55/36.70）
    # --- 权重初始化（[FIX-5] 云端扫描实测 legacy 全面优于 fanin，默认回退 legacy）---
    init_mode: str = "legacy"     # legacy=旧行为 U[mid±0.25]，std(W)=0.204 常数（默认，实测最优）
                                  # fanin=逐层按 fan-in 标定 std(W)=init_std/sqrt(fan_in*r)（实测 baseline/bnut 均更低）
    init_std: float = 1.5         # fanin 模式的目标初始电流标准差（legacy 模式下不生效）
    init_rate_assume: float = 0.5 # fanin 标定时假定的上一层发放率（2x2 max 池化后约 0.5）
    # --- 横向对比新增臂（NAT / 漂移感知正则化）参数 ---
    nat_gamma: float = 0.0           # [已废弃] NAT 现用 nat_nu(共模标称幂律指数)标定；本字段保留但不再被读取
    nat_kmax: int = 0                # NAT/漂移正则采样随机漂移步上限 d~U{0..K}；<=0 时复用 drift_steps（K）
    drift_reg_lambda: float = 0.3    # 漂移感知正则化中'漂移扰动一致性'正则项权重 λ
    # --- 漂移仿真 ---
    drift_nu: float = 0.05        # 幂律漂移指数(共模标称); PCM/RRAM文献区间[0.01,0.10], 上段加速退化便于有限步观测
    drift_rho: float = 0.6        # 漂移指数器件间散布 nu_i~U[nu(1-rho),nu(1+rho)]; 跨全部漂移步固定; 0=退回共模(部署侧真实阵列统计)
    drift_t0: float = 1.0         # 时间基准, t_k=(k+1)*t0; 仅横轴物理时间标注, 不参与烈度调节
    nat_nu: float = 0.0           # NAT/漂移正则训练标称漂移指数(共模, 不含散布); <=0 时复用 drift_nu
    drift_steps: int = 100        # K=100，与冒烟已验证配置一致（t_K=(K+1)*t0）；更长漂移可 CLI 覆盖
    eval_repeats: int = 1
    # --- 训练 ---
    dataset: str = "cifar10"
    model: str = "vgg5"
    epochs: int = 80              # [FIX-4] argparse 默认与此对齐(原 30/50 不一致)
    batch_size: int = 32          # [方案B] T=100 时 128 必 OOM（L0 激活 ≈3.4GB）；32 约 0.84GB
    lr: float = 1e-3
    min_lr: float = 1e-5
    weight_decay: float = 1e-4
    grad_clip: float = 2.0
    # --- 运行 ---
    num_workers: int = 4; seed: int = 42; device: str = "cuda"; output_dir: str = "runs"
    def conductance_range(self): return self.g_max - self.g_min
    def interval_L(self): return self.eta * self.conductance_range()
    def half_width(self): return self.interval_L()/2.0
    def center_bounds(self):
        L = self.interval_L(); return self.g_min+L/2.0, self.g_max-L/2.0

def heaviside(x): return (x >= 0).float()
class _SurrogateSigmoid(torch.autograd.Function):
    @staticmethod
    def forward(ctx, v, v_threshold, beta):
        ctx.save_for_backward(v); ctx.v_threshold=v_threshold; ctx.beta=beta
        return (v >= v_threshold).float()
    @staticmethod
    def backward(ctx, dL_dS):
        v, = ctx.saved_tensors
        s = torch.sigmoid(ctx.beta*(v-ctx.v_threshold))
        return dL_dS*(ctx.beta*s*(1.0-s)), None, None
def surrogate_sigmoid(v, v_threshold, beta): return _SurrogateSigmoid.apply(v, v_threshold, beta)

class LIFNode(nn.Module):
    def __init__(self, tau=2.0, v_threshold=1.0, v_reset=0.0, beta=2.0):
        super().__init__()
        self.tau=tau; self.v_threshold=v_threshold; self.v_reset=v_reset; self.beta=beta
        self.v=0.0; self.spike=0.0
    def reset_state(self): self.v=0.0; self.spike=0.0
    def forward_single(self, x):
        v=self.v
        if isinstance(v, float): v=torch.zeros_like(x)+self.v_reset
        v=v+(-v+x)/self.tau
        spike = surrogate_sigmoid(v,self.v_threshold,self.beta) if self.training else heaviside(v-self.v_threshold)
        v=v*(1.0-spike)+self.v_reset*spike
        self.v=v; self.spike=spike; return spike
    def forward(self, x):
        self.reset_state(); T=x.shape[0]; outs=[]
        for t in range(T): outs.append(self.forward_single(x[t]))
        return torch.stack(outs, dim=0)

class MemParameter(nn.Module):
    LEGACY_W_STD = 0.25/np.sqrt(3.0)*np.sqrt(2.0)   # 旧初始化 U[mid±0.25] 下 std(c±-c∓)=0.2041，作为扰动强度基准
    def __init__(self, shape, cfg, init_scale=0.5, fan_in=None):
        super().__init__()
        self.cfg=cfg; self.sign_pair=cfg.sign_pair; self.g_min=cfg.g_min; self.g_max=cfg.g_max
        self.L=cfg.interval_L(); self.c_low,self.c_high=cfg.center_bounds()
        # [FIX-5] 逐层权重尺度：fanin 模式按 1/sqrt(fan_in) 标定，legacy 模式与 fan-in 无关（旧行为）
        self.fan_in = int(fan_in) if fan_in else max(int(np.prod(shape[1:])), 1)
        if getattr(cfg,"init_mode","legacy")=="fanin":
            self.w_std = float(cfg.init_std)/np.sqrt(self.fan_in*float(cfg.init_rate_assume))
        else:
            self.w_std = init_scale*0.5/np.sqrt(3.0)*np.sqrt(2.0)
        # 扰动强度按层等比缩放：δ、σ 都乘 s_l=std(W_l)/0.2041。
        # legacy 初始化下 s_l=1（exp1/exp2 行为逐位不变）；fanin 下各层 |W| 相差一个量级，
        # 若仍用绝对区间，FC 层会被 ±δ 噪声完全淹没（δ≫|W|）。
        self.perturb_scale = self.w_std/self.LEGACY_W_STD
        self.delta = cfg.half_width()*self.perturb_scale
        self.sigma = cfg.gaussian_sigma*self.perturb_scale
        mid = 0.5*(self.c_low+self.c_high) if cfg.mode=="bnut" else 0.5*(cfg.g_min+cfg.g_max)
        lo = self.c_low if (cfg.mode=="bnut" and self.L>0) else cfg.g_min
        hi = self.c_high if (cfg.mode=="bnut" and self.L>0) else cfg.g_max
        # U[mid±h] 使 std(c±-c∓)=w_std：std(c)=h/√3, std(W)=√2·h/√3 ⇒ h=w_std·√(3/2)
        h = min(self.w_std*np.sqrt(1.5), mid-lo-1e-3, hi-mid-1e-3)   # 防止初始化越出可行区间在边界堆积
        if self.sign_pair:
            self.c_pos=nn.Parameter(torch.empty(*shape).uniform_(mid-h, mid+h).clamp_(lo,hi))
            self.c_neg=nn.Parameter(torch.empty(*shape).uniform_(mid-h, mid+h).clamp_(lo,hi))
        else:
            self.c_pos=nn.Parameter(torch.empty(*shape).uniform_(cfg.g_min, cfg.g_max)); self.c_neg=None
        self.perturb_now=False   # 漂移感知正则化：第二路前向是否走漂移扰动权重
        self._d2d_cache={}       # 部署侧逐器件 nu_i 散布缓存(可复现)
        MemParameter._uid_counter=getattr(MemParameter,"_uid_counter",0)+1
        self._uid=MemParameter._uid_counter
    def _one_conductance(self, c, train, cm_factor=None):
        mode=self.cfg.mode
        if cm_factor is not None:
            return (c*cm_factor).clamp(self.g_min, self.g_max)   # NAT/漂移正则第二路：共模标称幂律(整次前向共享单一标量, 不含器件散布)
        if train and mode=="bnut" and self.L>0:
            eps=(torch.rand_like(c)*2-1)*self.delta
            return (c+eps).clamp(self.g_min, self.g_max)
        if train and mode=="gaussian":
            return (c+torch.randn_like(c)*self.sigma).clamp(self.g_min, self.g_max)
        return c
    def _cm_drift_factor(self, train):
        """NAT/漂移感知正则化：按【共模标称幂律曲线】采样漂移步 d~U{0..K} 后得共模衰减标量 f=(d+1)^(-ν_nom)。
        ν_nom 为 NAT 标定到的"单条代表曲线"(共模、不含器件间散布 ν_i 离散)，是这类方法在其范式内
        能力所及的诚实最优设定——模型族(幂律)与部署一致，公平；其内在短板=一条标称曲线无法覆盖器件级散布。
        关键修正：整次前向只抽【一个标量 d】，对同一权重 W=g+-g- 的正负两半施加同一衰减 => 纯共模整体缩放
        （正是"单条标定曲线"所代表的物理），训练里【不含器件间散布】；散布(逐器件 ν_i、pos/neg 发散)是部署侧
        才暴露、该方法无法外推的短板。旧版"每个元素/每侧独立采 d"等于把散布当增广喂给 NAT，是 drift-aware
        训练期偷学散布、静态精度反常被抬高的根因，已在此移除。"""
        nu = self.cfg.nat_nu if getattr(self.cfg,'nat_nu',0.0) > 0 else self.cfg.drift_nu
        K = self.cfg.nat_kmax if self.cfg.nat_kmax > 0 else self.cfg.drift_steps
        if (not train) or K <= 0:
            return None
        d = float(torch.randint(0, K+1, (1,), device=self.c_pos.device).item())
        return (d + 1.0) ** (-nu)
    def effective_weight(self, train):
        cm=None
        if self.cfg.mode=="nat" or (self.cfg.mode=="drift-aware" and getattr(self,"perturb_now",False)):
            cm=self._cm_drift_factor(train)   # 整次前向共享一个共模标量 => pos/neg 同衰减, 纯共模、无散布
        gp=self._one_conductance(self.c_pos, train, cm)
        if self.sign_pair:
            gn=self._one_conductance(self.c_neg, train, cm); return gp-gn
        return gp-0.5*(self.g_min+self.g_max)
    @torch.no_grad()
    def clamp_centers(self):
        self.c_pos.clamp_(self.g_min, self.g_max)
        if self.c_neg is not None: self.c_neg.clamp_(self.g_min, self.g_max)
        if self.cfg.mode=="bnut" and self.L>0:
            self.c_pos.clamp_(self.c_low, self.c_high)
            if self.c_neg is not None: self.c_neg.clamp_(self.c_low, self.c_high)
    @staticmethod
    def apply_drift(g0, nu, k, g_min, g_max):
        # 部署漂移：幂律弛豫 g(k)=g0·(k+1)^(-nu)。nu 可为逐器件张量(含散布)→跨器件发散。
        return (g0 * (float(k) + 1.0) ** (-nu)).clamp(g_min, g_max)
    def _nu_field(self, tensor, off):
        """逐器件漂移指数 nu_i = nu·(1 + rho·u), u~U[-1,1], 跨所有漂移步固定、按层+器件缓存(可复现)。
        rho=0 退回共模。off=0/1 区分 pos/neg 两个独立器件。这是【部署侧真实阵列统计】：
        NAT/漂移正则训练时只见过共模标称 nu, 部署暴露 nu_i 散布→这类标定曲线方法无法外推。"""
        key = ("nu", tuple(tensor.shape), off)
        if key not in self._d2d_cache:
            gen = torch.Generator(device=tensor.device)
            gen.manual_seed(self.cfg.seed + self._uid * 2 + 100 + off)
            u = torch.rand(tuple(tensor.shape), generator=gen, device=tensor.device) * 2 - 1
            rho = getattr(self.cfg, "drift_rho", 0.0)
            self._d2d_cache[key] = self.cfg.drift_nu * (1.0 + rho * u)
        return self._d2d_cache[key]
    def drifted_weight(self, k):
        nu_p = self._nu_field(self.c_pos.data, 0)   # 逐器件 nu_i(含散布)
        gp = MemParameter.apply_drift(self.c_pos.data, nu_p, k, self.g_min, self.g_max)
        if self.sign_pair:
            nu_n = self._nu_field(self.c_neg.data, 1)
            gn = MemParameter.apply_drift(self.c_neg.data, nu_n, k, self.g_min, self.g_max)
            return gp - gn
        return gp - 0.5 * (self.g_min + self.g_max)

class _MemLayerBase(nn.Module):
    def __init__(self): super().__init__(); self.mem=None
    def clamp_centers(self):
        if self.mem is not None: self.mem.clamp_centers()
    def _weights(self, train): return self.mem.effective_weight(train)
    def _drift_weights(self, k): return self.mem.drifted_weight(k)

class MemLinear(_MemLayerBase):
    def __init__(self, in_f, out_f, cfg, bias=True):
        super().__init__(); self.mem=MemParameter((out_f, in_f), cfg, fan_in=in_f)
        self.bias=nn.Parameter(torch.zeros(out_f)) if bias else None
    def forward(self, spikes, train):
        out=torch.matmul(spikes, self._weights(train).t())
        return out+self.bias if self.bias is not None else out
    def forward_drift(self, spikes, k):
        out=torch.matmul(spikes, self._drift_weights(k).t())
        return out+self.bias if self.bias is not None else out

class MemConv2d(_MemLayerBase):
    def __init__(self, in_c, out_c, k, cfg, stride=1, padding=0, bias=True):
        super().__init__(); self.k=k; self.stride=stride; self.padding=padding
        self.mem=MemParameter((out_c, in_c, k, k), cfg, fan_in=in_c*k*k)
        self.bias=nn.Parameter(torch.zeros(out_c)) if bias else None
    def _conv(self, spikes, w):
        T,B=spikes.shape[0],spikes.shape[1]; x=spikes.reshape(T*B,*spikes.shape[2:])
        o=F.conv2d(x, w, self.bias, stride=self.stride, padding=self.padding)
        return o.reshape(T,B,*o.shape[1:])
    def forward(self, spikes, train): return self._conv(spikes, self._weights(train))
    def forward_drift(self, spikes, k): return self._conv(spikes, self._drift_weights(k))

def _make_lif(cfg): return LIFNode(cfg.tau, cfg.v_threshold, cfg.v_reset, cfg.surrogate_beta)
def _pool2d(x, mode="max"):
    """池化。mode="max"=2x2 最大池化（脉冲张量上等价 2x2 的 OR，不稀释稀疏发放）；
    mode="avg"=2x2 均值池化（旧行为，等价把 4 个位置的发放率取平均，会把单点脉冲摊薄 4 倍）。
    x 可能是 [T,B,...]（时间维需折进 batch）或 [N,...]。"""
    fn = F.avg_pool2d if mode=="avg" else F.max_pool2d
    if x.dim()==5:
        T,B=x.shape[0],x.shape[1]; o=fn(x.reshape(T*B,*x.shape[2:]),2); return o.reshape(T,B,*o.shape[1:])
    return fn(x,2)

class _SpikingNet(nn.Module):
    def __init__(self, cfg, num_classes=10):
        super().__init__(); self.cfg=cfg; self.T=cfg.time_steps; self.num_classes=num_classes
    def _inject(self, x): return (x*getattr(self.cfg,"input_gain",1.0)).unsqueeze(0).repeat(self.T,*[1]*x.dim())
    def _flatten(self, cur):
        T,B=cur.shape[0],cur.shape[1]; return cur.reshape(T,B,-1)
    def readout(self, fs): return fs.mean(dim=0)
    def forward(self, x, train=True): return self.readout(self._stack(x, train))
    @torch.no_grad()
    def eval_drift(self, x, k): return self.readout(self._stack(x, train=False, drift_k=k))
    def set_perturb(self, flag):
        """统一开关所有 MemParameter 的扰动标志（供漂移感知正则化的第二路前向使用）。"""
        for layer in self.mem_layers:
            if getattr(layer,"mem",None) is not None: layer.mem.perturb_now=flag
    def forward_perturb(self, x):
        """漂移感知正则化第二路前向：复用各网络 _stack，仅让 MemParameter 走漂移扰动权重。"""
        self.set_perturb(True)
        try:
            out=self.readout(self._stack(x, True))
        finally:
            self.set_perturb(False)
        return out
    def clamp_centers(self):
        for layer in self.mem_layers: layer.clamp_centers()

class Net(_SpikingNet):
    def __init__(self, cfg, num_classes=10):
        super().__init__(cfg, num_classes)
        self.mem_layers=nn.ModuleList([
            MemConv2d(3,64,3,cfg,padding=1),
            MemConv2d(64,128,3,cfg,padding=1),
            MemConv2d(128,256,3,cfg,padding=1),
            MemConv2d(256,256,3,cfg,padding=1),
            MemLinear(256*4*4,256,cfg),
            MemLinear(256,num_classes,cfg)])
        self.lifs=nn.ModuleList([_make_lif(cfg) for _ in range(6)])
        # [FIX-2] 对每个【含 LIF】层(前 5 层)的电流做 BN；最后一层分类层不加 BN（否则把 logits 标准化，抹平判别性）
        # use_bn=False 时根本不建 BN 模块——参数表里不出现 affine 参数与 running stats。
        self.bns=nn.ModuleList([
            nn.BatchNorm2d(64), nn.BatchNorm2d(128), nn.BatchNorm2d(256), nn.BatchNorm2d(256),
            nn.BatchNorm1d(256)]) if cfg.use_bn else None
    def _bn(self, bn, cur):
        # cur: [T,B,...] -> BN 需把时间维 T 折进 batch 维；统一用 * 解包成扁平 int 元组
        T=cur.shape[0]; B=cur.shape[1]
        z=cur.reshape((T*B, *cur.shape[2:])); z=bn(z); return z.reshape((T,B, *z.shape[1:]))
    def _stack(self, x, train, drift_k=None):
        cur=self._inject(x); L=len(self.mem_layers)
        spike_out=(self.cfg.readout_mode=="spike")
        for i,(layer,lif) in enumerate(zip(self.mem_layers,self.lifs)):
            cur = layer.forward(cur,train) if drift_k is None else layer.forward_drift(cur,drift_k)
            if i == L-1:
                # readout_mode="current"：旧行为，返回分类层膜输入电流 [T,B,10]
                # readout_mode="spike"  ：与 exp1/exp2 一致，末层过 LIF 后返回发放 [T,B,10]，外层 readout 对 T 取均值=发放率
                return lif(cur) if spike_out else cur
            if self.bns is not None:                       # use_bn=True 才做 BN；默认 False 完全跳过
                cur = self._bn(self.bns[i], cur)           # 仅前5层做 BN（i=L-1 已在上面 return）
            cur=lif(cur)
            if i in (0,1,2): cur=_pool2d(cur, self.cfg.pool_mode)
            if i==3: cur=self._flatten(cur)
        return cur
def build_model(cfg): return Net(cfg)

import torchvision as tv
import torchvision.transforms as T
def get_dataloaders(cfg):
    if cfg.dataset=="mnist":
        tf=T.Compose([T.ToTensor()])
        tr=tv.datasets.MNIST("data", train=True, download=True, transform=tf)
        te=tv.datasets.MNIST("data", train=False, download=True, transform=tf)
    else:
        tr_tf=T.Compose([T.RandomCrop(32,padding=4), T.RandomHorizontalFlip(), T.ToTensor()])
        te_tf=T.Compose([T.ToTensor()])
        tr=tv.datasets.CIFAR10("data", train=True, download=True, transform=tr_tf)
        te=tv.datasets.CIFAR10("data", train=False, download=True, transform=te_tf)
    trl=DataLoader(tr,batch_size=cfg.batch_size,shuffle=True,num_workers=cfg.num_workers,drop_last=True,pin_memory=True)
    tel=DataLoader(te,batch_size=256,shuffle=False,num_workers=cfg.num_workers,pin_memory=True)
    return trl,tel

def train_one(cfg, train_loader, test_loader, verbose=True):
    device=torch.device(cfg.device if torch.cuda.is_available() else "cpu")
    torch.manual_seed(cfg.seed)
    model=build_model(cfg).to(device)
    opt=optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched=CosineAnnealingLR(opt, T_max=cfg.epochs, eta_min=cfg.min_lr)
    crit=nn.CrossEntropyLoss()
    for epoch in range(cfg.epochs):
        model.train(); rl=ra=n=0.0
        for x,y in train_loader:
            x,y=x.to(device,non_blocking=True),y.to(device,non_blocking=True)
            opt.zero_grad(); logits=model(x,train=True); loss=crit(logits,y)
            if cfg.mode=="drift-aware":                   # 漂移感知正则化：再加一路漂移扰动前向的 CE 作为平坦性正则
                logits_p=model.forward_perturb(x); loss=loss+cfg.drift_reg_lambda*crit(logits_p,y)
            loss.backward()
            if cfg.grad_clip>0: nn.utils.clip_grad_norm_(model.parameters(),cfg.grad_clip)
            opt.step(); model.clamp_centers()              # [FIX-1] sched.step() 已移出此处
            with torch.no_grad():
                rl+=loss.item()*x.size(0); ra+=(logits.argmax(1)==y).float().sum().item(); n+=x.size(0)
        sched.step()                                       # [FIX-1] 每个 epoch 步进一次
        if verbose and ((epoch+1)%5==0 or epoch==0):
            print(f"[{cfg.mode} {cfg.model}/{cfg.dataset}] ep{epoch+1:3d}/{cfg.epochs} loss {rl/n:.4f} acc {ra/n*100:.2f}% lr {sched.get_last_lr()[0]:.2e}",flush=True)
    return model

@torch.no_grad()
def _acc_single(model, test_loader, device, k):
    model.eval(); c=0; t=0
    for x,y in test_loader:
        x,y=x.to(device),y.to(device)
        c+=(model.eval_drift(x,k).argmax(1)==y).sum().item(); t+=y.size(0)
    return c/t*100.0

@torch.no_grad()
def _acc_at_k(model, test_loader, device, k, repeats=1):
    if repeats<=1:
        torch.manual_seed(model.cfg.seed*1000+k)
        return _acc_single(model,test_loader,device,k)
    return float(np.mean([_acc_single(model,test_loader,device,k) for _ in range(repeats)]))

@torch.no_grad()
def drift_sweep(model, test_loader, cfg):
    device=torch.device(cfg.device if torch.cuda.is_available() else "cpu")
    accs=[_acc_at_k(model,test_loader,device,k,cfg.eval_repeats) for k in range(cfg.drift_steps+1)]
    return {"acc_by_step":accs,"acc_static":accs[0],"acc_drift_K":accs[cfg.drift_steps],
            "delta_acc":accs[0]-accs[cfg.drift_steps]}

def dataclass_asdict(c):
    import dataclasses; return dataclasses.asdict(c)

MODES=["baseline","gaussian","drift-aware","nat","bnut"]
def run_arm(cfg, out):
    trl,tel=get_dataloaders(cfg)
    t0=time.time(); model=train_one(cfg,trl,tel); tt=time.time()-t0
    res=drift_sweep(model,tel,cfg); res["train_time_s"]=tt; res["cfg"]=dataclass_asdict(cfg)
    return res

def weight_noise_std(cfg):
    """有效权重 W=g+-g- 的噪声标准差（论文『等有效扰动强度』口径）。
    bnut : 单侧 U[-Δ,Δ], Δ=eta*G/2 -> std(W)=eta*G/sqrt(6)
    gaussian: 单侧 N(0,σ²)        -> std(W)=sqrt(2)*σ
    两者相等时 σ = eta*G/sqrt(12)：G=0.9 时 eta=0.15 <-> σ=0.039。"""
    import math
    G=cfg.conductance_range()
    if cfg.mode=="bnut":  return cfg.eta*G/math.sqrt(6.0)
    if cfg.mode=="gaussian": return math.sqrt(2.0)*cfg.gaussian_sigma
    return 0.0

def _tag(cfg):
    """结果文件名标签：覆盖 σ/seed/K 时追加区分，避免不同配置互相覆盖。"""
    p=[f"eta{cfg.eta}"]
    p.append("bn" if getattr(cfg,"use_bn",True) else "nobn")
    p.append(f"{getattr(cfg,'pool_mode','avg')}pool")
    p.append(f"T{cfg.time_steps}")
    p.append(getattr(cfg,"readout_mode","current"))
    if getattr(cfg,"input_gain",1.0)!=1.0: p.append(f"g{cfg.input_gain}")
    if getattr(cfg,"init_mode","legacy")!="legacy": p.append(f"init{cfg.init_mode}{cfg.init_std}")
    if cfg.mode=="gaussian": p.append(f"sig{cfg.gaussian_sigma}")
    if cfg.seed!=Config.seed: p.append(f"seed{cfg.seed}")
    if cfg.drift_steps!=Config.drift_steps: p.append(f"K{cfg.drift_steps}")
    if cfg.epochs!=Config.epochs: p.append(f"ep{cfg.epochs}")
    return "_".join(p)

def _apply_overrides(cfg, a, with_sigma=True):
    """把命令行覆盖项写回 cfg；None 表示未指定，保持 Config 原值。"""
    if with_sigma and a.sigma   is not None: cfg.gaussian_sigma=float(a.sigma)
    if a.seed                   is not None: cfg.seed=int(a.seed)
    if a.K                      is not None: cfg.drift_steps=int(a.K)
    if getattr(a,"pool",None)   is not None: cfg.pool_mode=str(a.pool)
    if getattr(a,"use_bn",None) is not None: cfg.use_bn=bool(a.use_bn)
    if getattr(a,"gain",None)   is not None: cfg.input_gain=float(a.gain)
    if getattr(a,"readout",None) is not None: cfg.readout_mode=str(a.readout)
    if getattr(a,"batch",None) is not None: cfg.batch_size=int(a.batch)
    if getattr(a,"Tsteps",None) is not None: cfg.time_steps=int(a.Tsteps)
    if getattr(a,"init_mode",None) is not None: cfg.init_mode=str(a.init_mode)
    if getattr(a,"init_std",None) is not None: cfg.init_std=float(a.init_std)
    if getattr(a,"gain",None) is None and not cfg.use_bn and cfg.init_mode=="legacy":
        # 去 BN 后没有归一化吸收输入幅度：首层 conv 只有 27 个抽头，raw[0,1] 像素电流偏低，
        # 自动抬到 3.0（云端扫描最优折中，与 Config.input_gain 默认值一致）
        cfg.input_gain=3.0
        print("[struct] use_bn=False 且未显式指定 --input-gain：自动取 input_gain=3.0，"
              "避免首层电流低于阈值（如需其它值请显式传 --input-gain）",flush=True)
    return cfg

def main():
    ap=argparse.ArgumentParser(description="VGG-5 / CIFAR-10 三臂对照复现（收敛修复版）")
    ap.add_argument("--epochs",type=int,default=Config.epochs)   # [FIX-4] 与 Config.epochs 真正对齐（原来硬写 100）
    ap.add_argument("--device",default="cuda")
    ap.add_argument("--out",default="runs/vgg5")
    ap.add_argument("--only",nargs="*",default=MODES,choices=MODES)
    ap.add_argument("--eta",type=float,default=0.1)
    ap.add_argument("--ablation",nargs="*",type=float,default=None,
                    help="额外做 eta 消融（如 --ablation 0 0.05 0.1 0.15 0.2 0.3）")
    ap.add_argument("--drift-reg-lambda",dest="drl",type=float,default=Config.drift_reg_lambda,
                    help="漂移感知正则化正则项权重 λ（默认取 Config.drift_reg_lambda=0.3；设 0 即纯 baseline 训练，用于验证正则项是否生效）")
    ap.add_argument("--gaussian-sigma",dest="sigma",type=float,default=None,
                    help="覆盖 Config.gaussian_sigma（无界高斯臂 σ，默认 %.4f）。等预算对照：σ=eta*G/sqrt(12)，G=0.9 时 eta=0.15<->σ=0.039"%Config.gaussian_sigma)
    ap.add_argument("--seed",type=int,default=None,
                    help="覆盖 Config.seed（默认 %d）。多种子重复实验用，如 --seed 43/44"%Config.seed)
    ap.add_argument("--drift-steps","--drift_steps",dest="K",type=int,default=None,
                    help="覆盖 Config.drift_steps（默认 K=%d，与冒烟一致）；更短仅用于调试"%Config.drift_steps)
    ap.add_argument("--pool",choices=["max","avg"],default=None,
                    help="2x2 池化方式：max=最大池化（默认）| avg=均值池化（旧行为）")
    ap.add_argument("--bn",dest="use_bn",action="store_true",default=None,
                    help="恢复 BN 层（旧结构：4×BN2d + 1×BN1d）。默认去 BN")
    ap.add_argument("--no-bn",dest="use_bn",action="store_false",default=None,
                    help="去掉全部 BN（默认行为）")
    ap.add_argument("--input-gain",dest="gain",type=float,default=None,
                    help="首层输入增益；去 BN 且未指定时自动取 5.0")
    ap.add_argument("--readout",choices=["spike","current"],default=None,
                    help="末层读出：spike=过 LIF 取发放率（默认，与 exp1/exp2 对齐）| current=末层膜电流（旧行为）")
    ap.add_argument("--batch-size","--batch_size",dest="batch",type=int,default=None,
                    help="覆盖 Config.batch_size（默认 %d）。T=100 时显存约涨 5 倍，128 会 OOM，建议 32~64"%Config.batch_size)
    ap.add_argument("--time-steps","--time_steps",dest="Tsteps",type=int,default=None,
                    help="覆盖 Config.time_steps（默认 %d）。T 越大低发放率层的时间分辨率越高，显存与耗时约线性增长"%Config.time_steps)
    ap.add_argument("--init-mode","--init_mode",dest="init_mode",choices=["fanin","legacy"],default=None,
                    help="权重初始化：fanin=逐层按 fan-in 标定 std(W)（默认，修复深层电流爆炸）| legacy=旧的固定 U[0.30,0.80]")
    ap.add_argument("--init-std","--init_std",dest="init_std",type=float,default=None,
                    help="fanin 模式的目标初始电流标准差（以 V_th=1 为单位，默认 %.2f）。值越大各层发放率越高"%Config.init_std)
    a=ap.parse_args(); os.makedirs(a.out,exist_ok=True)
    results={}; fig,ax=plt.subplots(figsize=(6.2,4.2))
    for mode in a.only:
        cfg=Config(model="vgg5",dataset="cifar10",mode=mode,device=a.device,epochs=a.epochs,
                   eta=(a.eta if mode=="bnut" else 0.0),
                   drift_reg_lambda=a.drl)
        _apply_overrides(cfg,a)
        print("="*60,f"\n>>> ARM mode={mode} eta={cfg.eta} sigma={cfg.gaussian_sigma} "
              f"std(W)={weight_noise_std(cfg):.4f}(逐层按 s_l 缩放) K={cfg.drift_steps} seed={cfg.seed} epochs={cfg.epochs} "
              f"bn={cfg.use_bn} gain={cfg.input_gain} pool={cfg.pool_mode} T={cfg.time_steps} readout={cfg.readout_mode} "
              f"init={cfg.init_mode}(std={cfg.init_std})\n"+"="*60,flush=True)
        res=run_arm(cfg,a.out); results[mode]=res
        ax.plot(range(cfg.drift_steps+1),res["acc_by_step"],marker="o",label=f"{mode} (dAcc={res['delta_acc']:.2f})")
        print(f"<<< {mode}: static={res['acc_static']:.2f}% driftK={res['acc_drift_K']:.2f}% dAcc={res['delta_acc']:.2f}% train={res['train_time_s']:.0f}s\n",flush=True)
        json.dump(res,open(os.path.join(a.out,f"{mode}_{_tag(cfg)}.json"),"w"),indent=2)
    ax.set_title("VGG-5 / CIFAR-10  Accuracy vs Drift Step"); ax.set_xlabel("drift step k")
    ax.set_ylabel("Top-1 accuracy (%)"); ax.grid(alpha=.3); ax.legend(); fig.tight_layout()
    fig.savefig(os.path.join(a.out,"comparison.png"),dpi=140)
    if a.ablation:
        afig,ax2=plt.subplots(figsize=(6.2,4.2)); abl={}
        for eta in a.ablation:
            cfg=Config(model="vgg5",dataset="cifar10",mode=("bnut" if eta>0 else "baseline"),
                       eta=eta,device=a.device,epochs=a.epochs)
            _apply_overrides(cfg,a,with_sigma=False)
            res=run_arm(cfg,a.out); abl[eta]=res
            ax2.plot(range(cfg.drift_steps+1),res["acc_by_step"],marker=".",label=f"eta={eta} dAcc={res['delta_acc']:.2f}")
            print(f"[ablation] eta={eta}: static={res['acc_static']:.2f}% dAcc={res['delta_acc']:.2f}%",flush=True)
        ax2.set_title("eta ablation (VGG-5 / CIFAR-10)"); ax2.set_xlabel("drift step k"); ax2.set_ylabel("Top-1 accuracy (%)")
        ax2.grid(alpha=.3); ax2.legend(); afig.tight_layout(); afig.savefig(os.path.join(a.out,"ablation.png"),dpi=140)
        results["ablation"]=abl
    json.dump(results,open(os.path.join(a.out,"results.json"),"w"),indent=2)
    print("全部结果与图已保存到:",a.out)

if __name__=="__main__":
    main()