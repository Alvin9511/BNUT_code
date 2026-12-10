
"""BNUT 对照实验（自包含单文件）。
论文《权重区间化：基于忆阻脉冲神经网络的抗电导漂移方案》配套复现代码。
本文件对应一组对照实验：FC-SNN / MNIST。
内含三种训练模式，唯一变量是训练前向是否开启器件粒度有界区间采样：
  baseline : 单点电导 W_eff=c(g)，不采样  —— 漂移下会退化
  gaussian : 无界对称加性高斯噪声鲁棒训练（相关工作对照靶子）
  bnut  : 有界区间均匀采样 g~U[c-L/2,c+L/2]（核心方法）
可直接运行： python bnut_exp1_fc_snn_mnist.py  （跑三臂对照并出图/存JSON）
可选： python bnut_exp1_fc_snn_mnist.py --epochs 10 --device cuda
覆盖项（不传则回落 Config，行为与不加参数时完全一致）：
  --gaussian-sigma 0.026   覆盖无界高斯臂扰动标准差 σ（等预算对照用）
  --seed 43                覆盖随机种子（多种子重复实验）
  --drift-steps 50         覆盖漂移仿真总步数 K（冒烟测试用；正式实验保持 500）
"""
import os, sys, json, time, argparse
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import CosineAnnealingLR
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ============================================================ 配置
from dataclasses import dataclass
@dataclass
class Config:
    # --- SNN 神经元(LIF + 替代梯度) ---
    time_steps: int = 12          # 论文T=20；12步足够且快约40%，设20对齐论文
    v_threshold: float = 1.0
    v_reset: float = 0.0          # 硬复位
    tau: float = 2.0              # 论文tau=20几乎无泄漏；tau~2泄漏更真实、梯度更稳
    surrogate_beta: float = 2.0   # 论文beta=10；beta~2(snntorch常用)深层更不易梯度消失
    # --- 忆阻电导模型 ---
    g_min: float = 0.1; g_max: float = 1.0
    sign_pair: bool = True        # W=g+ - g-（正负电导对，交叉阵列标准）；论文简写W_eff=g，纯单正电导无法训练分类器
    # --- BNUT 区间采样 ---
    eta: float = 0.1             # FC-SNN 无归一化层、共模单向衰减裸露, eta 取 0.18 让采样半宽盖住器件间散布
    mode: str = "bnut"         # baseline | bnut | gaussian
    gaussian_sigma: float = 0.026  # 仅 gaussian 模式使用
    # --- 横向对比新增臂（NAT / 漂移感知正则化）参数 ---
    nat_gamma: float = 0.0           # [已废弃] NAT 现用 nat_nu(共模标称幂律指数)标定；本字段保留但不再被读取
    nat_kmax: int = 0                # NAT/漂移正则采样随机漂移步上限 d~U{0..K}；<=0 时复用 drift_steps（K）
    drift_reg_lambda: float = 0.3    # 漂移感知正则化中'漂移扰动一致性'正则项权重 λ
    # --- 漂移仿真 ---
    drift_nu: float = 0.05        # 幂律漂移指数(共模标称); PCM/RRAM文献区间[0.01,0.10], 上段加速退化便于有限步观测
    drift_rho: float = 0.6        # 漂移指数器件间散布 nu_i~U[nu(1-rho),nu(1+rho)]; 跨全部漂移步固定; 0=退回共模(部署侧真实阵列统计)
    drift_t0: float = 1.0         # 时间基准, t_k=(k+1)*t0; 仅横轴物理时间标注, 不参与烈度调节
    nat_nu: float = 0.0           # NAT/漂移正则训练标称漂移指数(共模, 不含散布); <=0 时复用 drift_nu
    drift_steps: int = 500        # K, t_K=(K+1)*t0
    # --- 训练 ---
    dataset: str = "mnist"
    model: str = "fc_snn"
    epochs: int = 40
    batch_size: int = 256
    lr: float = 1e-3              # 论文3e-4；1e-3收敛更快，设3e-4对齐论文
    min_lr: float = 1e-5
    weight_decay: float = 1e-4
    grad_clip: float = 2.0        # 稳定替代梯度BPTT
    # --- 运行 ---
    num_workers: int = 4; seed: int = 42; device: str = "cuda"; output_dir: str = "runs"
    def conductance_range(self): return self.g_max - self.g_min
    def interval_L(self): return self.eta * self.conductance_range()
    def half_width(self): return self.interval_L()/2.0
    def center_bounds(self):
        """中心点合法区间 c_low=gmin+L/2, c_high=gmax-L/2（式7）。"""
        L = self.interval_L(); return self.g_min+L/2.0, self.g_max-L/2.0

# ============================================================ LIF 神经元 + 替代梯度
def heaviside(x): return (x >= 0).float()
class _SurrogateSigmoid(torch.autograd.Function):
    """前向=Heaviside；反向=sigmoid替代梯度（式4）dS/dv=beta*s*(1-s)。"""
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
    """泄漏积分发放（式1-3）: v<-v+(-v+x)/tau; S=Theta(v-Vth); v<-v*(1-S)+Vreset*S。
    训练用sigmoid替代梯度，推理(no_grad)用精确阈值。"""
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
    def forward(self, x):  # x:[T,B,...]
        self.reset_state(); T=x.shape[0]; outs=[]
        for t in range(T): outs.append(self.forward_single(x[t]))
        return torch.stack(outs, dim=0)

# ============================================================ 器件电导参数（三模式 + 漂移）
class MemParameter(nn.Module):
    """电导突触参数。可学习量为中心点c。
      baseline: W_eff=c ; bnut: g~U[c-L/2,c+L/2]再clip到[gmin,gmax]（式8-9），每步更新后中心钳位到[gmin+L/2,gmax-L/2]（式7）
      gaussian: W_eff=c+N(0,sigma)再clip（截断引入偏置，正是论文批评高斯的点）。
    漂移(式11)作用于中心点 g(k)=clip(g(k-1)*(1-gamma),gmin,gmax)。
    方案B：clamp_centers 对所有模式都把中心点钳入物理区间 [g_min,g_max]，使漂移的 clip 不再硬截断（baseline 一步崩修复）。"""
    def __init__(self, shape, cfg, init_scale=0.5):
        super().__init__()
        self.cfg=cfg; self.sign_pair=cfg.sign_pair; self.g_min=cfg.g_min; self.g_max=cfg.g_max
        self.L=cfg.interval_L(); self.delta=cfg.half_width(); self.c_low,self.c_high=cfg.center_bounds()
        mid = 0.5*(self.c_low+self.c_high) if cfg.mode=="bnut" else 0.5*(cfg.g_min+cfg.g_max)
        if self.sign_pair:
            self.c_pos=nn.Parameter(torch.empty(*shape).uniform_(mid-init_scale*0.5, mid+init_scale*0.5))
            self.c_neg=nn.Parameter(torch.empty(*shape).uniform_(mid-init_scale*0.5, mid+init_scale*0.5))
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
            return (c+torch.randn_like(c)*self.cfg.gaussian_sigma).clamp(self.g_min, self.g_max)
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
        # 方案B修复：器件电导物理上不可能越出 [g_min, g_max]，因此【所有模式】
        # 训练每步 opt.step() 后都把中心点钳入物理区间 [g_min, g_max]。
        # 这样训练结束时 c_pos/c_neg 已全部落在物理区间内，漂移阶段的
        # apply_drift 里的 .clamp(g_min, g_max) 不会再触发硬截断，
        # 从根上消除 baseline 因"训练无约束 + 漂移强制裁剪"在 k=1 一步崩到10%的问题。
        self.c_pos.clamp_(self.g_min, self.g_max)
        if self.c_neg is not None:
            self.c_neg.clamp_(self.g_min, self.g_max)
        # bnut 模式再额外收紧到中心点合法区间 [c_low, c_high]（式7）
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

# ============================================================ 电导层
class _MemLayerBase(nn.Module):
    def __init__(self): super().__init__(); self.mem=None
    def clamp_centers(self):
        if self.mem is not None: self.mem.clamp_centers()
    def _weights(self, train): return self.mem.effective_weight(train)
    def _drift_weights(self, k): return self.mem.drifted_weight(k)

class MemLinear(_MemLayerBase):
    def __init__(self, in_f, out_f, cfg, bias=True):
        super().__init__(); self.mem=MemParameter((out_f, in_f), cfg)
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
        self.mem=MemParameter((out_c, in_c, k, k), cfg)
        self.bias=nn.Parameter(torch.zeros(out_c)) if bias else None
    def _conv(self, spikes, w):
        T,B=spikes.shape[0],spikes.shape[1]; x=spikes.reshape(T*B,*spikes.shape[2:])
        o=F.conv2d(x, w, self.bias, stride=self.stride, padding=self.padding)
        return o.reshape(T,B,*o.shape[1:])
    def forward(self, spikes, train): return self._conv(spikes, self._weights(train))
    def forward_drift(self, spikes, k): return self._conv(spikes, self._drift_weights(k))

# ============================================================ 网络基类 + 本组模型
def _make_lif(cfg): return LIFNode(cfg.tau, cfg.v_threshold, cfg.v_reset, cfg.surrogate_beta)
def _avg_pool2d(x):
    if x.dim()==5:
        T,B=x.shape[0],x.shape[1]; o=F.avg_pool2d(x.reshape(T*B,*x.shape[2:]),2); return o.reshape(T,B,*o.shape[1:])
    return F.avg_pool2d(x,2)

class _SpikingNet(nn.Module):
    """把逐时刻电流过一层(层->LIF)堆叠，用末层发放率(对T求均值)作为num_classes类logits。"""
    def __init__(self, cfg, num_classes=10):
        super().__init__(); self.cfg=cfg; self.T=cfg.time_steps; self.num_classes=num_classes
    def _inject(self, x): return x.unsqueeze(0).repeat(self.T,*[1]*x.dim())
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
    """FC-SNN: Linear784-256->LIF->Linear256-128->LIF->Linear128-10->LIF（论文4.2 FC-SNN）。"""
    def __init__(self, cfg, num_classes=10):
        super().__init__(cfg, num_classes)
        self.mem_layers=nn.ModuleList([MemLinear(784,256,cfg), MemLinear(256,128,cfg), MemLinear(128,num_classes,cfg)])
        self.lifs=nn.ModuleList([_make_lif(cfg) for _ in range(3)])
    def _inject(self, x):
        x=x.flatten(1); return x.unsqueeze(0).repeat(self.T,1,1)
    def _stack(self, x, train, drift_k=None):
        cur=self._inject(x)
        for i,(layer,lif) in enumerate(zip(self.mem_layers,self.lifs)):
            cur = layer.forward(cur,train) if drift_k is None else layer.forward_drift(cur,drift_k)
            cur=lif(cur)
        return cur
def build_model(cfg): return Net(cfg)


# ============================================================ 数据加载（论文4.1预处理）
import torchvision as tv
import torchvision.transforms as T
def get_dataloaders(cfg):
    if cfg.dataset in ("mnist","fashionmnist"):
        tf=T.Compose([T.ToTensor()])
        ds = tv.datasets.FashionMNIST if cfg.dataset=="fashionmnist" else tv.datasets.MNIST
        tr=ds("data",train=True,download=True,transform=tf)
        te=ds("data",train=False,download=True,transform=tf)
    else:  # cifar10: RandomCrop(pad4)+RandomHorizontalFlip
        tr_tf=T.Compose([T.RandomCrop(32,padding=4), T.RandomHorizontalFlip(), T.ToTensor()])
        te_tf=T.Compose([T.ToTensor()])
        tr=tv.datasets.CIFAR10("data",train=True,download=True,transform=tr_tf)
        te=tv.datasets.CIFAR10("data",train=False,download=True,transform=te_tf)
    trl=DataLoader(tr,batch_size=cfg.batch_size,shuffle=True,num_workers=cfg.num_workers,drop_last=True,pin_memory=True)
    tel=DataLoader(te,batch_size=256,shuffle=False,num_workers=cfg.num_workers,pin_memory=True)
    return trl,tel

# ============================================================ 训练 + 漂移扫描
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
            opt.step(); model.clamp_centers()   # 式7：更新后钳位中心
            with torch.no_grad():
                rl+=loss.item()*x.size(0); ra+=(logits.argmax(1)==y).float().sum().item(); n+=x.size(0)
        sched.step()
        if verbose and ((epoch+1)%1==0 or epoch==0):
            print(f"[{cfg.mode} {cfg.model}/{cfg.dataset}] ep{epoch+1:3d}/{cfg.epochs} loss {rl/n:.4f} acc {ra/n*100:.2f}% lr {sched.get_last_lr()[0]:.2e}",flush=True)
    return model

@torch.no_grad()
def _acc_at_k(model, test_loader, device, k):
    model.eval(); c=t=0
    for x,y in test_loader:
        x,y=x.to(device),y.to(device)
        c+=(model.eval_drift(x,k).argmax(1)==y).sum().item(); t+=y.size(0)
    return c/t*100.0

@torch.no_grad()
def drift_sweep(model, test_loader, cfg):
    device=torch.device(cfg.device if torch.cuda.is_available() else "cpu")
    accs=[_acc_at_k(model,test_loader,device,k) for k in range(cfg.drift_steps+1)]
    return {"acc_by_step":accs,"acc_static":accs[0],"acc_drift_K":accs[cfg.drift_steps],
            "delta_acc":accs[0]-accs[cfg.drift_steps]}

def _clear_d2d(model):
    """清空逐器件 nu_i 缓存。缓存键不含 rho，切换 rho 必须清，否则读到旧散布样本。"""
    for layer in model.mem_layers:
        if getattr(layer,"mem",None) is not None: layer.mem._d2d_cache.clear()

@torch.no_grad()
def rho_sweep(model, test_loader, cfg, rhos):
    """rho 消融：固定已训练好的模型，只改【部署侧】器件间漂移指数散布 rho 重新评测。
    依据：rho 仅在 MemParameter._nu_field（推理漂移）中被读取，任何一臂的训练目标都不含 rho
    （NAT / 漂移感知正则只用共模标量），故无需重训，同一模型跨 rho 复用即等价于"同一器件、
    不同阵列离散度"的部署场景。nu_i = nu*(1+rho*u) 的 u 由 seed+层号固定，rho 变化时得到
    同一族单调嵌套样本（rho=0 为纯共模，rho=1 时 nu_i 覆盖 [0,2nu]），曲线可直接比较。"""
    base=float(getattr(cfg,"drift_rho",0.6)); out={}
    try:
        for rho in rhos:
            cfg.drift_rho=float(rho); _clear_d2d(model)
            r=drift_sweep(model,test_loader,cfg)
            out[f"{float(rho):g}"]={"acc_static":r["acc_static"],"acc_drift_K":r["acc_drift_K"],
                                    "delta_acc":r["delta_acc"],
                                    "retention":100.0*r["acc_drift_K"]/max(r["acc_static"],1e-9),
                                    "acc_by_step":r["acc_by_step"]}
    finally:
        cfg.drift_rho=base; _clear_d2d(model)
    return out

def dataclass_asdict(c):
    import dataclasses; return dataclasses.asdict(c)

# ============================================================ 主流程：三臂对照
MODES=["baseline","gaussian","drift-aware","nat","bnut"]
def run_arm(cfg, out, rho_ablation=None):
    trl,tel=get_dataloaders(cfg)
    t0=time.time(); model=train_one(cfg,trl,tel); tt=time.time()-t0
    res=drift_sweep(model,tel,cfg); res["train_time_s"]=tt; res["cfg"]=dataclass_asdict(cfg)
    if rho_ablation: res["rho_ablation"]=rho_sweep(model,tel,cfg,rho_ablation)
    return res

def weight_noise_std(cfg):
    """有效权重 W=g+-g- 的噪声标准差（论文『等有效扰动强度』口径）。
    bnut : 单侧 U[-Δ,Δ], Δ=eta*G/2 -> std(W)=eta*G/sqrt(6)
    gaussian: 单侧 N(0,σ²)        -> std(W)=sqrt(2)*σ
    两者相等时 σ = eta*G/sqrt(12)：G=0.9 时 eta=0.1 <-> σ=0.026。"""
    import math
    G=cfg.conductance_range()
    if cfg.mode=="bnut":  return cfg.eta*G/math.sqrt(6.0)
    if cfg.mode=="gaussian": return math.sqrt(2.0)*cfg.gaussian_sigma
    return 0.0

def _tag(cfg):
    """结果文件名标签：覆盖 σ/seed/K/数据集时追加区分，避免不同配置互相覆盖。"""
    p=[f"eta{cfg.eta}"]
    if cfg.dataset!="mnist": p.append(cfg.dataset)
    if cfg.mode=="gaussian": p.append(f"sig{cfg.gaussian_sigma}")
    if cfg.seed!=Config.seed: p.append(f"seed{cfg.seed}")
    if cfg.drift_steps!=Config.drift_steps: p.append(f"K{cfg.drift_steps}")
    if abs(getattr(cfg,"drift_rho",Config.drift_rho)-Config.drift_rho)>1e-9: p.append(f"rho{cfg.drift_rho:g}")
    if cfg.epochs!=Config.epochs: p.append(f"ep{cfg.epochs}")
    return "_".join(p)

def _apply_overrides(cfg, a, with_sigma=True):
    """把命令行覆盖项写回 cfg；None 表示未指定，保持 Config 原值。"""
    if with_sigma and a.sigma   is not None: cfg.gaussian_sigma=float(a.sigma)
    if a.seed                   is not None: cfg.seed=int(a.seed)
    if a.K                      is not None: cfg.drift_steps=int(a.K)
    if getattr(a,"rho",None)    is not None: cfg.drift_rho=float(a.rho)
    return cfg

def main():
    ap=argparse.ArgumentParser(description="FC-SNN / MNIST 三臂对照复现")
    ap.add_argument("--epochs",type=int,default=Config.epochs)
    ap.add_argument("--device",default="cuda")
    ap.add_argument("--dataset",choices=["mnist","fashionmnist"],default="mnist",
                    help="数据集（FC-SNN 为 784 输入，仅 mnist/fashionmnist 可用）")
    ap.add_argument("--out",default="runs/fc_snn")
    ap.add_argument("--only",nargs="*",default=MODES,choices=MODES,help="只跑指定模式")
    ap.add_argument("--eta",type=float,default=0.1,help="bnut 区间比例")
    ap.add_argument("--ablation",nargs="*",type=float,default=None,
                    help="额外做 eta 消融（如 --ablation 0 0.05 0.1 0.15 0.2 0.3）")
    ap.add_argument("--drift-reg-lambda",dest="drl",type=float,default=Config.drift_reg_lambda,
                    help="漂移感知正则化正则项权重 λ（默认取 Config.drift_reg_lambda=0.3；设 0 即纯 baseline 训练，用于验证正则项是否生效）")
    ap.add_argument("--gaussian-sigma",dest="sigma",type=float,default=None,
                    help="覆盖 Config.gaussian_sigma（无界高斯臂 σ，默认 %.4f）。等预算对照：σ=eta*G/sqrt(12)，G=0.9 时 eta=0.1<->σ=0.026"%Config.gaussian_sigma)
    ap.add_argument("--seed",type=int,default=None,
                    help="覆盖 Config.seed（默认 %d）。多种子重复实验用，如 --seed 43/44"%Config.seed)
    ap.add_argument("--drift-steps","--drift_steps",dest="K",type=int,default=None,
                    help="覆盖 Config.drift_steps（默认 K=%d）。冒烟测试可用 20~50，正式实验保持默认"%Config.drift_steps)
    ap.add_argument("--drift-rho","--drift_rho",dest="rho",type=float,default=None,
                    help="覆盖 Config.drift_rho（默认 %.2f）。器件间漂移指数散布 nu_i~U[nu(1-rho),nu(1+rho)]，"
                         "0=纯共模。仅影响推理漂移，不进入任何一臂的训练"%Config.drift_rho)
    ap.add_argument("--rho-ablation","--rho_ablation",dest="rho_ablation",nargs="*",type=float,default=None,
                    help="rho 消融：每臂训练一次后，用同一模型在给定 rho 序列上重测（不重训）。"
                         "如 --rho-ablation 0 0.2 0.4 0.6 0.8 1.0；输出 rho_ablation.json/.png")
    a=ap.parse_args(); os.makedirs(a.out,exist_ok=True)

    results={}; fig,ax=plt.subplots(figsize=(6.2,4.2))
    for mode in a.only:
        cfg=Config(model="fc_snn",dataset=a.dataset,mode=mode,device=a.device,epochs=a.epochs,
                   eta=(a.eta if mode=="bnut" else 0.0),
                   drift_reg_lambda=a.drl)
        _apply_overrides(cfg,a)
        print("="*60,f"\n>>> ARM mode={mode} eta={cfg.eta} sigma={cfg.gaussian_sigma} "
              f"std(W)={weight_noise_std(cfg):.4f} K={cfg.drift_steps} rho={cfg.drift_rho} "
              f"seed={cfg.seed} epochs={cfg.epochs}\n"+"="*60,flush=True)
        res=run_arm(cfg,a.out,a.rho_ablation); results[mode]=res
        ax.plot(range(cfg.drift_steps+1),res["acc_by_step"],marker="o",label=f"{mode} (dAcc={res['delta_acc']:.2f})")
        print(f"<<< {mode}: static={res['acc_static']:.2f}% driftK={res['acc_drift_K']:.2f}% dAcc={res['delta_acc']:.2f}% train={res['train_time_s']:.0f}s\n",flush=True)
        if "rho_ablation" in res:
            print(f"[rho] {mode}: "+"  ".join(
                f"rho={k}: end={v['acc_drift_K']:.2f} dAcc={v['delta_acc']:.2f} R={v['retention']:.1f}%"
                for k,v in res["rho_ablation"].items()),flush=True)
        json.dump(res,open(os.path.join(a.out,f"{mode}_{_tag(cfg)}.json"),"w"),indent=2)
    ax.set_title(f"FC-SNN / {a.dataset}  Accuracy vs Drift Step"); ax.set_xlabel("drift step k")
    ax.set_ylabel("Top-1 accuracy (%)"); ax.grid(alpha=.3); ax.legend(); fig.tight_layout()
    fig.savefig(os.path.join(a.out,"comparison.png"),dpi=140)

    if a.rho_ablation:
        rfig,axs=plt.subplots(1,2,figsize=(9.8,3.9)); rho_only={}
        for mode,res in results.items():
            ra=res.get("rho_ablation") if isinstance(res,dict) else None
            if not ra: continue
            rho_only[mode]=ra
            xs=[float(k) for k in ra]; ys=[ra[k]["delta_acc"] for k in ra]; zs=[ra[k]["acc_drift_K"] for k in ra]
            axs[0].plot(xs,ys,marker="o",label=mode); axs[1].plot(xs,zs,marker="o",label=mode)
        axs[0].set_xlabel(r"$\rho$ (device-to-device spread)"); axs[0].set_ylabel(r"$\Delta$Acc (pp)")
        axs[1].set_xlabel(r"$\rho$ (device-to-device spread)"); axs[1].set_ylabel(r"accuracy at $k=K$ (%)")
        axs[0].set_title(f"FC-SNN / {a.dataset}: drift-induced drop"); axs[1].set_title(f"FC-SNN / {a.dataset}: end accuracy")
        for ax_ in axs: ax_.grid(alpha=.3); ax_.legend()
        rfig.tight_layout(); rfig.savefig(os.path.join(a.out,"rho_ablation.png"),dpi=140)
        json.dump(rho_only,open(os.path.join(a.out,"rho_ablation.json"),"w"),indent=2)
        print("[rho] 已保存 rho_ablation.json / rho_ablation.png",flush=True)

    if a.ablation:
        afig,ax2=plt.subplots(figsize=(6.2,4.2)); abl={}
        for eta in a.ablation:
            cfg=Config(model="fc_snn",dataset=a.dataset,mode=("bnut" if eta>0 else "baseline"),
                       eta=eta,device=a.device,epochs=a.epochs)
            _apply_overrides(cfg,a,with_sigma=False)
            res=run_arm(cfg,a.out); abl[eta]=res
            ax2.plot(range(cfg.drift_steps+1),res["acc_by_step"],marker=".",label=f"eta={eta} dAcc={res['delta_acc']:.2f}")
            print(f"[ablation] eta={eta}: static={res['acc_static']:.2f}% dAcc={res['delta_acc']:.2f}%",flush=True)
        ax2.set_title(f"eta ablation (FC-SNN / {a.dataset})"); ax2.set_xlabel("drift step k"); ax2.set_ylabel("Top-1 accuracy (%)")
        ax2.grid(alpha=.3); ax2.legend(); afig.tight_layout(); afig.savefig(os.path.join(a.out,"ablation.png"),dpi=140)
        results["ablation"]=abl

    json.dump(results,open(os.path.join(a.out,"results.json"),"w"),indent=2)
    print("全部结果与图已保存到:",a.out)

if __name__=="__main__":
    main()