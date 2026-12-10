#!/usr/bin/env bash
# ============================================================
# rho（器件间漂移指数散布）消融：exp1 FC-SNN + exp2 Small-Conv
#
# 科学设计：rho 只在【部署侧推理】被读取（MemParameter._nu_field），
#   任何一臂的训练目标都不含 rho（NAT / drift-aware 只用共模标量），
#   因此每臂只训练一次，用同一模型在 rho ∈ {0,0.2,...,1.0} 上重测即可。
#   这样每个 rho 点之间的差异只来自"阵列离散度"，训练完全不变，是严格单变量。
#
# 正式跑（云端，后台）：
#   nohup bash run_rho_ablation.sh > rho_master.log 2>&1 &
# 看进度：
#   tail -f rho_master.log
#
# 冒烟（验证脚本与方向，约 10~20 min）：
#   SMOKE=1 bash run_rho_ablation.sh
#
# 环境变量：
#   PY=python3.10          指定解释器
#   SEEDS="42 43 44"       随机种子
#   NETS="exp1 exp2"       只跑某一张网络
#   DATASETS="mnist fashionmnist"
#   ARMS="baseline gaussian bnut"   严格三臂（默认）
#   HORIZ=1                额外在 seed42 上补 nat / drift-aware（横向对比，非单变量）
#   RHOS="0 0.2 0.4 0.6 0.8 1.0"
#   K=500                  漂移步数（与主表一致）
#   EP1=40 EP2=60          训练轮数（默认等于各自 Config.epochs）
#   ETA=0.1 SIGMA=0.026    与主表同口径（sigma = 0.2598*eta）
#   RUNROOT=runs/rho
#   SKIP_EXISTING=0        关闭断点续跑
#
# 时间预算：单臂 ≈ 训练(25~45 min) + rho 评测(≈6×(K+1) 次全测试集前向，25~35 min)。
#   默认 3 臂 × 2 网络 × 2 数据集 × 3 seed = 36 次训练，约 25~30 h；
#   HORIZ=1 另加 8 次（seed42 × 2 网络 × 2 数据集 × 2 臂），约 +5 h。
#   想先看趋势可先跑 SEEDS=42（约 8~10 h）。
# ============================================================
set -u

cd "$(dirname "$0")" || exit 1

PY=${PY:-python}
SEEDS=${SEEDS:-"42 43 44"}
NETS=${NETS:-"exp1 exp2"}
DATASETS=${DATASETS:-"mnist fashionmnist"}
ARMS=${ARMS:-"baseline gaussian bnut"}
HORIZ=${HORIZ:-1}
RHOS=${RHOS:-"0 0.2 0.4 0.6 0.8 1.0"}
K=${K:-500}
EP1=${EP1:-40}
EP2=${EP2:-60}
ETA=${ETA:-0.1}
SIGMA=${SIGMA:-0.026}
RUNROOT=${RUNROOT:-runs/rho}
SKIP_EXISTING=${SKIP_EXISTING:-1}

if [ "${SMOKE:-0}" = "1" ]; then
    SEEDS=${SEEDS_SMOKE:-"42"}
    DATASETS=${DATASETS_SMOKE:-"mnist"}
    EP1=${EP1_SMOKE:-2}
    EP2=${EP2_SMOKE:-2}
    K=${K_SMOKE:-50}
    HORIZ=0
    RUNROOT=${RUNROOT_SMOKE:-runs/rho_smoke}
fi

for s in bnut_exp1_fc_snn_mnist.py bnut_exp2_small_conv_mnist.py; do
    [ -f "${s}" ] || { echo "[FATAL] 找不到 ${s}，请在 BNUT 目录下运行" >&2; exit 1; }
done

mkdir -p "${RUNROOT}/logs"
log() { echo "[$(date +%F' '%T)] $*"; }

run_one() {  # $1=net  $2=dataset  $3=seed  $4=arms
    local NET="$1" DS="$2" SEED="$3" MODES="$4"
    local OUT="${RUNROOT}/${NET}_${DS}_seed${SEED}"
    local LOG="${RUNROOT}/logs/${NET}_${DS}_seed${SEED}.log"
    if [ "${SKIP_EXISTING}" = "1" ] && [ -f "${OUT}/rho_ablation.json" ]; then
        log "SKIP (exists): ${NET} ${DS} seed=${SEED}"; return 0
    fi
    mkdir -p "${OUT}"
    log "RUN  ${NET} ${DS} seed=${SEED} arms=[${MODES}] -> ${OUT}"
    local ARGS=(--device cuda --dataset "${DS}" --seed "${SEED}" --drift-steps "${K}"
                --eta "${ETA}" --gaussian-sigma "${SIGMA}" --out "${OUT}"
                --rho-ablation ${RHOS} --only ${MODES})
    if [ "${NET}" = "exp1" ]; then
        ARGS+=(--epochs "${EP1}"); local SCRIPT=bnut_exp1_fc_snn_mnist.py
    else
        ARGS+=(--epochs "${EP2}"); local SCRIPT=bnut_exp2_small_conv_mnist.py
    fi
    if ${PY} -u "${SCRIPT}" "${ARGS[@]}" > "${LOG}" 2>&1; then
        log "DONE ${NET} ${DS} seed=${SEED}"
    else
        log "FAIL ${NET} ${DS} seed=${SEED}  (见 ${LOG})"
        grep -q "out of memory" "${LOG}" 2>/dev/null && log "  ^ 显存不足：调小 batch（exp2 用 --batch-size）或减少并发"
    fi
}

log "=== rho ablation START ==="
log "PY=${PY} NETS=[${NETS}] DATASETS=[${DATASETS}] SEEDS=[${SEEDS}] ARMS=[${ARMS}]"
log "RHOS=[${RHOS}] K=${K} EP1=${EP1} EP2=${EP2} eta=${ETA} sigma=${SIGMA} RUNROOT=${RUNROOT} SMOKE=${SMOKE:-0}"

# ---------- Phase A：严格三臂 × 全种子 ----------
for NET in ${NETS}; do
for DS in ${DATASETS}; do
for SEED in ${SEEDS}; do
    run_one "${NET}" "${DS}" "${SEED}" "${ARMS}"
done
done
done

# ---------- Phase B：横向对比臂（仅 seed42，非单变量，作旁证） ----------
if [ "${HORIZ}" = "1" ]; then
    log "--- Phase B: 横向对比臂（nat / drift-aware，seed=42）---"
    for NET in ${NETS}; do
    for DS in ${DATASETS}; do
        run_one "${NET}" "${DS}" 42 "nat drift-aware"
    done
    done
fi

# ---------- 汇总 ----------
${PY} rho_analyze.py --root "${RUNROOT}" || true

log "=== rho ablation ALL DONE ==="
log "结果：${RUNROOT}/rho_summary.md（表） / rho_table.tex（LaTeX） / rho_gap.csv（逐种子配对差）"
