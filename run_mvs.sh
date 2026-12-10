#!/usr/bin/env bash
# ============================================================
# MVS 第二阶段：2 数据集 × 2 网络 × 5 臂 × 3 seed + 等方差 Pareto 扫描
# 在云端服务器执行（本地 GPU 跑不动）：
#   bash run_mvs.sh
# 后台挂起：
#   nohup bash run_mvs.sh > mvs_master.log 2>&1 &
# 环境变量 PY 可指定 python 解释器，默认 python。
# 预计耗时 ~30h；SKIP_EXISTING=1 支持中断后续跑。
# ============================================================
set -u
PY=${PY:-python}
SKIP_EXISTING=1
mkdir -p runs/mvs/logs

done_or_skip() {
    if [ "${SKIP_EXISTING}" = "1" ] && [ -f "$1" ]; then
        echo "[$(date +%F' '%T)] SKIP (exists): $2"
        return 0
    fi
    return 1
}

echo "[$(date +%F' '%T)] === MVS phase-2 START ==="

# ---------- 主表：2 数据集 × 2 网络 × 5 臂 × 3 seed ----------
for DS in mnist fashionmnist; do
for SEED in 42 43 44; do

    # ---- exp1: FC-SNN ----
    OUT=runs/mvs/exp1_${DS}_seed${SEED}
    if ! done_or_skip "${OUT}/results.json" "exp1 ${DS} seed=${SEED}"; then
        echo "[$(date +%F' '%T)] exp1 ${DS} seed=${SEED} -> ${OUT}"
        $PY -u bnut_exp1_fc_snn_mnist.py \
            --device cuda --dataset ${DS} --seed ${SEED} \
            --eta 0.1 --gaussian-sigma 0.026 \
            --out ${OUT} \
            --only baseline gaussian drift-aware nat bnut \
            > runs/mvs/logs/exp1_${DS}_seed${SEED}.log 2>&1
        echo "[$(date +%F' '%T)] exp1 ${DS} seed=${SEED} DONE"
    fi

    # ---- exp2: Small-Conv ----
    OUT=runs/mvs/exp2_${DS}_seed${SEED}
    if ! done_or_skip "${OUT}/results.json" "exp2 ${DS} seed=${SEED}"; then
        echo "[$(date +%F' '%T)] exp2 ${DS} seed=${SEED} -> ${OUT}"
        $PY -u bnut_exp2_small_conv_mnist.py \
            --device cuda --dataset ${DS} --seed ${SEED} \
            --eta 0.1 --gaussian-sigma 0.026 \
            --out ${OUT} \
            --only baseline gaussian drift-aware nat bnut \
            > runs/mvs/logs/exp2_${DS}_seed${SEED}.log 2>&1
        echo "[$(date +%F' '%T)] exp2 ${DS} seed=${SEED} DONE"
    fi

done
done

# ---------- 等方差 Pareto：BNUT eta <-> Gaussian sigma（seed=42）----------
# sigma = eta * G / sqrt(12) = 0.2598 * eta，保证 std(W) 相同
for DS in mnist fashionmnist; do
for ETA in 0.05 0.08 0.10 0.15 0.20 0.30; do
    SIG=$(awk -v e=${ETA} 'BEGIN{printf "%.4f", 0.2598*e}')
    OUT=runs/mvs/exp1_${DS}_pareto_eta${ETA}
    if ! done_or_skip "${OUT}/results.json" "pareto ${DS} eta=${ETA}"; then
        echo "[$(date +%F' '%T)] pareto ${DS} eta=${ETA} sigma=${SIG} -> ${OUT}"
        $PY -u bnut_exp1_fc_snn_mnist.py \
            --device cuda --dataset ${DS} --seed 42 \
            --eta ${ETA} --gaussian-sigma ${SIG} \
            --out ${OUT} \
            --only bnut gaussian \
            > runs/mvs/logs/exp1_${DS}_pareto_eta${ETA}.log 2>&1
    fi
done
done

echo "[$(date +%F' '%T)] === MVS phase-2 ALL DONE ==="
