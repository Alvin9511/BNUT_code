#!/usr/bin/env bash
# ============================================================
# exp3 单独运行脚本：VGG-5 / CIFAR-10，5 臂 × 3 seed
# 与 run_mvs.sh 同一套逻辑（断点续跑、日志分离、参数外置），但只跑 exp3。
#
# 正式跑（云端，后台）：
#   nohup bash run_exp3.sh > exp3_master.log 2>&1 &
# 看进度：
#   tail -f exp3_master.log
#
# 冒烟（先验证方向对不对，约十几分钟）：
#   SMOKE=1 bash run_exp3.sh
#
# 常用覆盖（环境变量，不改文件）：
#   PY=python3.10        指定解释器
#   EP=80                训练轮数（默认 80，等于 Config.epochs）
#   K=100                漂移步数（默认 100，与冒烟已验证配置一致；要更长漂移可设 500）
#   TS=20                时间步 T（默认 20 = 冒烟已验证配置；TS=100 慢约 5 倍，尚未正式验证）
#   GAIN=3.0             首层输入增益（云端 clean-acc 扫描最优折中：baseline 48.05 / bnut 38.40）
#   INIT_MODE=legacy     权重初始化：legacy=旧行为（默认，实测全面优于 fanin）| fanin=逐层 fan-in 标定
#   INIT_STD=1.5         fanin 模式的目标初始电流 std（legacy 模式下不生效）
#   BATCH=32             batch size（TS=100 时 128 必 OOM，建议 16~32）
#   SEEDS="42 43 44"     随机种子列表
#   MODES="bnut gaussian" 只跑部分臂
#   RUNROOT=runs/exp3_fix  输出根目录（默认换新目录，避免断点续跑跳过旧的 44% 结果）
#   SKIP_EXISTING=0      关闭断点续跑（强制重跑）
#
# 时间预算：单臂 ≈ 训练(5~8h) + 漂移评测。评测开销 ≈ (K+1) 次全测试集前向 × T，
#   默认 K=100、T=20（与冒烟一致），评测开销约十几 min/臂；要更长漂移可设 K=500。
# ============================================================
set -u

cd "$(dirname "$0")" || exit 1

PY=${PY:-python}
EP=${EP:-80}
K=${K:-100}
TS=${TS:-20}
GAIN=${GAIN:-3.0}
INIT_MODE=${INIT_MODE:-legacy}
INIT_STD=${INIT_STD:-1.5}
BATCH=${BATCH:-32}
SEEDS=${SEEDS:-"42 43 44"}
MODES=${MODES:-"baseline gaussian drift-aware nat bnut"}
ETA=${ETA:-0.1}
SIGMA=${SIGMA:-0.026}          # = 0.2598 * ETA，与 bnut 等 std(W)
RUNROOT=${RUNROOT:-runs/exp3_fix}
SKIP_EXISTING=${SKIP_EXISTING:-1}

if [ "${SMOKE:-0}" = "1" ]; then
    EP=${EP_SMOKE:-5}
    K=${K_SMOKE:-100}
    MODES=${MODES_SMOKE:-"baseline gaussian bnut"}
    SEEDS=${SEEDS_SMOKE:-"42"}
    RUNROOT=${RUNROOT_SMOKE:-runs/exp3_smoke}
fi

SCRIPT=bnut_exp3_vgg5_cifar10.py
if [ ! -f "${SCRIPT}" ]; then
    echo "[FATAL] 找不到 ${SCRIPT}，请在 ddd 目录下运行本脚本" >&2
    exit 1
fi

mkdir -p "${RUNROOT}/logs"

log() { echo "[$(date +%F' '%T)] $*"; }

log "=== exp3 START ==="
log "PY=${PY} EP=${EP} K=${K} T=${TS} gain=${GAIN} batch=${BATCH} eta=${ETA} sigma=${SIGMA} init=${INIT_MODE}/${INIT_STD}"
log "MODES=${MODES}  SEEDS=${SEEDS}  RUNROOT=${RUNROOT}  SMOKE=${SMOKE:-0}"

FAILED=0

for SEED in ${SEEDS}; do
for MODE in ${MODES}; do
    OUT=${RUNROOT}/seed${SEED}/${MODE}
    if [ "${SKIP_EXISTING}" = "1" ] && [ -f "${OUT}/results.json" ]; then
        log "SKIP (exists): seed=${SEED} ${MODE}"
        continue
    fi
    mkdir -p "${OUT}"
    log "RUN  seed=${SEED} ${MODE} -> ${OUT}"
    ARGS=(--device cuda --epochs "${EP}" --drift-steps "${K}" --time-steps "${TS}" --input-gain "${GAIN}" --init-mode "${INIT_MODE}" --init-std "${INIT_STD}" --batch-size "${BATCH}" --seed "${SEED}" --eta "${ETA}" --gaussian-sigma "${SIGMA}" --out "${OUT}" --only "${MODE}")
    if ${PY} -u "${SCRIPT}" "${ARGS[@]}" > "${RUNROOT}/logs/seed${SEED}_${MODE}.log" 2>&1; then
        log "DONE seed=${SEED} ${MODE}"
    else
        log "FAIL seed=${SEED} ${MODE}  (见 ${RUNROOT}/logs/seed${SEED}_${MODE}.log)"
        FAILED=1
        # 训练 OOM 是最常见失败：单独提示，避免误以为方法无效
        if grep -q "out of memory" "${RUNROOT}/logs/seed${SEED}_${MODE}.log" 2>/dev/null; then
            log "  ^ 疑似显存不足：把 BATCH 调小（如 BATCH=16）；若用了 TS=100 可先降回 TS=20 后重跑"
        fi
    fi
done
done

# ---------- 汇总表 ----------
${PY} - "${RUNROOT}" <<'PYEOF' || true
import sys, os, json, glob
root = sys.argv[1]
rows = []
for f in sorted(glob.glob(os.path.join(root, "seed*", "*", "results.json"))):
    d = json.load(open(f))
    seed = os.path.basename(os.path.dirname(os.path.dirname(f)))[4:]
    for mode, r in d.items():
        if not isinstance(r, dict) or "delta_acc" not in r:
            continue
        rows.append((int(seed), mode, r["acc_static"], r["acc_drift_K"], r["delta_acc"], r["train_time_s"]))
if not rows:
    print("(没有可汇总的结果)")
    raise SystemExit(0)
modes = sorted({r[1] for r in rows})
print("\n%-12s %6s %10s %10s %9s %9s" % ("mode", "n", "Acc@static", "Acc@K", "dAcc", "train_s"))
for m in modes:
    sub = [r for r in rows if r[1] == m]
    n = len(sub)
    a0 = sum(r[2] for r in sub) / n
    a1 = sum(r[3] for r in sub) / n
    da = sum(r[4] for r in sub) / n
    tt = sum(r[5] for r in sub) / n
    print("%-12s %6d %10.2f %10.2f %9.2f %9.0f" % (m, n, a0, a1, da, tt))
print("\n(mean over seeds; 每个 seed 的逐点曲线见各 results.json 的 acc_by_step)")
PYEOF

if [ "${FAILED}" = "0" ]; then
    log "=== exp3 ALL DONE ==="
else
    log "=== exp3 结束，但有失败项，见上方 FAIL ==="
fi
