#!/usr/bin/env bash
set -x

# ═══════════════════════════════════════════════════════════════
# Smart Rollout 消融实验统一脚本
#
# 用法:
#   bash run_ablation.sh <实验名>
#
# 实验名（按论文表格顺序）:
#   baseline           — A: Baseline GRPO（无分段、无分诊、无过量调度）
#   segment            — B: 分段生成（Segment Rollout，无分诊）
#   sym_triage         — C: 分段 + 对称分诊（全对全错都丢弃）
#   asym_triage        — D: 分段 + 非对称分诊（全错保留，Eureka 保护）
#   smart_rollout      — E: Full Smart Rollout = D + 过量调度自适应
#
# 示例:
#   bash run_ablation.sh baseline
#   bash run_ablation.sh smart_rollout
# ═══════════════════════════════════════════════════════════════

export VLLM_ASCEND_ENABLE_NZ=0
export VLLM_ATTENTION_BACKEND=XFORMERS

# ──────────────────── 实验名解析 ────────────────────
ABLATION=${1:?"请指定实验名: baseline / segment / sym_triage / asym_triage / smart_rollout"}
shift  # 剩余参数 $@ 传给 python

# ──────────────────── 通用数据路径 ────────────────────
gsm8k_train_path=/home/ma-user/work/data/gsm8k/train.parquet
gsm8k_test_path=/home/ma-user/work/data/gsm8k/test.parquet
math_train_path=/home/ma-user/work/data/math/train.parquet
math_test_path=/home/ma-user/work/data/math/test.parquet

train_files="['$gsm8k_train_path', '$math_train_path']"
test_files="['$gsm8k_test_path', '$math_test_path']"

# ──────────────────── 通用超参数 ────────────────────
MODEL_PATH=/home/ma-user/work/models/Qwen2.5-7B-Instruct
N_GPUS=8
TOTAL_EPOCHS=5        # 给足 epoch，保证所有实验都能跑满步数
TRAIN_BATCH_SIZE=512
MAX_PROMPT_LEN=1024
MAX_RESPONSE_LEN=3072
ROLLOUT_N=8

# ──────────────────── 日志 ────────────────────
PROJECT_NAME="smart_rollout_ablation"
EXPERIMENT_NAME="${N_GPUS}npu_7b_${ABLATION}"

LOG_DIR="/home/ma-user/work/verl/mylog/${PROJECT_NAME}/${EXPERIMENT_NAME}"
mkdir -p "${LOG_DIR}"
LOG_FILE="${LOG_DIR}/${ABLATION}_$(date +%Y%m%d_%H%M%S).txt"
echo "═══════════════════════════════════════"
echo "  消融实验: ${ABLATION}"
echo "  日志: ${LOG_FILE}"
echo "═══════════════════════════════════════"

# ──────────────────── 所有实验共享的 base 参数 ────────────────────
BASE_ARGS=(
    algorithm.adv_estimator=grpo
    data.train_files="$train_files"
    data.val_files="$test_files"
    data.train_batch_size=${TRAIN_BATCH_SIZE}
    data.max_prompt_length=${MAX_PROMPT_LEN}
    data.max_response_length=${MAX_RESPONSE_LEN}
    data.filter_overlong_prompts=True
    data.truncation='error'
    actor_rollout_ref.model.path=${MODEL_PATH}
    actor_rollout_ref.actor.optim.lr=1e-6
    actor_rollout_ref.model.use_remove_padding=False
    actor_rollout_ref.actor.ppo_mini_batch_size=64
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=4
    actor_rollout_ref.actor.use_kl_loss=True
    actor_rollout_ref.actor.kl_loss_coef=0.001
    actor_rollout_ref.actor.kl_loss_type=low_var_kl
    actor_rollout_ref.actor.entropy_coeff=0
    actor_rollout_ref.model.enable_gradient_checkpointing=True
    actor_rollout_ref.actor.fsdp_config.param_offload=False
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=True
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=4
    actor_rollout_ref.rollout.enable_chunked_prefill=False
    actor_rollout_ref.rollout.tensor_model_parallel_size=2
    actor_rollout_ref.rollout.n=${ROLLOUT_N}
    actor_rollout_ref.rollout.name=vllm
    actor_rollout_ref.rollout.gpu_memory_utilization=0.7
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=4
    actor_rollout_ref.ref.fsdp_config.param_offload=True
    algorithm.use_kl_in_reward=False
    algorithm.kl_ctrl.kl_coef=0.001
    trainer.critic_warmup=0
    trainer.logger=['console','tensorboard']
    trainer.project_name="${PROJECT_NAME}"
    trainer.experiment_name="${EXPERIMENT_NAME}"
    trainer.n_gpus_per_node=${N_GPUS}
    trainer.nnodes=1
    trainer.save_freq=20
    trainer.test_freq=5
    trainer.total_epochs=${TOTAL_EPOCHS}
    trainer.device=npu
)

# ──────────────────── Smart Rollout 共享参数 ────────────────────
# B/C/D/E 都基于 smart_rollout 入口，只是开关不同
SMART_BASE=(
    +smart_rollout.l_min=64
    +smart_rollout.l_max=${MAX_RESPONSE_LEN}
    +smart_rollout.seg1_len_init=768
    +smart_rollout.ema_alpha=0.3
    +smart_rollout.min_train_groups=128
    +smart_rollout.max_continuation_rounds=4
    +smart_rollout.greso_window=5
    +smart_rollout.greso_min_history=2
    +smart_rollout.greso_pre_filter=False
    +smart_rollout.greso_probe_interval=5
    +smart_rollout.dapo_filter=False
    +smart_rollout.dmmpts_enabled=False
    +smart_rollout.dmmpts_threshold=0.99
    +smart_rollout.dmmpts_entropy_threshold=0.2
)

# ──────────────────── 按实验名分发 ────────────────────
case "${ABLATION}" in

  # ════════════════════════════════════════════════════
  # A: Baseline GRPO — 标准全量生成，无任何优化
  # ════════════════════════════════════════════════════
  baseline)
    python3 -m verl.trainer.main_ppo \
        "${BASE_ARGS[@]}" \
        "$@" 2>&1 | tee "${LOG_FILE}"
    ;;

  # ════════════════════════════════════════════════════
  # B: Segment Rollout — 仅分段生成，无分诊，无过量调度
  #    over_provision_ratio=1.0 → 不多调度
  #    triage_enabled=False     → 不分诊
  # ════════════════════════════════════════════════════
  segment)
    python3 -m recipe.smart_rollout.main_smart_rollout \
        "${BASE_ARGS[@]}" \
        "${SMART_BASE[@]}" \
        +smart_rollout.over_provision_ratio=1.0 \
        +smart_rollout.target_completions=${TRAIN_BATCH_SIZE} \
        +smart_rollout.target_finish_rate=0.6 \
        +smart_rollout.triage_enabled=False \
        +smart_rollout.triage_symmetric=False \
        +smart_rollout.triage_min_finished=6 \
        +smart_rollout.triage_max_skip_ratio=0.3 \
        "$@" 2>&1 | tee "${LOG_FILE}"
    ;;

  # ════════════════════════════════════════════════════
  # C: 对称分诊 — 分段 + 分诊（全对/全错都丢弃），无过量调度
  #    triage_symmetric=True → 全错也直接丢（不保护 Eureka）
  # ════════════════════════════════════════════════════
  sym_triage)
    python3 -m recipe.smart_rollout.main_smart_rollout \
        "${BASE_ARGS[@]}" \
        "${SMART_BASE[@]}" \
        +smart_rollout.over_provision_ratio=1.0 \
        +smart_rollout.target_completions=${TRAIN_BATCH_SIZE} \
        +smart_rollout.target_finish_rate=0.6 \
        +smart_rollout.triage_enabled=True \
        +smart_rollout.triage_symmetric=True \
        +smart_rollout.triage_min_finished=6 \
        +smart_rollout.triage_max_skip_ratio=0.3 \
        "$@" 2>&1 | tee "${LOG_FILE}"
    ;;

  # ════════════════════════════════════════════════════
  # D: 非对称分诊 — 分段 + 分诊（全错保留 Eureka），无过量调度
  #    triage_symmetric=False → 非对称（核心创新）
  # ════════════════════════════════════════════════════
  asym_triage)
    python3 -m recipe.smart_rollout.main_smart_rollout \
        "${BASE_ARGS[@]}" \
        "${SMART_BASE[@]}" \
        +smart_rollout.over_provision_ratio=1.0 \
        +smart_rollout.target_completions=${TRAIN_BATCH_SIZE} \
        +smart_rollout.target_finish_rate=0.6 \
        +smart_rollout.triage_enabled=True \
        +smart_rollout.triage_symmetric=False \
        +smart_rollout.triage_min_finished=6 \
        +smart_rollout.triage_max_skip_ratio=0.3 \
        "$@" 2>&1 | tee "${LOG_FILE}"
    ;;

  # ════════════════════════════════════════════════════
  # E: Full Smart Rollout — 分段 + 非对称分诊 + 过量调度自适应
  #    over_provision_ratio=2.0 → 过量调度（完整方案）
  # ════════════════════════════════════════════════════
  smart_rollout)
    python3 -m recipe.smart_rollout.main_smart_rollout \
        "${BASE_ARGS[@]}" \
        "${SMART_BASE[@]}" \
        +smart_rollout.over_provision_ratio=2.0 \
        +smart_rollout.target_completions=${TRAIN_BATCH_SIZE} \
        +smart_rollout.target_finish_rate=0.6 \
        +smart_rollout.triage_enabled=True \
        +smart_rollout.triage_symmetric=False \
        +smart_rollout.triage_min_finished=6 \
        +smart_rollout.triage_max_skip_ratio=0.3 \
        "$@" 2>&1 | tee "${LOG_FILE}"
    ;;

  *)
    echo "未知实验名: ${ABLATION}"
    echo "可选: baseline / segment / sym_triage / asym_triage / smart_rollout"
    exit 1
    ;;
esac
