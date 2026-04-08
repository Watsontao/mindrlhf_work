"""
Smart Rollout Trainer: 三阶段渐进式过滤 + 分段生成.

核心创新：利用分段生成的中间检查点（seg1 结束后），实时评估样本训练价值，
跳过零梯度贡献的后续生成和训练，减少总计算量。

三阶段过滤：
  阶段 A — 生成前过滤（GRESO 前移）：
      从 dataloader 取出新 prompt 时，查 GRESO 历史，零方差 prompt 直接跳过不生成。
      定期试探：每 probe_interval 次跳过后强制生成一次，更新历史。

  阶段 B — seg1 后中途分诊（核心新点）：
      seg1 生成完后，对每个 GRPO group 中已完成的 response 做轻量 reward 判断。
      已完成 >= triage_min_finished/n 且全对或全错 → 零方差组，不续生未完成的，
      整组从 unfinished_pool 中移除。有对有错 → 高价值组，优先续生。

  阶段 C — 训练前二次过滤（DAPO dynamic sampling）：
      experience_pool 凑够训练 batch 后，对完整 group 做 reward 判断，
      全对或全错的 group 从训练 batch 中移除（兜底过滤）。

额外机制：
  - staleness 上限：unfinished_pool 中续生超过 max_continuation_rounds 轮的样本强制截断。
  - DMMPTs（可选）：训练时 mask 掉正奖励样本中 >99% 置信度的 token，防止熵坍缩。

参数（在 shell 脚本中通过 +smart_rollout.xxx 配置）：
    l_min, l_max              : 分段长度上下限
    min_train_groups           : 触发训练的最少完整 GRPO groups
    over_provision_ratio       : dispatch 倍率
    target_completions         : 目标完成样本数
    target_finish_rate         : EMA 目标 seg1 完成率
    seg1_len_init              : 初始 seg1_len
    ema_alpha                  : EMA 平滑因子
    greso_window               : GRESO 历史窗口
    greso_min_history          : GRESO 最小历史深度
    greso_pre_filter           : 是否启用生成前过滤（阶段 A）
    greso_probe_interval       : 跳过 N 次后强制试探一次（阶段 A）
    triage_enabled             : 是否启用 seg1 后分诊（阶段 B）
    triage_min_finished        : 分诊所需最少已完成 response 数（阶段 B）
    triage_max_skip_ratio      : 每步最多跳过的 group 比例上限（阶段 B 安全阀）
    dapo_filter                : 是否启用训练前过滤（阶段 C）
    max_continuation_rounds    : unfinished_pool 续生上限轮数
    dmmpts_enabled             : 是否启用 DMMPTs
    dmmpts_threshold           : DMMPTs token 概率阈值
    dmmpts_entropy_threshold   : DMMPTs per-sample 熵阈值
"""

import time
import uuid
from collections import defaultdict, deque
from pprint import pprint

import numpy as np
import ray
import torch
from tensordict import TensorDict
from tqdm import tqdm

from verl import DataProto
from verl.trainer.ppo.ray_trainer import (
    RayPPOTrainer,
    compute_advantage,
    compute_response_mask,
)
from verl.trainer.ppo.metric_utils import compute_data_metrics, compute_timing_metrics, compute_throughout_metrics
from verl.trainer.ppo.reward import compute_reward
from verl.utils.debug import marked_timer

from recipe.segment_rollout.segment_trainer import SegmentRolloutTrainer


class SmartRolloutTrainer(SegmentRolloutTrainer):
    """三阶段渐进式过滤 + 分段生成训练器."""

    # ───────────────────────── config ─────────────────────────

    def _get_smart_rollout_config(self):
        """读取 smart_rollout 配置."""
        seg_cfg = self.config.get("smart_rollout", {})
        max_response_length = self.config.data.max_response_length
        n = self.config.actor_rollout_ref.rollout.n

        l_min = seg_cfg.get("l_min", 64)
        l_max = seg_cfg.get("l_max", max_response_length)
        min_train_groups = seg_cfg.get("min_train_groups", 64)

        target_completions = seg_cfg.get("target_completions", n * min_train_groups)
        over_provision_ratio = seg_cfg.get("over_provision_ratio", 2.0)

        target_finish_rate = seg_cfg.get("target_finish_rate", 0.6)
        seg1_len_init = seg_cfg.get("seg1_len_init", max_response_length // 4)
        ema_alpha = seg_cfg.get("ema_alpha", 0.3)

        # 阶段 A: GRESO 前移
        greso_window = seg_cfg.get("greso_window", 5)
        greso_min_history = seg_cfg.get("greso_min_history", 3)
        greso_pre_filter = seg_cfg.get("greso_pre_filter", True)
        greso_probe_interval = seg_cfg.get("greso_probe_interval", 5)

        # 阶段 B: seg1 后分诊
        triage_enabled = seg_cfg.get("triage_enabled", True)
        triage_symmetric = seg_cfg.get("triage_symmetric", False)  # True=对称丢弃(全对全错都丢), False=非对称(保护全错)
        triage_min_finished = seg_cfg.get("triage_min_finished", 6)
        triage_max_skip_ratio = seg_cfg.get("triage_max_skip_ratio", 0.3)

        # 阶段 C: 训练前 DAPO 过滤
        dapo_filter = seg_cfg.get("dapo_filter", True)

        # staleness 上限
        max_continuation_rounds = seg_cfg.get("max_continuation_rounds", 4)

        # DMMPTs
        dmmpts_enabled = seg_cfg.get("dmmpts_enabled", False)
        dmmpts_threshold = seg_cfg.get("dmmpts_threshold", 0.99)
        dmmpts_entropy_threshold = seg_cfg.get("dmmpts_entropy_threshold", 0.2)

        return {
            "l_min": l_min,
            "l_max": l_max,
            "min_train_groups": min_train_groups,
            "max_response_length": max_response_length,
            "target_completions": target_completions,
            "over_provision_ratio": over_provision_ratio,
            "target_finish_rate": target_finish_rate,
            "seg1_len_init": seg1_len_init,
            "ema_alpha": ema_alpha,
            "greso_window": greso_window,
            "greso_min_history": greso_min_history,
            "greso_pre_filter": greso_pre_filter,
            "greso_probe_interval": greso_probe_interval,
            "triage_enabled": triage_enabled,
            "triage_symmetric": triage_symmetric,
            "triage_min_finished": triage_min_finished,
            "triage_max_skip_ratio": triage_max_skip_ratio,
            "dapo_filter": dapo_filter,
            "max_continuation_rounds": max_continuation_rounds,
            "dmmpts_enabled": dmmpts_enabled,
            "dmmpts_threshold": dmmpts_threshold,
            "dmmpts_entropy_threshold": dmmpts_entropy_threshold,
        }

    # ───────────────────────── adaptive seg1_len ─────────────────────────

    def _update_seg1_len(self, current_seg1_len, actual_finish_rate,
                          target_finish_rate, ema_alpha, l_min, l_max):
        """EMA 自适应调节 seg1_len."""
        tolerance = 0.05
        if actual_finish_rate > target_finish_rate + tolerance:
            adjustment = 1.0 - ema_alpha * (actual_finish_rate - target_finish_rate)
        elif actual_finish_rate < target_finish_rate - tolerance:
            adjustment = 1.0 + ema_alpha * (target_finish_rate - actual_finish_rate)
        else:
            adjustment = 1.0
        new_len = int(current_seg1_len * adjustment)
        return max(l_min, min(l_max, new_len))

    # ───────────────────────── GRESO 相关 ─────────────────────────

    def _greso_is_zero_variance(self, prompt_key, reward_history, greso_min_history):
        """判断 prompt 是否为零方差（历史上全对或全错）."""
        history = reward_history.get(prompt_key)
        if history is None or len(history) < greso_min_history:
            return False
        recent = list(history)
        all_correct = all(r >= 1.0 for r in recent)
        all_wrong = all(r <= 0.0 for r in recent)
        return all_correct or all_wrong

    def _greso_update_history_by_keys(self, trained_batch, train_prompt_keys,
                                       reward_history, greso_window, n):
        """训练后更新 GRESO 历史记录."""
        scores = trained_batch.batch.get("token_level_scores", None)
        if scores is None:
            return
        if hasattr(scores, "cpu"):
            scores = scores.cpu()
        sample_rewards = scores.max(dim=-1).values.tolist()
        for gi, prompt_key in enumerate(train_prompt_keys):
            group_rewards = sample_rewards[gi * n: (gi + 1) * n]
            avg_reward = sum(group_rewards) / len(group_rewards) if group_rewards else 0.0
            if prompt_key not in reward_history:
                reward_history[prompt_key] = deque(maxlen=greso_window)
            reward_history[prompt_key].append(avg_reward)

    # ───────────────────────── 阶段 A: GRESO 生成前过滤 ─────────────────────────

    def _pre_generation_filter(self, prompt_uids, batch_info, n,
                                reward_history, greso_min_history,
                                greso_skip_counter, greso_probe_interval):
        """生成前过滤：查 GRESO 历史，跳过零方差 prompt，不发给 vLLM.

        Args:
            prompt_uids: 本批次所有 prompt_uid 列表
            batch_info: 包含 gen_batch, batch_repeated, total_samples, prompt_uids
            n: 每个 prompt 的 rollout 数
            reward_history: GRESO 历史
            greso_min_history: 最小历史深度
            greso_skip_counter: dict[prompt_key -> int]，记录每个 prompt 被连续跳过的次数
            greso_probe_interval: 跳过 N 次后强制生成一次

        Returns:
            filtered_batch_info: 过滤后的 batch_info（仅保留要生成的样本）
            skipped_count: 被跳过的 prompt 数量（非样本数）
        """
        # 每个 prompt 对应 n 条样本，prompt_uids 是样本级别的
        # 需要按 prompt group 判断
        unique_puids = []
        seen = set()
        for puid in prompt_uids:
            if puid not in seen:
                unique_puids.append(puid)
                seen.add(puid)

        keep_indices = []
        skipped = 0

        for puid in unique_puids:
            # 找到这个 prompt 在 batch 中的样本索引（连续 n 个）
            start_idx = prompt_uids.index(puid)
            indices = list(range(start_idx, start_idx + n))

            # 获取 prompt_key
            # 生成前 gen_batch.batch 没有 tensor（input_ids 等），
            # 但 gen_batch.non_tensor_batch 在 async mode 下有 prompt/raw_prompt 等文本字段
            gen_ntb = batch_info["gen_batch"].non_tensor_batch
            if "raw_prompt" in gen_ntb:
                prompt_key = str(gen_ntb["raw_prompt"][start_idx])
            elif "prompt" in gen_ntb:
                prompt_key = str(gen_ntb["prompt"][start_idx])
            else:
                # fallback: 用 prompt_uid（跨 epoch 不稳定但不会崩）
                prompt_key = puid

            if self._greso_is_zero_variance(prompt_key, reward_history, greso_min_history):
                # 检查是否需要强制试探
                skip_count = greso_skip_counter.get(prompt_key, 0)
                if skip_count < greso_probe_interval:
                    greso_skip_counter[prompt_key] = skip_count + 1
                    skipped += 1
                    continue
                else:
                    # 达到试探间隔，强制生成一次
                    greso_skip_counter[prompt_key] = 0

            keep_indices.extend(indices)

        if skipped == 0:
            return batch_info, 0

        if not keep_indices:
            return None, skipped

        # 构建过滤后的 batch_info
        keep_indices_tensor = torch.tensor(keep_indices, dtype=torch.long)
        filtered_batch_info = {
            "gen_batch": batch_info["gen_batch"][keep_indices_tensor],
            "batch_repeated": batch_info["batch_repeated"][keep_indices_tensor],
            "total_samples": len(keep_indices),
            "prompt_uids": [batch_info["prompt_uids"][i] for i in keep_indices],
        }
        return filtered_batch_info, skipped

    # ───────────────────────── 阶段 B: seg1 后中途分诊 ─────────────────────────

    def _quick_reward_check(self, response_ids, non_tensor_data):
        """对已完成的 response 做轻量 reward 判断.

        对数学题：解码 response，检查 \\boxed{} 中的答案是否正确。
        返回 1.0（正确）或 0.0（错误）。None 表示无法判断。

        ground_truth 存储路径：non_tensor_data["reward_model"]["ground_truth"]
        （与 verl ray_trainer.py 中 compute_reward 的取法一致）
        """
        try:
            response_text = self.tokenizer.decode(response_ids, skip_special_tokens=True)

            # 尝试多个路径获取 ground_truth
            ground_truth = None
            reward_model_info = non_tensor_data.get("reward_model", None)
            if isinstance(reward_model_info, dict):
                ground_truth = reward_model_info.get("ground_truth", None)
            if ground_truth is None:
                extra_info = non_tensor_data.get("extra_info", None)
                if isinstance(extra_info, dict):
                    ground_truth = extra_info.get("answer", None)
            if ground_truth is None:
                return None

            # 根据 data_source 选择合适的 reward 函数
            data_source = non_tensor_data.get("data_source", "")
            if "gsm8k" in str(data_source).lower():
                from verl.utils.reward_score.gsm8k import compute_score
            else:
                from verl.utils.reward_score.math_reward import compute_score
            return compute_score(response_text, str(ground_truth))
        except Exception:
            return None

    def _triage_after_seg1(self, experience_pool, unfinished_pool, n,
                            triage_min_finished, triage_max_skip_ratio,
                            reward_history=None, greso_min_history=2,
                            triage_symmetric=False):
        """seg1 后对每个 GRPO group 做非对称中途分诊.

        核心设计 — 非对称分诊（Asymmetric Triage）：
          - 全对 → 安全 early exit：模型已掌握此题，剩余 response 无论对错
            都不会产生大 advantage，杀掉节省算力。
          - 全错 → 谨慎处理：剩余正在生成的长尾 response 可能正在做深度 CoT，
            是"顿悟"的唯一希望。该 1/n 正确答案的 advantage 最大，
            是推动模型跨越能力边界的核心梯度。
            只有当 GRESO 历史证明该 prompt 过去也全错（超出模型能力）时才杀掉。

        Args:
            experience_pool: {prompt_uid -> [state_dict, ...]}
            unfinished_pool: {uid -> state_dict}
            n: 每个 prompt 的 rollout 数
            triage_min_finished: 分诊所需最少已完成 response 数
            triage_max_skip_ratio: 每步最多跳过比例
            reward_history: GRESO 历史（用于全错组的二次确认）
            greso_min_history: GRESO 最小历史深度

        Returns:
            triage_skipped: 被跳过的 group 数
            triage_high_value: 被标记为高价值的 group 数
        """
        # 建立 prompt_uid → unfinished uids 的映射
        unfinished_by_prompt = defaultdict(list)
        for uid, state in unfinished_pool.items():
            unfinished_by_prompt[state["prompt_uid"]].append(uid)

        # 找出有部分完成的 group
        candidate_puids = []
        for puid, finished_states in experience_pool.items():
            n_finished = len(finished_states)
            n_unfinished = len(unfinished_by_prompt.get(puid, []))
            if n_finished >= triage_min_finished and n_unfinished > 0:
                candidate_puids.append(puid)

        if not candidate_puids:
            return 0, 0

        # 限制跳过数量（安全阀）
        max_skip = max(1, int(len(candidate_puids) * triage_max_skip_ratio))

        triage_skipped = 0
        triage_high_value = 0

        for puid in candidate_puids:
            if triage_skipped >= max_skip:
                break

            finished_states = experience_pool[puid]
            rewards = []
            for state in finished_states:
                r = self._quick_reward_check(
                    state["accumulated_ids"],
                    state["non_tensor_data"],
                )
                if r is not None:
                    rewards.append(r)

            if len(rewards) < triage_min_finished:
                continue

            all_correct = all(r >= 1.0 for r in rewards)
            all_wrong = all(r <= 0.0 for r in rewards)

            if all_correct:
                # ── 全对 early exit（安全）──
                # 模型已完全掌握此题，剩余 response 无高价值 advantage
                uids_to_remove = unfinished_by_prompt.get(puid, [])
                for uid in uids_to_remove:
                    if uid in unfinished_pool:
                        del unfinished_pool[uid]
                del experience_pool[puid]
                triage_skipped += 1

            elif all_wrong:
                # ── 全错 early exit ──
                # triage_symmetric=True: 对称模式，全错直接丢弃（消融对照）
                # triage_symmetric=False: 非对称模式，保护 Eureka 顿悟机会，
                #   只有当 GRESO 历史也证明此 prompt 过去连续全错时才允许杀掉长尾。
                if triage_symmetric:
                    should_kill = True
                else:
                    should_kill = False
                    if reward_history is not None:
                        pk = finished_states[0].get("prompt_text")
                        if pk and pk in reward_history:
                            history = list(reward_history[pk])
                            if (len(history) >= greso_min_history
                                    and all(r <= 0.0 for r in history)):
                                should_kill = True

                if should_kill:
                    uids_to_remove = unfinished_by_prompt.get(puid, [])
                    for uid in uids_to_remove:
                        if uid in unfinished_pool:
                            del unfinished_pool[uid]
                    del experience_pool[puid]
                    triage_skipped += 1
                else:
                    # 保留长尾：这是潜在的高价值顿悟组
                    triage_high_value += 1
            else:
                triage_high_value += 1

        return triage_skipped, triage_high_value

    # ───────────────────────── 阶段 C: 训练前 DAPO 过滤 ─────────────────────────

    def _dapo_filter_groups(self, complete_puids, experience_pool, n):
        """训练前过滤：对完整 group 做完整 reward 判断，跳过零方差组.

        Returns:
            kept_puids: 保留训练的 puid 列表
            filtered_count: 被过滤掉的 group 数
        """
        kept = []
        filtered = 0

        for puid in complete_puids:
            group = experience_pool[puid]
            rewards = []
            for state in group:
                r = self._quick_reward_check(
                    state["accumulated_ids"],
                    state["non_tensor_data"],
                )
                if r is not None:
                    rewards.append(r)

            if len(rewards) >= n:
                all_correct = all(r >= 1.0 for r in rewards)
                all_wrong = all(r <= 0.0 for r in rewards)
                if all_correct or all_wrong:
                    filtered += 1
                    # 虽然过滤掉不训练，但仍然更新 GRESO 历史
                    # （在调用处处理）
                    continue

            kept.append(puid)

        return kept, filtered

    # ───────────────────────── staleness 上限 ─────────────────────────

    def _enforce_staleness_limit(self, unfinished_pool, experience_pool,
                                  max_continuation_rounds, max_response_length):
        """强制截断续生超过 max_continuation_rounds 轮的样本.

        Returns:
            truncated_count: 被截断的样本数
        """
        to_truncate = []
        for uid, state in unfinished_pool.items():
            if state["seg_count"] >= max_continuation_rounds:
                to_truncate.append(uid)

        for uid in to_truncate:
            state = unfinished_pool[uid]
            state["accumulated_ids"] = state["accumulated_ids"][:max_response_length]
            state["finished"] = True
            experience_pool.setdefault(state["prompt_uid"], []).append(state)
            del unfinished_pool[uid]

        return len(to_truncate)

    # ───────────────────────── DMMPTs ─────────────────────────

    def _apply_dmmpts_mask(self, train_batch, dmmpts_threshold, dmmpts_entropy_threshold):
        """DMMPTs: mask 掉正奖励样本中高置信度 token 的 loss.

        修改 train_batch 中的 loss_mask（或 response_mask），
        对正奖励样本中模型预测概率 > threshold 的 token 置零。

        Returns:
            masked_token_count: 被 mask 掉的 token 数
        """
        old_log_probs = train_batch.batch.get("old_log_probs", None)
        scores = train_batch.batch.get("token_level_scores", None)
        response_mask = train_batch.batch.get("response_mask", None)

        if old_log_probs is None or scores is None or response_mask is None:
            return 0

        # 计算每个样本的 reward（outcome reward = scores 的最大值）
        sample_rewards = scores.max(dim=-1).values  # [batch_size]

        # 计算每个 token 的概率
        token_probs = old_log_probs.exp()  # [batch_size, seq_len]

        # 计算每个样本的 per-token 熵
        # entropy ≈ -sum(p * log(p)) / num_tokens
        token_entropy = -(token_probs * old_log_probs) * response_mask
        sample_entropy = token_entropy.sum(dim=-1) / response_mask.sum(dim=-1).clamp(min=1)

        # 对正奖励 + 低熵样本中的高置信度 token 做 mask
        positive_reward = (sample_rewards > 0).unsqueeze(-1)  # [batch_size, 1]
        low_entropy = (sample_entropy < dmmpts_entropy_threshold).unsqueeze(-1)  # [batch_size, 1]
        high_confidence = (token_probs > dmmpts_threshold)  # [batch_size, seq_len]

        dmmpts_mask = positive_reward & low_entropy & high_confidence & response_mask.bool()
        masked_count = dmmpts_mask.sum().item()

        # 将这些 token 从 response_mask 中移除
        train_batch.batch["response_mask"] = response_mask * (~dmmpts_mask).float()

        return int(masked_count)

    # ───────────────────────── seg1 results override ─────────────────────────

    def _process_seg1_results(self, seg1_output, batch_info, seg_len, n,
                               unfinished_pool, experience_pool):
        """重写父类方法：在 state 中额外存 prompt_text，用于 GRESO key 统一."""
        total_samples = batch_info["total_samples"]
        batch_repeated = batch_info["batch_repeated"]
        prompt_uids = batch_info["prompt_uids"]
        gen_ntb = batch_info["gen_batch"].non_tensor_batch

        prompt_length = seg1_output.batch["prompts"].shape[1]
        seg1_finished = 0
        seg1_lengths = []

        for i in range(total_samples):
            prompts_i = seg1_output.batch["prompts"][i]
            attn_prompt = seg1_output.batch["attention_mask"][i][:prompt_length]
            raw_prompt_ids = prompts_i[attn_prompt.bool()].tolist()

            attn_resp = seg1_output.batch["attention_mask"][i][prompt_length:]
            actual_len = int(attn_resp.sum().item())
            accumulated_ids = seg1_output.batch["responses"][i][:actual_len].tolist()
            seg1_lengths.append(actual_len)

            finished = actual_len < seg_len
            if finished:
                seg1_finished += 1

            # 获取 prompt_text 用于 GRESO key
            if "raw_prompt" in gen_ntb:
                prompt_text = str(gen_ntb["raw_prompt"][i])
            elif "prompt" in gen_ntb:
                prompt_text = str(gen_ntb["prompt"][i])
            else:
                prompt_text = None

            uid = str(uuid.uuid4())
            state = {
                "uid": uid,
                "prompt_uid": prompt_uids[i],
                "group_idx": i % n,
                "raw_prompt_ids": raw_prompt_ids,
                "accumulated_ids": accumulated_ids,
                "non_tensor_data": {
                    k: batch_repeated.non_tensor_batch[k][i]
                    for k in batch_repeated.non_tensor_batch
                },
                "prompt_text": prompt_text,
                "seg_count": 1,
                "finished": finished,
            }

            if finished:
                experience_pool.setdefault(prompt_uids[i], []).append(state)
            else:
                unfinished_pool[uid] = state

        return seg1_finished, seg1_lengths

    # ───────────────────────── continuation override ─────────────────────────

    def _process_continuation_results_smart(self, cont_futures, seg_len, max_response_length,
                                             unfinished_pool, experience_pool):
        """处理续生结果（无固定 segment 数限制）."""
        newly_finished = []
        new_eos = 0
        new_max = 0
        cont_new_token_lengths = []
        cont_accumulated_lengths = []

        for uid, future in cont_futures.items():
            output = ray.get(future)
            new_tokens = list(output.token_ids)
            state = unfinished_pool[uid]
            state["accumulated_ids"].extend(new_tokens)
            state["seg_count"] += 1
            cont_new_token_lengths.append(len(new_tokens))
            cont_accumulated_lengths.append(len(state["accumulated_ids"]))

            hit_eos = len(new_tokens) < seg_len
            hit_max = len(state["accumulated_ids"]) >= max_response_length

            if hit_eos or hit_max:
                state["accumulated_ids"] = state["accumulated_ids"][:max_response_length]
                state["finished"] = True
                experience_pool.setdefault(state["prompt_uid"], []).append(state)
                newly_finished.append(uid)
                if hit_eos:
                    new_eos += 1
                else:
                    new_max += 1

        for uid in newly_finished:
            del unfinished_pool[uid]

        return len(newly_finished), new_eos, new_max, cont_new_token_lengths, cont_accumulated_lengths

    # ───────────────────────── main loop ─────────────────────────

    def fit(self):
        """Smart Rollout: 三阶段渐进式过滤训练主循环."""
        from omegaconf import OmegaConf
        from verl.utils.tracking import Tracking

        logger = Tracking(
            project_name=self.config.trainer.project_name,
            experiment_name=self.config.trainer.experiment_name,
            default_backend=self.config.trainer.logger,
            config=OmegaConf.to_container(self.config, resolve=True),
        )

        cfg = self._get_smart_rollout_config()
        l_min = cfg["l_min"]
        l_max = cfg["l_max"]
        max_response_length = cfg["max_response_length"]
        min_train_groups = cfg["min_train_groups"]
        target_completions = cfg["target_completions"]
        over_provision_ratio = cfg["over_provision_ratio"]
        target_finish_rate = cfg["target_finish_rate"]
        ema_alpha = cfg["ema_alpha"]
        n = self.config.actor_rollout_ref.rollout.n
        greso_window = cfg["greso_window"]
        greso_min_history = cfg["greso_min_history"]
        greso_pre_filter = cfg["greso_pre_filter"]
        greso_probe_interval = cfg["greso_probe_interval"]
        triage_enabled = cfg["triage_enabled"]
        triage_symmetric = cfg["triage_symmetric"]
        triage_min_finished = cfg["triage_min_finished"]
        triage_max_skip_ratio = cfg["triage_max_skip_ratio"]
        dapo_filter = cfg["dapo_filter"]
        max_continuation_rounds = cfg["max_continuation_rounds"]
        dmmpts_enabled = cfg["dmmpts_enabled"]
        dmmpts_threshold = cfg["dmmpts_threshold"]
        dmmpts_entropy_threshold = cfg["dmmpts_entropy_threshold"]

        n_dispatch = int(target_completions * over_provision_ratio)
        seg1_len = cfg["seg1_len_init"]
        cont_len = seg1_len

        print(f"[Smart Rollout] 配置: "
              f"target_completions={target_completions}, over_provision_ratio={over_provision_ratio}, "
              f"n_dispatch={n_dispatch}, seg1_len_init={seg1_len}, "
              f"target_finish_rate={target_finish_rate}, ema_alpha={ema_alpha}, "
              f"l_min={l_min}, l_max={l_max}, n={n}, min_train_groups={min_train_groups}")
        print(f"[Smart Rollout] 过滤配置: "
              f"greso_pre_filter={greso_pre_filter}, greso_window={greso_window}, "
              f"greso_min_history={greso_min_history}, greso_probe_interval={greso_probe_interval}, "
              f"triage_enabled={triage_enabled}, triage_min_finished={triage_min_finished}, "
              f"triage_max_skip_ratio={triage_max_skip_ratio}, "
              f"dapo_filter={dapo_filter}, max_continuation_rounds={max_continuation_rounds}, "
              f"dmmpts_enabled={dmmpts_enabled}")

        self.global_steps = 0
        self._load_checkpoint()

        if self.val_reward_fn is not None and self.config.trainer.get("val_before_train", True):
            val_metrics = self._validate()
            pprint(f"Initial validation metrics: {val_metrics}")
            logger.log(data=val_metrics, step=self.global_steps)
            if self.config.trainer.get("val_only", False):
                return

        progress_bar = tqdm(
            total=self.total_training_steps, initial=self.global_steps,
            desc="Smart Rollout Pipeline",
        )
        self.global_steps += 1
        self.max_steps_duration = 0

        prompt_length = self.config.data.max_prompt_length
        pad_token_id = self.tokenizer.pad_token_id or 0

        # ── Cross-step pipeline state ──
        unfinished_pool = {}
        experience_pool = {}
        batch_counter = 0
        gen_time_accum = 0.0
        reward_history = {}           # GRESO 历史
        greso_skip_counter = {}       # 阶段 A 试探计数器
        leftover_batch_info = None    # 数据缓存

        # 累计统计
        total_greso_pre_skipped = 0   # 阶段 A 跳过的 prompt 数
        total_triage_skipped = 0      # 阶段 B 跳过的 group 数
        total_triage_high_value = 0   # 阶段 B 高价值 group 数
        total_dapo_filtered = 0       # 阶段 C 过滤的 group 数
        total_staleness_truncated = 0 # staleness 截断数
        total_dmmpts_masked = 0       # DMMPTs mask token 数

        # 本训练步内生成统计（跨 pipeline steps 累计，训练时清零）
        step_tokens_generated = 0     # 本训练步内生成的总 token 数
        step_groups_generated = 0     # 本训练步内生成的总 group 数（含过滤的）
        step_pipeline_steps = 0       # 本训练步内的 pipeline step 数
        step_triage_skipped = 0       # 本训练步内阶段 B 跳过的 group 数
        step_dapo_filtered = 0        # 本训练步内阶段 C 过滤的 group 数
        # 全局累计
        grand_total_tokens_generated = 0  # 全部训练步总生成 token 数
        grand_total_groups_generated = 0  # 全部训练步总生成 group 数
        grand_total_groups_trained = 0    # 全部训练步总训练 group 数

        dataloader_iter = iter(self.train_dataloader)
        current_epoch = 0
        pipeline_step = 0

        while self.global_steps <= self.total_training_steps:
            pipeline_step += 1
            triage_skipped = 0
            triage_high_value = 0

            # ═══════════════════════════════════════════════════════
            # Phase 1: 分配样本
            # ═══════════════════════════════════════════════════════
            n_cont = min(len(unfinished_pool), n_dispatch)
            n_inject_needed = n_dispatch - n_cont

            num_workers = len(self.async_rollout_manager.agent_loop_workers)
            n_inject_needed = (n_inject_needed // num_workers) * num_workers
            n_inject_needed = max(0, n_inject_needed)

            # 获取新样本
            new_batch_infos = []
            n_collected = 0
            if leftover_batch_info is not None and n_inject_needed > 0:
                new_batch_infos.append(leftover_batch_info)
                n_collected += leftover_batch_info["total_samples"]
                leftover_batch_info = None

            while n_collected < n_inject_needed:
                try:
                    batch_dict = next(dataloader_iter)
                    info = self._prepare_new_batch(batch_dict, batch_counter, n)
                    batch_counter += 1
                    new_batch_infos.append(info)
                    n_collected += info["total_samples"]
                except StopIteration:
                    current_epoch += 1
                    if current_epoch < self.config.trainer.total_epochs:
                        dataloader_iter = iter(self.train_dataloader)
                    else:
                        break

            # 合并
            if new_batch_infos:
                if len(new_batch_infos) == 1:
                    new_batch_info = new_batch_infos[0]
                else:
                    ref_meta = new_batch_infos[-1]["gen_batch"].meta_info
                    for b in new_batch_infos:
                        b["gen_batch"].meta_info = ref_meta
                        b["batch_repeated"].meta_info = ref_meta
                    new_batch_info = {
                        "gen_batch": DataProto.concat([b["gen_batch"] for b in new_batch_infos]),
                        "batch_repeated": DataProto.concat([b["batch_repeated"] for b in new_batch_infos]),
                        "total_samples": sum(b["total_samples"] for b in new_batch_infos),
                        "prompt_uids": sum([b["prompt_uids"] for b in new_batch_infos], []),
                    }

                # Trim
                n_inject = min(new_batch_info["total_samples"], n_inject_needed)
                if n_inject < new_batch_info["total_samples"]:
                    leftover_batch_info = {
                        "gen_batch": new_batch_info["gen_batch"][n_inject:],
                        "batch_repeated": new_batch_info["batch_repeated"][n_inject:],
                        "total_samples": new_batch_info["total_samples"] - n_inject,
                        "prompt_uids": new_batch_info["prompt_uids"][n_inject:],
                    }
                    new_batch_info = {
                        "gen_batch": new_batch_info["gen_batch"][:n_inject],
                        "batch_repeated": new_batch_info["batch_repeated"][:n_inject],
                        "total_samples": n_inject,
                        "prompt_uids": new_batch_info["prompt_uids"][:n_inject],
                    }
                    print(f"[Smart Rollout] 缓存 {leftover_batch_info['total_samples']} 个样本供下次使用")

                # ═══════════════════════════════════════════════════════
                # 阶段 A: GRESO 生成前过滤
                # ═══════════════════════════════════════════════════════
                greso_pre_skipped = 0
                if greso_pre_filter and greso_window > 0 and n_inject > 0:
                    filtered_info, greso_pre_skipped = self._pre_generation_filter(
                        new_batch_info["prompt_uids"], new_batch_info, n,
                        reward_history, greso_min_history,
                        greso_skip_counter, greso_probe_interval,
                    )
                    if greso_pre_skipped > 0:
                        total_greso_pre_skipped += greso_pre_skipped
                        print(f"[Smart Rollout] 阶段A: 生成前跳过 {greso_pre_skipped} 个零方差prompt")
                    if filtered_info is not None:
                        new_batch_info = filtered_info
                        n_inject = new_batch_info["total_samples"]
                    else:
                        new_batch_info = None
                        n_inject = 0
            else:
                new_batch_info = None
                n_inject = 0

            has_new = n_inject > 0
            has_cont = n_cont > 0

            if not has_new and not has_cont:
                complete_puids = [p for p, r in experience_pool.items() if len(r) >= n]
                if not complete_puids:
                    print("[Smart Rollout] 无更多数据，结束训练")
                    break

            print(f"[Smart Rollout] 流水线步 {pipeline_step} | "
                  f"续生={n_cont} cont_len={cont_len} | "
                  f"新注入={n_inject} seg1_len={seg1_len} | "
                  f"n_dispatch={n_dispatch}")

            # ═══════════════════════════════════════════════════════
            # Phase 2: 生成
            # ═══════════════════════════════════════════════════════
            if has_new or has_cont:
                gen_start = time.time()
                self.async_rollout_manager.wake_up()

                # 2a: 新样本 → AgentLoop workers
                seg1_futures = None
                if has_new:
                    gen_batch = new_batch_info["gen_batch"]
                    gen_batch.meta_info["max_tokens"] = seg1_len
                    workers = self.async_rollout_manager.agent_loop_workers
                    chunks = gen_batch.chunk(len(workers))
                    seg1_futures = [
                        worker.generate_sequences.remote(chunk)
                        for worker, chunk in zip(workers, chunks)
                    ]

                # 2b: 续生 → vLLM server
                cont_futures = {}
                if has_cont:
                    sampling_params = self._get_sampling_params_for_continuation(cont_len)
                    server_handles = self.async_rollout_manager.server_handles
                    num_servers = len(server_handles)
                    cont_uids = list(unfinished_pool.keys())[:n_cont]
                    for idx, uid in enumerate(cont_uids):
                        state = unfinished_pool[uid]
                        continuation_ids = state["raw_prompt_ids"] + state["accumulated_ids"]
                        server = server_handles[idx % num_servers]
                        cont_futures[uid] = server.generate.remote(
                            prompt_ids=continuation_ids,
                            sampling_params=sampling_params,
                            request_id=str(uuid.uuid4()),
                        )

                # 收集 seg1 结果
                seg1_finished = 0
                seg1_total = 0
                seg1_lengths = []
                if seg1_futures:
                    seg1_outputs = ray.get(seg1_futures)
                    seg1_output = DataProto.concat(seg1_outputs)
                    seg1_total = n_inject
                    seg1_finished, seg1_lengths = self._process_seg1_results(
                        seg1_output, new_batch_info, seg1_len, n,
                        unfinished_pool, experience_pool,
                    )
                    print(f"[Smart Rollout] 流水线步 {pipeline_step} | Seg1: "
                          f"{seg1_finished}/{seg1_total} 已完成 "
                          f"({seg1_finished * 100 // max(seg1_total, 1)}%)")

                # 收集续生结果
                cont_total = 0
                cont_finished = 0
                cont_new_token_lengths = []
                cont_accumulated_lengths = []
                if cont_futures:
                    cont_total = len(cont_futures)
                    cont_finished, eos_count, max_count, cont_new_token_lengths, cont_accumulated_lengths = \
                        self._process_continuation_results_smart(
                            cont_futures, cont_len, max_response_length,
                            unfinished_pool, experience_pool,
                        )
                    print(f"[Smart Rollout] 流水线步 {pipeline_step} | 续生结果: "
                          f"{cont_finished}/{cont_total} 已完成 "
                          f"(eos={eos_count}, maxlen={max_count}), "
                          f"仍在unfinished_pool中: {len(unfinished_pool)}")

                self.async_rollout_manager.sleep()
                gen_elapsed = time.time() - gen_start
                gen_time_accum += gen_elapsed

                # ═══════════════════════════════════════════════════════
                # 阶段 B: seg1 后中途分诊
                # ═══════════════════════════════════════════════════════
                if triage_enabled:
                    triage_skipped, triage_high_value = self._triage_after_seg1(
                        experience_pool, unfinished_pool, n,
                        triage_min_finished, triage_max_skip_ratio,
                        reward_history=reward_history,
                        greso_min_history=greso_min_history,
                        triage_symmetric=triage_symmetric,
                    )
                    if triage_skipped > 0:
                        total_triage_skipped += triage_skipped
                        total_triage_high_value += triage_high_value
                        step_triage_skipped += triage_skipped
                        print(f"[Smart Rollout] 阶段B: 分诊跳过 {triage_skipped} 个零方差group, "
                              f"高价值 {triage_high_value} 个, "
                              f"unfinished_pool 减至 {len(unfinished_pool)}")

                # staleness 上限
                staleness_truncated = 0
                if max_continuation_rounds > 0:
                    staleness_truncated = self._enforce_staleness_limit(
                        unfinished_pool, experience_pool,
                        max_continuation_rounds, max_response_length,
                    )
                    if staleness_truncated > 0:
                        total_staleness_truncated += staleness_truncated
                        print(f"[Smart Rollout] staleness截断: {staleness_truncated} 个样本 "
                              f"(超过 {max_continuation_rounds} 轮)")

                # EMA 更新 seg1_len
                if seg1_total > 0:
                    actual_finish_rate = seg1_finished / seg1_total
                    seg1_len = self._update_seg1_len(
                        seg1_len, actual_finish_rate,
                        target_finish_rate, ema_alpha, l_min, l_max,
                    )
                    cont_len = seg1_len

                # 流水线步指标
                step_metrics = {
                    "pipe/step": pipeline_step,
                    "pipe/n_cont": n_cont,
                    "pipe/n_inject": n_inject,
                    "pipe/n_dispatch": n_dispatch,
                    "pipe/seg1_len": seg1_len,
                    "pipe/cont_len": cont_len,
                    "pipe/gen_time": gen_elapsed,
                    "pipe/seg1_total": seg1_total,
                    "pipe/seg1_finished": seg1_finished,
                    "pipe/seg1_finish_rate": seg1_finished / seg1_total if seg1_total > 0 else 0,
                    "pipe/cont_total": cont_total,
                    "pipe/cont_finished": cont_finished,
                    "pipe/cont_finish_rate": cont_finished / cont_total if cont_total > 0 else 0,
                    "pipe/unfinished_pool_size": len(unfinished_pool),
                    "pipe/triage_skipped": triage_skipped,
                    "pipe/triage_high_value": triage_high_value,
                    "pipe/staleness_truncated": staleness_truncated,
                    "pipe/greso_pre_skipped": greso_pre_skipped if has_new else 0,
                }
                step_metrics.update(self._length_distribution_metrics(seg1_lengths, "pipe_seg1_len"))
                step_metrics.update(self._length_distribution_metrics(cont_new_token_lengths, "pipe_cont_new_len"))
                step_metrics.update(self._length_distribution_metrics(cont_accumulated_lengths, "pipe_cont_accum_len"))
                unfinished_accum = [len(s["accumulated_ids"]) for s in unfinished_pool.values()]
                step_metrics.update(self._length_distribution_metrics(unfinished_accum, "pipe_unfinished_accum"))
                all_new_tokens = seg1_lengths + cont_new_token_lengths
                total_new_tokens = sum(all_new_tokens)
                step_metrics["pipe/tokens_generated"] = total_new_tokens
                step_metrics["pipe/tokens_per_sec"] = total_new_tokens / gen_elapsed if gen_elapsed > 0 else 0
                logger.log(data=step_metrics, step=pipeline_step)

                # 累计本训练步内的生成统计
                step_tokens_generated += total_new_tokens
                step_groups_generated += (seg1_total + cont_total) // n
                step_pipeline_steps += 1

            # ═══════════════════════════════════════════════════════
            # Phase 3: 训练
            # ═══════════════════════════════════════════════════════
            complete_puids = [p for p, r in experience_pool.items() if len(r) >= n]

            # 阶段 C: 训练前 DAPO 过滤
            dapo_filtered = 0
            dapo_filtered_puids_c = []  # 本轮被阶段 C 过滤的 puid
            if dapo_filter and complete_puids:
                complete_puids, dapo_filtered = self._dapo_filter_groups(
                    complete_puids, experience_pool, n,
                )
                if dapo_filtered > 0:
                    total_dapo_filtered += dapo_filtered
                    step_dapo_filtered += dapo_filtered
                    # 立即清理被过滤的 group（不等到训练时再清理，防止重复过滤和 pool 膨胀）
                    dapo_filtered_puids_c = [p for p, r in experience_pool.items()
                                             if len(r) >= n and p not in complete_puids]
                    for puid in dapo_filtered_puids_c:
                        group = experience_pool[puid]
                        # 更新 GRESO 历史（标记为零方差）
                        if greso_window > 0 and group:
                            pk = group[0].get("prompt_text") or str(tuple(group[0]["raw_prompt_ids"]))
                            if pk not in reward_history:
                                reward_history[pk] = deque(maxlen=greso_window)
                            reward_history[pk].append(1.0)
                        del experience_pool[puid]
                    print(f"[Smart Rollout] 阶段C: 训练前过滤 {dapo_filtered} 个零方差group, "
                          f"保留 {len(complete_puids)} 个, pool已清理")

            should_train = (
                len(complete_puids) >= min_train_groups
                or (len(unfinished_pool) == 0 and len(complete_puids) > 0)
            )

            if should_train:
                metrics = {}
                timing_raw = {}
                train_start = time.time()
                is_last_step = self.global_steps >= self.total_training_steps
                num_train_groups = len(complete_puids)
                num_train_samples = num_train_groups * n

                print(f"[Smart Rollout] 训练步 {self.global_steps}: "
                      f"{num_train_groups} 个group ({num_train_samples} 个样本)")

                with marked_timer("train", timing_raw, color="green"):
                    train_batch = self._assemble_training_batch_from_pool(
                        complete_puids, experience_pool, n,
                        prompt_length, max_response_length, pad_token_id,
                    )
                    self._log_rollout_responses(train_batch, folder_suffix="smart_rollout")

                    # 收集 prompt_keys 用于 GRESO 历史更新
                    train_prompt_keys = []
                    for puid in complete_puids:
                        group = experience_pool[puid]
                        # 用 prompt_text 作为 key（与阶段 A 的 prompt_key 一致）
                        pk = group[0].get("prompt_text") or str(tuple(group[0]["raw_prompt_ids"]))
                        train_prompt_keys.append(pk)

                    # 被 DAPO 过滤的 group 已在阶段 C 中立即清理并更新了 GRESO 历史
                    # 这里只需清理训练过的 group
                    for puid in complete_puids:
                        del experience_pool[puid]

                    # DMMPTs
                    dmmpts_masked = 0
                    if dmmpts_enabled:
                        dmmpts_masked = self._apply_dmmpts_mask(
                            train_batch, dmmpts_threshold, dmmpts_entropy_threshold,
                        )
                        total_dmmpts_masked += dmmpts_masked
                        if dmmpts_masked > 0:
                            print(f"[Smart Rollout] DMMPTs: mask {dmmpts_masked} 个高置信度token")

                    trained_batch = self._do_train_step(train_batch, metrics, timing_raw)

                # GRESO 历史更新（被 DAPO 过滤的 group 已在阶段 C 中更新历史）
                if greso_window > 0:
                    self._greso_update_history_by_keys(
                        trained_batch, train_prompt_keys, reward_history, greso_window, n,
                    )

                # 指标
                metrics.update(compute_data_metrics(batch=trained_batch, use_critic=self.use_critic))

                train_duration = time.time() - train_start
                timing_raw["gen"] = gen_time_accum
                timing_raw["step"] = gen_time_accum + train_duration
                self.max_steps_duration = max(self.max_steps_duration, timing_raw["step"])
                gen_time_accum = 0.0

                n_gpus = self.resource_pool_manager.get_n_gpus()
                metrics.update(compute_timing_metrics(batch=trained_batch, timing_raw=timing_raw))
                metrics.update(compute_throughout_metrics(
                    batch=trained_batch, timing_raw=timing_raw, n_gpus=n_gpus,
                ))

                pool_remaining = sum(len(r) for r in experience_pool.values())

                # 训练 batch 长度分布指标
                train_response_mask = trained_batch.batch.get("response_mask", None)
                if train_response_mask is not None:
                    if hasattr(train_response_mask, 'cpu'):
                        train_response_mask = train_response_mask.cpu()
                    train_lengths = train_response_mask.sum(dim=-1).tolist()
                    metrics.update(self._length_distribution_metrics(train_lengths, "train_resp_len"))
                    actual_segs = [max(1, (l + l_min - 1) // l_min) for l in train_lengths]
                    metrics["train_resp_len/avg_segments_used"] = sum(actual_segs) / len(actual_segs)
                    metrics["train_resp_len/pct_1seg"] = sum(1 for l in train_lengths if l <= l_min) / len(train_lengths)
                    metrics["train_resp_len/pct_sprint"] = sum(1 for l in train_lengths if l > l_max * 0.8) / len(train_lengths)
                    grpo_length_cvs = []
                    for gi in range(0, len(train_lengths), n):
                        group = train_lengths[gi:gi + n]
                        if len(group) >= 2:
                            g_mean = sum(group) / len(group)
                            if g_mean > 0:
                                g_std = (sum((x - g_mean) ** 2 for x in group) / len(group)) ** 0.5
                                grpo_length_cvs.append(g_std / g_mean)
                    if grpo_length_cvs:
                        metrics["train_resp_len/grpo_cv_mean"] = sum(grpo_length_cvs) / len(grpo_length_cvs)
                        metrics["train_resp_len/grpo_cv_max"] = max(grpo_length_cvs)

                # 更新全局累计
                grand_total_tokens_generated += step_tokens_generated
                grand_total_groups_generated += step_groups_generated
                grand_total_groups_trained += num_train_groups

                # 计算 smart_rollout 特有的 throughput/效率指标
                step_time = timing_raw["step"]
                gen_time = timing_raw["gen"]
                train_time = train_duration

                # 生成效率：每秒生成的 token 数（含被过滤的）
                gen_throughput = step_tokens_generated / gen_time if gen_time > 0 else 0
                # 有效训练率：训练的 group 数 / 生成的 group 数
                train_ratio = num_train_groups / step_groups_generated if step_groups_generated > 0 else 0
                # 过滤率：本训练步内 (阶段B + 阶段C) 过滤的 group 占比
                total_filtered_this_step = step_dapo_filtered + step_triage_skipped
                filter_ratio = total_filtered_this_step / (num_train_groups + total_filtered_this_step) if (num_train_groups + total_filtered_this_step) > 0 else 0
                # pipeline steps per training step
                pipeline_steps_per_train = step_pipeline_steps

                timing_str = " | ".join(f"{k}={v:.1f}s" for k, v in timing_raw.items())
                print(f"[Smart Rollout] === 训练步 {self.global_steps} "
                      f"(流水线步={pipeline_step}, 本步{pipeline_steps_per_train}次生成) === "
                      f"groups={num_train_groups} | "
                      f"unfinished={len(unfinished_pool)} | "
                      f"pool剩余={pool_remaining} | "
                      f"{timing_str} | "
                      f"gen_tokens={step_tokens_generated} | "
                      f"gen_tput={gen_throughput:.0f}tok/s | "
                      f"filter_rate={filter_ratio:.1%}")

                metrics.update({
                    "training/global_step": self.global_steps,
                    "training/epoch": current_epoch,
                    # ── smart_rollout 流水线指标 ──
                    "smart_rollout/pipeline_step": pipeline_step,
                    "smart_rollout/pipeline_steps_per_train": pipeline_steps_per_train,
                    "smart_rollout/train_groups": num_train_groups,
                    "smart_rollout/train_samples": num_train_samples,
                    "smart_rollout/unfinished_pool_size": len(unfinished_pool),
                    "smart_rollout/experience_pool_samples": pool_remaining,
                    # ── smart_rollout 配置指标 ──
                    "smart_rollout/n_dispatch": n_dispatch,
                    "smart_rollout/over_provision_ratio": over_provision_ratio,
                    "smart_rollout/seg1_len_adaptive": seg1_len,
                    "smart_rollout/target_finish_rate": target_finish_rate,
                    "smart_rollout/l_min": l_min,
                    "smart_rollout/l_max": l_max,
                    # ── smart_rollout 过滤统计 ──
                    "smart_rollout/greso_tracked_prompts": len(reward_history),
                    "smart_rollout/total_greso_pre_skipped": total_greso_pre_skipped,
                    "smart_rollout/total_triage_skipped": total_triage_skipped,
                    "smart_rollout/total_dapo_filtered": total_dapo_filtered,
                    "smart_rollout/total_staleness_truncated": total_staleness_truncated,
                    "smart_rollout/total_dmmpts_masked": total_dmmpts_masked,
                    "smart_rollout/dapo_filtered_this_step": step_dapo_filtered,
                    "smart_rollout/triage_skipped_this_step": step_triage_skipped,
                    "smart_rollout/dmmpts_masked_this_step": dmmpts_masked if dmmpts_enabled else 0,
                    # ── smart_rollout throughput & 效率指标 ──
                    "smart_rollout/step_time": step_time,
                    "smart_rollout/gen_time": gen_time,
                    "smart_rollout/train_time": train_time,
                    "smart_rollout/gen_time_ratio": gen_time / step_time if step_time > 0 else 0,
                    "smart_rollout/train_time_ratio": train_time / step_time if step_time > 0 else 0,
                    "smart_rollout/tokens_generated": step_tokens_generated,
                    "smart_rollout/gen_throughput": gen_throughput,
                    "smart_rollout/gen_throughput_per_gpu": gen_throughput / n_gpus if n_gpus > 0 else 0,
                    "smart_rollout/groups_generated": step_groups_generated,
                    "smart_rollout/train_ratio": train_ratio,
                    "smart_rollout/filter_ratio": filter_ratio,
                    # ── smart_rollout 全局累计 ──
                    "smart_rollout/grand_total_tokens_generated": grand_total_tokens_generated,
                    "smart_rollout/grand_total_groups_generated": grand_total_groups_generated,
                    "smart_rollout/grand_total_groups_trained": grand_total_groups_trained,
                    "smart_rollout/grand_train_ratio": grand_total_groups_trained / grand_total_groups_generated if grand_total_groups_generated > 0 else 0,
                })

                # 重置本训练步内的累计
                step_tokens_generated = 0
                step_groups_generated = 0
                step_pipeline_steps = 0
                step_triage_skipped = 0
                step_dapo_filtered = 0
                logger.log(data=metrics, step=self.global_steps)
                progress_bar.update(1)

                # Validation
                if (
                    self.val_reward_fn is not None
                    and self.config.trainer.test_freq > 0
                    and (is_last_step or self.global_steps % self.config.trainer.test_freq == 0)
                ):
                    with marked_timer("testing", timing_raw, color="green"):
                        val_metrics = self._validate()
                    metrics.update(val_metrics)
                    logger.log(data=val_metrics, step=self.global_steps)

                # Checkpoint
                if self.config.trainer.save_freq > 0 and (
                    is_last_step or self.global_steps % self.config.trainer.save_freq == 0
                ):
                    with marked_timer("save_checkpoint", timing_raw, color="green"):
                        self._save_checkpoint()

                self.global_steps += 1
                if self.global_steps > self.total_training_steps:
                    break
            else:
                pool_total = sum(len(r) for r in experience_pool.values())
                print(f"[Smart Rollout] 步 {pipeline_step}: 仅生成 | "
                      f"unfinished={len(unfinished_pool)} | "
                      f"pool样本={pool_total} | "
                      f"完整groups={len(complete_puids)} (需要 {min_train_groups})")

        progress_bar.close()
        print(f"[Smart Rollout] 训练完成。")
        print(f"[Smart Rollout] 累计统计: "
              f"阶段A跳过={total_greso_pre_skipped}, "
              f"阶段B跳过={total_triage_skipped}, "
              f"阶段C过滤={total_dapo_filtered}, "
              f"staleness截断={total_staleness_truncated}, "
              f"DMMPTs_masked={total_dmmpts_masked}")
