"""Core GRPO / policy-gradient primitives for CS336 Assignment 5 (Reasoning RL)."""

from __future__ import annotations

from typing import Callable, Literal

import torch
import torch.nn.functional as F
from transformers import PreTrainedTokenizerBase


def tokenize_prompt_and_output(
    prompt_strs: list[str],
    output_strs: list[str],
    tokenizer: PreTrainedTokenizerBase,
) -> dict[str, torch.Tensor]:
    """Tokenize prompt and output strings separately, concatenate without adding
    special tokens, right-pad to the batch max length, shift for causal LM
    scoring, and return `input_ids`, `labels`, and boolean `response_mask`.
    """
    if len(prompt_strs) != len(output_strs):
        raise ValueError(
            f"prompt_strs ({len(prompt_strs)}) and output_strs ({len(output_strs)}) must have the same length."
        )

    pad_token_id = tokenizer.pad_token_id
    if pad_token_id is None:
        pad_token_id = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 0

    prompt_ids_list = [tokenizer.encode(p, add_special_tokens=False) for p in prompt_strs]
    output_ids_list = [tokenizer.encode(o, add_special_tokens=False) for o in output_strs]
    full_ids_list = [p + o for p, o in zip(prompt_ids_list, output_ids_list)]

    batch_size = len(full_ids_list)
    max_len = max(len(ids) for ids in full_ids_list)
    seq_len = max_len - 1

    padded = torch.full((batch_size, max_len), fill_value=pad_token_id, dtype=torch.long)
    response_mask = torch.zeros((batch_size, seq_len), dtype=torch.bool)

    for i, (p_ids, o_ids, full_ids) in enumerate(zip(prompt_ids_list, output_ids_list, full_ids_list)):
        full_len = len(full_ids)
        padded[i, :full_len] = torch.tensor(full_ids, dtype=torch.long)
        # Position k in `labels` corresponds to `full_ids[k + 1]`.
        # It belongs to the response iff len(p_ids) <= k + 1 < len(p_ids) + len(o_ids).
        start = max(0, len(p_ids) - 1)
        end = max(0, full_len - 1)
        if end > start:
            response_mask[i, start:end] = True

    input_ids = padded[:, :-1].contiguous()
    labels = padded[:, 1:].contiguous()

    return {
        "input_ids": input_ids,
        "labels": labels,
        "response_mask": response_mask,
    }


def compute_entropy(logits: torch.Tensor) -> torch.Tensor:
    """Compute per-token Shannon entropy over the vocabulary dimension (last dim)."""
    log_probs = F.log_softmax(logits, dim=-1)
    probs = torch.exp(log_probs)
    return -(probs * log_probs).sum(dim=-1)


def get_response_log_probs(
    model: torch.nn.Module,
    input_ids: torch.Tensor,
    labels: torch.Tensor,
    return_token_entropy: bool = False,
) -> dict[str, torch.Tensor]:
    """Compute per-token conditional log-probabilities log p_theta(x_t | x_<t),
    and optionally per-token next-token distribution entropy.
    """
    logits = model(input_ids).logits
    all_log_probs = F.log_softmax(logits, dim=-1)
    log_probs = torch.gather(all_log_probs, dim=-1, index=labels.unsqueeze(-1)).squeeze(-1)

    result: dict[str, torch.Tensor] = {"log_probs": log_probs}
    if return_token_entropy:
        with torch.no_grad():
            lp_det = all_log_probs.detach()
            result["token_entropy"] = -(torch.exp(lp_det) * lp_det).sum(dim=-1)
    return result


def compute_rollout_rewards(
    reward_fn: Callable[[str, str], dict[str, float]],
    rollout_responses: list[str],
    repeated_ground_truths: list[str],
) -> tuple[torch.Tensor, dict[str, float]]:
    """Score rollout responses against repeated ground truths."""
    if len(rollout_responses) != len(repeated_ground_truths):
        raise ValueError("rollout_responses and repeated_ground_truths must have equal length.")

    rewards: list[float] = []
    format_rewards: list[float] = []
    answer_rewards: list[float] = []

    for response, gt in zip(rollout_responses, repeated_ground_truths):
        scores = reward_fn(response, gt)
        rewards.append(float(scores["reward"]))
        format_rewards.append(float(scores.get("format_reward", 0.0)))
        answer_rewards.append(float(scores.get("answer_reward", scores["reward"])))

    raw_rewards = torch.tensor(rewards, dtype=torch.float32)
    format_tensor = torch.tensor(format_rewards, dtype=torch.float32)
    answer_tensor = torch.tensor(answer_rewards, dtype=torch.float32)

    metadata = {
        "mean_reward": float(raw_rewards.mean().item()) if len(rewards) else 0.0,
        "std_reward": float(raw_rewards.std().item()) if len(rewards) > 1 else 0.0,
        "min_reward": float(raw_rewards.min().item()) if len(rewards) else 0.0,
        "max_reward": float(raw_rewards.max().item()) if len(rewards) else 0.0,
        "mean_format_reward": float(format_tensor.mean().item()) if len(rewards) else 0.0,
        "mean_answer_reward": float(answer_tensor.mean().item()) if len(rewards) else 0.0,
    }
    return raw_rewards, metadata


def compute_group_normalized_rewards(
    raw_rewards: torch.Tensor,
    group_size: int,
    baseline: Literal["mean", "none"] = "mean",
    advantage_eps: float = 1e-6,
    advantage_normalizer: Literal["std", "none", "mean"] = "std",
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute group-relative advantages supporting GRPO, Dr. GRPO, RFT, and MaxRL."""
    if raw_rewards.numel() % group_size != 0:
        raise ValueError(
            f"raw_rewards size ({raw_rewards.numel()}) must be divisible by group_size ({group_size})."
        )

    grouped = raw_rewards.reshape(-1, group_size)
    group_mean = grouped.mean(dim=-1, keepdim=True)
    group_std = grouped.std(dim=-1, keepdim=True)

    if baseline == "mean":
        centered = grouped - group_mean
    elif baseline == "none":
        centered = grouped
    else:
        raise ValueError(f"Unsupported baseline: {baseline!r}")

    if advantage_normalizer == "std":
        advantages = centered / (group_std + advantage_eps)
    elif advantage_normalizer == "mean":
        advantages = centered / (group_mean + advantage_eps)
    elif advantage_normalizer == "none":
        advantages = centered
    else:
        raise ValueError(f"Unsupported advantage_normalizer: {advantage_normalizer!r}")

    advantages = advantages.reshape_as(raw_rewards)
    metadata = {
        "advantage_mean": float(advantages.mean().item()),
        "advantage_std": float(advantages.std().item()) if advantages.numel() > 1 else 0.0,
        "advantage_min": float(advantages.min().item()),
        "advantage_max": float(advantages.max().item()),
        "group_reward_mean": float(group_mean.mean().item()),
        "group_reward_std": float(group_std.mean().item()),
        "frac_zero_advantage": float((advantages == 0).float().mean().item()),
    }
    return advantages, metadata


def compute_policy_gradient_loss(
    raw_rewards_or_advantages: torch.Tensor,
    policy_log_probs: torch.Tensor,
    importance_reweighting_method: Literal["none", "noclip", "grpo", "gspo", "cispo"] = "none",
    old_log_probs: torch.Tensor | None = None,
    cliprange: float | None = None,
    response_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Compute per-token policy-gradient loss (negative surrogate objective).

    Supports:
      - "none": on-policy / naive off-policy policy gradient
      - "noclip": unclipped token-level importance reweighting
      - "grpo": PPO/GRPO clipped token-level importance reweighting
      - "gspo": GSPO clipped sequence-level geometric-mean importance reweighting
      - "cispo": CISPO upper-clipped importance weight in the gradient estimator (Section 7 extension)
    """
    adv = raw_rewards_or_advantages
    if adv.ndim == 1:
        adv = adv.unsqueeze(-1)
    adv = adv.to(device=policy_log_probs.device, dtype=policy_log_probs.dtype)

    if importance_reweighting_method == "none":
        per_token_loss = -adv * policy_log_probs
        return per_token_loss, {}

    if old_log_probs is None:
        raise ValueError(
            f"old_log_probs is required when importance_reweighting_method={importance_reweighting_method!r}."
        )
    old_lp = old_log_probs.to(device=policy_log_probs.device, dtype=policy_log_probs.dtype)

    if importance_reweighting_method == "noclip":
        ratios = torch.exp(policy_log_probs - old_lp)
        per_token_loss = -adv * ratios
        return per_token_loss, {"ratio_mean": ratios.detach().mean()}

    if importance_reweighting_method == "grpo":
        if cliprange is None:
            raise ValueError("cliprange is required when importance_reweighting_method='grpo'.")
        ratios = torch.exp(policy_log_probs - old_lp)
        clipped_ratios = torch.clamp(ratios, 1.0 - cliprange, 1.0 + cliprange)
        unclipped_obj = adv * ratios
        clipped_obj = adv * clipped_ratios
        per_token_loss = -torch.minimum(unclipped_obj, clipped_obj)
        is_clipped = (clipped_obj < unclipped_obj).to(policy_log_probs.dtype)
        return per_token_loss, {
            "is_clipped": is_clipped.detach(),
            "clip_fraction": is_clipped.detach().mean(),
            "ratio_mean": ratios.detach().mean(),
        }

    if importance_reweighting_method == "gspo":
        if cliprange is None:
            raise ValueError("cliprange is required when importance_reweighting_method='gspo'.")
        if response_mask is None:
            raise ValueError("response_mask is required when importance_reweighting_method='gspo'.")
        mask_f = response_mask.to(device=policy_log_probs.device, dtype=policy_log_probs.dtype)
        seq_lens = mask_f.sum(dim=-1, keepdim=True).clamp(min=1.0)
        seq_log_ratio = ((policy_log_probs - old_lp) * mask_f).sum(dim=-1, keepdim=True) / seq_lens
        seq_ratio = torch.exp(seq_log_ratio)
        clipped_seq_ratio = torch.clamp(seq_ratio, 1.0 - cliprange, 1.0 + cliprange)
        unclipped_obj = adv * seq_ratio
        clipped_obj = adv * clipped_seq_ratio
        seq_loss = -torch.minimum(unclipped_obj, clipped_obj)
        per_token_loss = seq_loss.expand_as(policy_log_probs)
        is_clipped = (clipped_obj < unclipped_obj).to(policy_log_probs.dtype).expand_as(policy_log_probs)
        return per_token_loss, {
            "is_clipped": is_clipped.detach(),
            "clip_fraction": is_clipped.detach().mean(),
            "ratio_mean": seq_ratio.detach().mean(),
        }

    if importance_reweighting_method == "cispo":
        # Eq. (61): stopgrad(min(w_t, 1 + eps)) * A * log pi_theta(y_t | x, y_<t)
        if cliprange is None:
            raise ValueError("cliprange is required when importance_reweighting_method='cispo'.")
        with torch.no_grad():
            ratios = torch.exp(policy_log_probs.detach() - old_lp)
            clipped_weights = torch.clamp(ratios, max=1.0 + cliprange)
            is_clipped = (ratios > 1.0 + cliprange).to(policy_log_probs.dtype)
        per_token_loss = -clipped_weights * adv * policy_log_probs
        return per_token_loss, {
            "is_clipped": is_clipped,
            "clip_fraction": is_clipped.mean(),
            "ratio_mean": ratios.mean(),
        }

    raise ValueError(f"Unsupported importance_reweighting_method: {importance_reweighting_method!r}")


def aggregate_loss_across_microbatch(
    per_token_policy_gradient_loss: torch.Tensor,
    mask: torch.Tensor,
    loss_normalization: Literal["sequence", "constant"] = "sequence",
    normalization_constant: int | None = None,
) -> torch.Tensor:
    """Aggregate per-token policy-gradient loss across tokens and sequences."""
    mask_f = mask.to(device=per_token_policy_gradient_loss.device, dtype=per_token_policy_gradient_loss.dtype)

    if loss_normalization == "sequence":
        seq_sums = (per_token_policy_gradient_loss * mask_f).sum(dim=-1)
        seq_lens = mask_f.sum(dim=-1).clamp(min=1.0)
        return (seq_sums / seq_lens).mean()

    if loss_normalization == "constant":
        if normalization_constant is None or normalization_constant <= 0:
            raise ValueError("A positive normalization_constant is required for loss_normalization='constant'.")
        return (per_token_policy_gradient_loss * mask_f).sum() / normalization_constant

    raise ValueError(f"Unsupported loss_normalization: {loss_normalization!r}")


def compute_pass_at_k(raw_rewards: torch.Tensor, group_size: int) -> dict[str, float]:
    """Compute empirical pass@k (for k = 1, 2, 4, group_size) using the first k rollouts."""
    grouped = (raw_rewards.reshape(-1, group_size) > 0).float()
    ks = sorted({k for k in (1, 2, 4, group_size) if 1 <= k <= group_size})
    out: dict[str, float] = {}
    for k in ks:
        out[f"pass@{k}"] = float((grouped[:, :k].max(dim=-1).values).mean().item())
    return out


def grpo_train_step(
    model: torch.nn.Module,
    tokenizer: PreTrainedTokenizerBase,
    optimizer: torch.optim.Optimizer,
    gradient_accumulation_steps: int,
    max_grad_norm: float | None,
    reward_fn: Callable[[str, str], dict[str, float]],
    repeated_prompts: list[str],
    rollout_responses: list[str],
    repeated_ground_truths: list[str],
    group_size: int,
    baseline: Literal["mean", "none"] = "mean",
    advantage_eps: float = 1e-6,
    advantage_normalizer: Literal["std", "none", "mean"] = "std",
    importance_reweighting_method: Literal["none", "noclip", "grpo", "gspo", "cispo"] = "none",
    old_log_probs: torch.Tensor | None = None,
    cliprange: float | None = None,
    loss_normalization: Literal["sequence", "constant"] = "sequence",
    normalization_constant: int | None = None,
    precomputed_advantages: torch.Tensor | None = None,
    precomputed_reward_meta: dict[str, float] | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor | float]]:
    """Run a single optimizer update over a batch of rollouts using gradient accumulation
    and zero-advantage sequence pruning.
    """
    device = next(model.parameters()).device
    total_batch_size = len(repeated_prompts)
    if total_batch_size == 0:
        raise ValueError("repeated_prompts must be non-empty.")

    if precomputed_advantages is None:
        raw_rewards, reward_meta = compute_rollout_rewards(
            reward_fn=reward_fn,
            rollout_responses=rollout_responses,
            repeated_ground_truths=repeated_ground_truths,
        )
        advantages, adv_meta = compute_group_normalized_rewards(
            raw_rewards=raw_rewards,
            group_size=group_size,
            baseline=baseline,
            advantage_eps=advantage_eps,
            advantage_normalizer=advantage_normalizer,
        )
        pass_meta = compute_pass_at_k(raw_rewards, group_size=group_size)
    else:
        advantages = precomputed_advantages.detach().clone()
        reward_meta = dict(precomputed_reward_meta or {})
        adv_meta = {
            "advantage_mean": float(advantages.mean().item()),
            "advantage_std": float(advantages.std().item()) if advantages.numel() > 1 else 0.0,
            "frac_zero_advantage": float((advantages == 0).float().mean().item()),
        }
        pass_meta = {}

    if total_batch_size % gradient_accumulation_steps != 0:
        raise ValueError(
            f"total_batch_size ({total_batch_size}) must be divisible by "
            f"gradient_accumulation_steps ({gradient_accumulation_steps})."
        )
    microbatch_size = total_batch_size // gradient_accumulation_steps

    # Prune zero-advantage sequences to skip wasted forward/backward passes.
    active_indices = [i for i in range(total_batch_size) if advantages[i].item() != 0.0]

    optimizer.zero_grad(set_to_none=True)

    if len(active_indices) == 0:
        zero_loss = torch.tensor(0.0, device=device)
        metadata: dict[str, torch.Tensor | float] = {
            **reward_meta,
            **adv_meta,
            **pass_meta,
            "loss": 0.0,
            "grad_norm": 0.0,
            "token_entropy": 0.0,
            "clip_fraction": 0.0,
            "active_fraction": 0.0,
            "active_microbatches": 0,
        }
        return zero_loss, metadata

    total_loss_scalar = torch.tensor(0.0, device=device)
    entropy_sum = 0.0
    entropy_tokens = 0.0
    clipped_sum = 0.0
    clipped_tokens = 0.0
    ratio_sum = 0.0
    ratio_count = 0

    num_active_microbatches = 0
    for start in range(0, len(active_indices), microbatch_size):
        mb_idx = active_indices[start : start + microbatch_size]
        mb_prompts = [repeated_prompts[i] for i in mb_idx]
        mb_responses = [rollout_responses[i] for i in mb_idx]
        mb_adv = advantages[mb_idx].to(device=device)

        tokenized = tokenize_prompt_and_output(mb_prompts, mb_responses, tokenizer)
        mb_input_ids = tokenized["input_ids"].to(device=device)
        mb_labels = tokenized["labels"].to(device=device)
        mb_mask = tokenized["response_mask"].to(device=device)

        mb_old_log_probs = None
        if old_log_probs is not None:
            mb_seq_len = mb_input_ids.shape[1]
            mb_old_log_probs = old_log_probs[mb_idx, :mb_seq_len].to(device=device)

        scored = get_response_log_probs(
            model=model,
            input_ids=mb_input_ids,
            labels=mb_labels,
            return_token_entropy=True,
        )
        policy_log_probs = scored["log_probs"]
        token_entropy = scored["token_entropy"]

        per_token_loss, pg_meta = compute_policy_gradient_loss(
            raw_rewards_or_advantages=mb_adv,
            policy_log_probs=policy_log_probs,
            importance_reweighting_method=importance_reweighting_method,
            old_log_probs=mb_old_log_probs,
            cliprange=cliprange,
            response_mask=mb_mask,
        )

        mb_loss = aggregate_loss_across_microbatch(
            per_token_policy_gradient_loss=per_token_loss,
            mask=mb_mask,
            loss_normalization=loss_normalization,
            normalization_constant=normalization_constant,
        )
        if loss_normalization == "sequence":
            mb_loss = mb_loss * (len(mb_idx) / total_batch_size)

        mb_loss.backward()
        total_loss_scalar = total_loss_scalar + mb_loss.detach()
        num_active_microbatches += 1

        with torch.no_grad():
            mask_f = mb_mask.float()
            n_tok = float(mask_f.sum().item())
            if n_tok > 0:
                entropy_sum += float((token_entropy.detach().float() * mask_f).sum().item())
                entropy_tokens += n_tok
                if "is_clipped" in pg_meta:
                    clipped_sum += float((pg_meta["is_clipped"].float() * mask_f).sum().item())
                    clipped_tokens += n_tok
            if "ratio_mean" in pg_meta:
                ratio_sum += float(pg_meta["ratio_mean"].item())
                ratio_count += 1

    clip_val = float(max_grad_norm) if max_grad_norm is not None else float("inf")
    grad_norm_tensor = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=clip_val)
    grad_norm = float(grad_norm_tensor.item()) if isinstance(grad_norm_tensor, torch.Tensor) else float(grad_norm_tensor)

    optimizer.step()
    optimizer.zero_grad(set_to_none=True)

    metadata = {
        **reward_meta,
        **adv_meta,
        **pass_meta,
        "loss": float(total_loss_scalar.item()),
        "grad_norm": grad_norm,
        "token_entropy": entropy_sum / entropy_tokens if entropy_tokens > 0 else 0.0,
        "clip_fraction": clipped_sum / clipped_tokens if clipped_tokens > 0 else 0.0,
        "ratio_mean": ratio_sum / ratio_count if ratio_count > 0 else 1.0,
        "active_fraction": len(active_indices) / total_batch_size,
        "active_microbatches": num_active_microbatches,
    }
    return total_loss_scalar, metadata
