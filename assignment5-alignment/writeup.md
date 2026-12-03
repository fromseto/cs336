# CS336 Spring 2026 — Assignment 5: Reasoning RL (Writeup)

**Hardware & Scaled-Down Sweep Disclosure**

> All experiments were run locally on **2 × NVIDIA A100-SXM4-40GB** GPUs (GPU 0: Hugging Face `bfloat16` + FlashAttention-2 policy & `AdamW`; GPU 1: persistent `vLLM 0.19.1` server synced over NCCL via `cs336_alignment/vllm_utils.py`, plus a 12-worker `ProcessPoolExecutor` for exact parallel `drgrpo_grader` scoring).
> - Model & dataset match the handout exactly: **`allenai/OLMo-2-0425-1B`** on **`data/gsm8k/train.jsonl`** (`n_train = 6,400`) and **`data/gsm8k/test.jsonl`** (`n_val = 1,024` during RL; full `1,319` for prompting baselines), `rollout_batch_size = 256`, `group_size = 8`, `temperature = 1.0`, `max_tokens = 512`, `max_grad_norm = 1.0`.
> - As agreed upfront to fit sequential local A100-40GB execution without Modal's 4× parallel `B200:2` containers, sweeps were scaled down cleanly from `4 seeds × 200 steps` to:
>   - **Standard on-policy GRPO (`r1_zero`, `lr=1e-5`):** **3 seeds (`0, 1, 2`) × 140 rollout steps** (eval every 10 steps; achieves **45.64% ± 2.88%** final validation accuracy, and **37.43% ± 8.25%** at step 80).
>   - **All ablation & comparison suites (`lr_sweep`, `prompt_ablation`, `variants_on_policy`, `off_policy`, and Section 7 `offpolicy_cispo`):** **2 seeds (`0, 1`) × 80 rollout steps** (eval every 20 steps; **31 total GRPO runs** + 1 archived 60-step sanity check). All cross-method comparisons are evaluated strictly at the **common step 80** checkpoint.
> - **Unit tests:** All **`19/19`** required tests in `tests/test_grpo.py` (and **`26/26`** across the full repository including the supplement) pass.

---

## Master Results Summary (Main Assignment)

| Suite / Method | Seeds (`n`) | Eval Step | Val Acc (mean ± std) | Per-Seed Acc | Val Format | Avg Len (tok) | Final Entropy | Mean Grad Norm | Mean Clip Frac | Mean Wall Time |
|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|
| `standard_on_policy` (`r1_zero`, `1e-5`) | 3 | 140 | **45.64% ± 2.88%** | 42.7%, 48.4%, 45.8% | 95.1% | 147.9 | 0.131 | 0.79 | 0.00% | 1,004 s |
| `standard_on_policy` (`r1_zero`, `1e-5`) | 3 | 80 | 37.43% ± 8.25% | 28.1%, 40.3%, 43.8% | 92.1% | 131.9 | 0.189 | 0.62 | 0.00% | 508 s |
| `lr_sweep / lr = 3e-6` | 2 | 80 | 0.24% ± 0.07% | 0.2%, 0.3% | 63.4% | 94.2 | 0.000 | 0.05 | 0.00% | 306 s |
| `lr_sweep / lr = 3e-5` | 2 | 80 | 25.20% ± 27.76% | 5.6%, 44.8% | 98.7% | 116.1 | 0.161 | 0.46 | 0.00% | 466 s |
| `lr_sweep / lr = 1e-4` | 2 | 80 | 0.00% ± 0.00% | 0.0%, 0.0% | 0.0% | 462.0 | 0.000 | 0.00 | 0.00% | 643 s |
| `prompt / question_only` (0-shot) | 2 | 80 | 3.12% ± 0.55% | 2.7%, 3.5% | 63.7% | 140.1 | 0.988 | 0.57 | 0.00% | 449 s |
| `prompt / r1_zero_three_shot` (3-shot) | 2 | 80 | **47.51% ± 1.73%** | 46.3%, 48.7% | 92.8% | 135.0 | 0.161 | 0.63 | 0.00% | 919 s |
| `variant / GRPO_constant` | 2 | 80 | 40.67% ± 2.42% | 39.0%, 42.4% | 92.9% | 129.4 | 0.128 | 0.14 | 0.00% | 504 s |
| `variant / Dr_GRPO` | 2 | 80 | **40.77% ± 1.59%** | 39.6%, 41.9% | 94.2% | 117.4 | 0.113 | 0.06 | 0.00% | 487 s |
| `variant / RFT` | 2 | 80 | 37.26% ± 2.28% | 35.6%, 38.9% | 95.1% | 128.5 | 0.189 | 0.05 | 0.00% | **380 s** |
| `variant / MaxRL` | 2 | 80 | 39.36% ± 0.55% | 39.0%, 39.7% | 95.1% | 117.9 | 0.162 | 0.22 | 0.00% | 455 s |
| `offpolicy / naive` (`none`) | 2 | 80 | **44.48% ± 5.87%** | 40.3%, 48.6% | 94.7% | 154.8 | 0.097 | 3.36 | 0.00% | 564 s |
| `offpolicy / noclip` (`noclip`) | 2 | 80 | 39.99% ± 8.08% | 34.3%, 45.7% | 92.3% | 127.7 | 0.087 | 3.93 | 0.00% | 844 s |
| `offpolicy / clip` (`grpo`, ε=0.2) | 2 | 80 | 40.82% ± 9.12% | 34.4%, 47.3% | 91.9% | 116.2 | 0.170 | 2.68 | 0.78% | 860 s |
| `offpolicy / gspo` (`gspo`, ε=3e-4) | 2 | 80 | 43.51% ± 1.86% | 42.2%, 44.8% | **96.7%** | 117.4 | **0.223** | **1.87** | **23.51%** | 857 s |
| `custom / offpolicy_cispo` (ε=0.2) | 2 | 80 | **41.50% ± 0.00%** | 41.5%, 41.5% | 91.7% | 142.4 | 0.137 | 2.37 | 0.69% | 807 s |

---

## Section 3 — Prompting Baselines

### Problem (`prompting_baselines`): Run `OLMo-2-0425-1B` on GSM8K

Script: `scripts/eval_prompting_baselines.py` (outputs saved under `results/main/prompting_baselines/`). Evaluated on all **`1,319`** GSM8K test examples (`temperature=1.0`, `top_p=1.0`, `max_tokens=512`, `seed=0`; `stop=["</answer>"]` with `include_stop_str_in_output=True` for `r1_zero` and `r1_zero_three_shot`, no stop string for `question_only`).

| Prompt | Reward Fn | Cat 1 (fmt=1, cor=1) | Cat 2 (fmt=1, cor=0) | Cat 3 (fmt=0, cor=0) | Format Rate | Accuracy | Avg Tokens | Throughput |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `question_only` (0-shot) | `question_only_reward_fn` | 2 | 236 | 1,081 | 18.04% | **0.15%** | 264.15 | 58.72 ex/s |
| `r1_zero` (0-shot) | `r1_zero_reward_fn` | 1 | 836 | 482 | 63.46% | **0.08%** | 97.66 | 132.45 ex/s |
| `r1_zero_three_shot` (3-shot) | `r1_zero_reward_fn` | 256 | 987 | 76 | 94.24% | **19.41%** | 109.20 | 122.22 ex/s |

![OLMo-2-0425-1B Prompting Baselines on GSM8K](results/main/plots/fig1_prompting_baselines.png)

**(a) Manual audit of 10 Category-2 and 10 Category-3 samples per prompt (`seed=42`):**
- **`question_only`:** **0/10** in Category 2 and **0/10** in Category 3 are actually correct. Even when `\boxed{...}` is emitted (Cat 2), the base model usually hallucinated an unrelated problem or echoed placeholder text (e.g., `Output: \boxed{One friend}`, `The final answer is \boxed{20}.` for GT=70).
- **`r1_zero`:** **2/10** in Category 2 are actually correct but unparsed (`[2]`, GT=5: `<answer> ... she needed to babysit 15 / 3 eggs = 5 times. </answer>`; `[8]`, GT=90: `<answer> ... In total, Adrianne had 20 + 30 + 40 = 90 beads altogether. </answer>`). Both failed grading purely because the model placed **entire English sentences** inside `<answer>...</answer>` rather than a bare number. In Category 3, **0/10** are actually correct (though minor formatting slips appear, such as double spaces `</think>  <answer>` or newlines `</think>\n...<answer>` breaking the exact `"</think> <answer>"` substring check).
- **`r1_zero_three_shot`:** **0/10** in Category 2 are actually correct — every inspected Cat-2 output placed a clean standalone number inside `<answer>...</answer>` (e.g., `15`, `350`, `42`, `17`, `2`, `6666.75`, `4800`, `60`), so failures are genuine arithmetic/reasoning errors rather than parser misses. In Category 3, **1/10** is actually correct (`[8]`, GT=1000: `"Norman enrolls 4,000 students on average, so Butler enrolls 4,000 * 3/4 = 3,000 students. The difference is 4,000 - 3,000 = 1,000... </think>"`, stopping right before `<answer> 1000 </answer>`). Several other Cat-3 items had a stray space inside the closing tag (`</ think>`).

**(b) Behavioral characterization across prompts:**
- **Zero-shot `question_only`:** Because `OLMo-2-0425-1B` is a pretrained base model, giving only the question + `\boxed{}` request is *not* enough to elicit problem solving: the model treats the prompt as an open-ended web document to continue. It frequently generates homework-forum follow-ups (`"It would be awesome if you could explain how you got your answer!"`), synthetic problem lists (`"### Problem 2: Manually Checking for Radioactive Isotope Levels"`), LaTeX TikZ/Beamer code (`\begin{tikzpicture}`, `\begin{frame}`), or `"If you don't know how to answer, say 'I don't know.'"` — producing long 264-token completions with only 18.04% `\boxed{}` rate and 0.15% accuracy.
- **Zero-shot `r1_zero`:** The conversation wrapper (`User: ... / Assistant: <think>`) strongly anchors the model into an assistant question-answering mode, cutting length to 97.7 tokens and raising format compliance to **63.46%**. However, without demonstrations of *how* concise the `<answer>` span should be, the base model puts half its reasoning inside `<think>` and continues narrating inside `<answer>` (yielding only **0.08%** exact parsed accuracy despite higher underlying math ability).
- **Few-shot `r1_zero_three_shot`:** Prepending 3 worked examples completely resolves both behaviors: format rate rises to **94.24%** and the model consistently places full arithmetic chains inside `<think>...</think>` and a single bare numeric value inside `<answer> 12 </answer>`, boosting parsed accuracy **240×** from **0.08% → 19.41%**.

---

## Section 4 — On-Policy GRPO

### Problem (`baseline_calcs`): Variance of the Policy Gradient Estimator

Given binary action space `A ∈ {0, 1}`, `π_θ(A = 1) = p = σ(θ)`, `π_θ(A = 0) = 1 - p`, and `r(A) = 1{A = 1}`. Note the score function:
```text
∇_θ log π_θ(A = 1) = d/dθ [log σ(θ)]     = 1 - p
∇_θ log π_θ(A = 0) = d/dθ [log(1 - σ(θ))] = -p
⇒  ∇_θ log π_θ(A) = A - p.
```

**(a) Unadjusted estimator `ĝ = (1/n) ∑_{i=1}^n r(A_i) ∇_θ log π_θ(A_i)`:**
Let `Z_i = r(A_i)(A_i - p)`. Then `Z_i = 1 - p` with probability `p` (when `A_i = 1`), and `Z_i = 0` with probability `1 - p` (when `A_i = 0`).
```text
E[Z_i]   = p(1 - p) + (1 - p)·0 = p(1 - p)
E[Z_i²]  = p(1 - p)²
Var(Z_i) = E[Z_i²] - E[Z_i]² = p(1 - p)² - p²(1 - p)² = p(1 - p)³.
```
Since `A_1, ..., A_n` are i.i.d.:
```text
Var(ĝ) = p(1 - p)³ / n.
```

**(b) Baseline-adjusted estimator `ĝ_b = (1/n) ∑_{i=1}^n (r(A_i) - b) ∇_θ log π_θ(A_i)`:**
Let `Z_{i,b} = (r(A_i) - b)(A_i - p)`. It takes two values:
- `v_1 = (1 - b)(1 - p)` with probability `p` (`A_i = 1`),
- `v_0 = (-b)(-p) = bp` with probability `1 - p` (`A_i = 0`).

First confirm unbiasedness: `E[Z_{i,b}] = p(1 - b)(1 - p) + (1 - p)bp = p(1 - p)` (independent of `b`).
For any two-point Bernoulli variable taking `v_1` w.p. `p` and `v_0` w.p. `1 - p`, `Var(Z_{i,b}) = p(1 - p)(v_1 - v_0)²`. Computing the gap:
```text
v_1 - v_0 = (1 - b)(1 - p) - bp = 1 - p - b + bp - bp = 1 - p - b.
```
Therefore:
```text
Var(ĝ_b) = p(1 - p)(1 - p - b)² / n.
```
*Discussion:* Setting `b = 0` recovers `p(1 - p)³ / n`. Remarkably, the variance-minimizing baseline is **`b* = 1 - p`** (which achieves **zero** variance in this 1D binary setting!), *not* the mean reward `b = p`. In general, the optimal constant baseline weights rewards by squared score norm `b* = E[r ‖∇ log π‖²] / E[‖∇ log π‖²] = [p(1 - p)²] / [p(1 - p)² + (1 - p)p²] = 1 - p`. (All identities were additionally verified numerically to `1e-12`.)

**(c) Substituting the population-mean baseline `b = p`:**
```text
Var(ĝ_{b=p}) = p(1 - p)(1 - 2p)² / n.
```
Comparing with `Var(ĝ) = p(1 - p)(1 - p)² / n`, take the difference:
```text
Var(ĝ_{b=p}) - Var(ĝ) = [p(1 - p) / n] · [(1 - 2p)² - (1 - p)²]
                      = [p(1 - p) / n] · (-p)(2 - 3p)
                      = p²(1 - p)(3p - 2) / n.
```
Hence **whether `b = p` reduces or increases variance depends on `p`**:
- **`0 < p < 2/3`:** **Strictly lower** variance than unadjusted (reaching exact `0` variance at `p = 1/2`, where `b = p = 1 - p`).
- **`p = 2/3` (or trivial `p ∈ {0, 1}`):** **Equal** variance (`(2/27)/n` at `p = 2/3`).
- **`2/3 < p < 1`:** **Strictly higher** variance than unadjusted! When `A = 1` is very likely, the rare failure `A = 0` has a large score `|-p| ≈ 1`; subtracting `b = p ≈ 1` amplifies this rare event (`v_0 = p² ≈ 1`), whereas `b = 0` ignores `A = 0` altogether.

---

### Core Implementation & Unit Tests (Sections 4.2, 5.1, 5.3, 5.4, 6.2–6.4)
All required primitives are implemented in `cs336_alignment/grpo.py` and connected via `tests/adapters.py`:
- `tokenize_prompt_and_output`: separate tokenization without special tokens, direct concatenation, right-padding, shifted `input_ids`/`labels`, boolean `response_mask`.
- `get_response_log_probs`: causal `log_softmax` + `gather`, optional `token_entropy` (computed inside `torch.no_grad()` to avoid retaining unnecessary `(B, S, V)` autograd buffers during training).
- `compute_rollout_rewards` & `compute_group_normalized_rewards`: supports `baseline ∈ {"mean", "none"}` and `advantage_normalizer ∈ {"std", "none", "mean"}` using PyTorch's default `torch.std` plus `advantage_eps`.
- `compute_policy_gradient_loss`: supports `"none"`, `"noclip"`, `"grpo"` (clipped token-level), `"gspo"` (numerically stable `exp(mean_mask(log π - log π_0))` sequence-level clipped geometric mean), and `"cispo"` (Section 7 extension).
- `aggregate_loss_across_microbatch`: supports `"sequence"` (per-sequence mean, then batch mean) and `"constant"` (sum divided by `normalization_constant`).
- `grpo_train_step`: gradient accumulation with exact normalization, **zero-advantage sequence pruning** (skipping forward/backward on zero-advantage sequences while preserving exact unpruned gradient scale `(len(mb_idx) / total_batch_size)` for `"sequence"` and direct `1/Z` sum for `"constant"`), `clip_grad_norm_`, `optimizer.step()`, `optimizer.zero_grad(set_to_none=True)`, and full metadata logging (`loss`, `grad_norm`, `token_entropy`, `clip_fraction`, `ratio_mean`, `active_fraction`, `train_reward`, `train_format_reward`, `pass@k`).
- **Verification:** `pytest -v tests/test_grpo.py` → **`19/19 PASSED`**.

---

### Problem (`grpo_experiments_standard_on_policy`): Standard On-Policy GRPO on GSM8K

- **(a) Training script:** `scripts/grpo.py` (orchestrated across seeds/suites by `scripts/run_grpo_sweeps.py`). Loads `OLMo-2-0425-1B` (`bfloat16`, FlashAttention-2) on GPU 0 with `AdamW(lr=1e-5, betas=(0.9, 0.95), weight_decay=0.0)`, connects to `VLLMServer` on GPU 1 via NCCL weight sync, grades rollouts in parallel across 12 CPU workers using the exact `drgrpo_grader` functions (speeding up grading **13.6×**, from `4.90 s → 0.36 s/step`), logs JSONL train/val metrics and periodic rollouts, and evaluates on `n_val = 1,024` GSM8K test examples.
- **(b) ~50-step sanity check (`results/main/sanity_check_seed0`):** On our initial 60-step verification run (`seed=0`), validation accuracy progressed cleanly from **`0.10%` (step 0) → `0.10%` (step 10) → `2.34%` (step 20) → `4.30%` (step 30) → `5.47%` (step 40) → `10.35%` (step 50) → `11.62%` (step 60)**, while `val_format_reward` rose from `62.2% → 83.9%` (step 50) and `train_reward` reached `17.97%` (`pass@8 = 46.9%`), confirming end-to-end correctness of NCCL weight syncing, reward normalization, and policy gradient updates.
- **(c) Multi-seed standard on-policy GRPO (`3 seeds × 140 steps`, `r1_zero`, `lr=1e-5`):**
  - `seed_0`: `0.10%` (step 0) → `6.54%` (step 50) → `28.12%` (step 80) → **`42.68%`** (step 140, `fmt=96.7%`, `len=135.0`).
  - `seed_1`: `0.10%` (step 0) → `4.49%` (step 50) → `40.33%` (step 80) → **`48.44%`** (step 140, `fmt=96.7%`, `len=138.0`).
  - `seed_2`: `0.00%` (step 0) → `37.60%` (step 50) → `43.85%` (step 80) → **`45.80%`** (step 140, `fmt=91.8%`, `len=170.9`).
  - **Mean final validation accuracy:** **`45.64% ± 2.88%`** at step 140 (**`37.43% ± 8.25%`** already at step 80) — comfortably exceeding the **≥25%** target across every single seed!

![Standard On-Policy GRPO Multi-Seed Metrics](results/main/plots/fig2_standard_grpo_metrics.png)

- **Metric & variance commentary:**
  - *Val & Train Rewards:* Every seed exhibits a cold-start plateau near `0%` for the first ~10–25 steps until enough rare `r=1` rollouts teach bare numeric `<answer>` formatting. Once crossed, accuracy jumps sharply — creating **very high mid-training seed variance** (e.g., at step 50, `seed_1` is at `4.5%` while `seed_2` is already at `37.6%`!) before all three seeds converge tightly to **`42.7%–48.4%`** (`±2.88%`) by step 140. Format reward climbs smoothly from `~56% → 95.1%`.
  - *Val Avg Response Length:* Initially *dips* around steps 20–50 (`99 → ~54–94` tok) as sequence normalization (`1/len(y)`) first reinforces short, cleanly-formatted completions, then **expands steadily to `147.9` tok** (`135–171` tok across seeds) as the model develops longer multi-step CoT reasoning.
  - *Token Entropy:* Zero on initial all-zero-advantage steps (skipped by pruning), spikes to `~0.7–1.9 nats` as active groups appear around step 15–25, then decays monotonically to **`~0.13 nats`** by step 140 as the policy sharpens onto deterministic reasoning templates.
  - *Policy Gradient Loss & Gradient Norm:* Loss fluctuates noisily around `-0.02` (expected: the on-policy surrogate objective is not a decreasing cross-entropy loss). Pre-clip gradient norm ramps from `0 → ~1.0` (`mean = 0.79`) as `active_fraction` increases, staying well-controlled under `max_grad_norm = 1.0`.

- **Before vs. After Training Rollouts (`seed_0`, GSM8K validation):**
  1. *Janet's ducks (`GT = 18`):*
     - **Step 0 (`r=0, fmt=1`):** `"Janet’s ducks lay 16 eggs per day. She eats three for breakfast every morning, and sells the remainder every day. </think> <answer> Janet’s ducks lay 16 eggs per day... </answer>"` (echoes question inside `<answer>`).
     - **Step 140 (`r=1, fmt=1`):** `"Janet’s ducks lay 16 eggs per day. So, after selling 3 to herself and giving 4 to her friends, she has 16 - 3 - 4 = nine eggs left. At $2 per egg, she makes 9 * 2 = $18 every day. </think> <answer> 18 </answer>"`
  2. *Robe fiber (`GT = 3`):*
     - **Step 0 (`r=0, fmt=0`):** `"It would take 1 bolt for each 50% of the white fiber... </think> It would take a total of 4 bolts. </answer>"` (missing `<answer>`, wrong arithmetic).
     - **Step 140 (`r=1, fmt=1`):** `"A robe takes 2 bolts of blue fiber and half that much white fiber, which is 1 bolt of white fiber... In total, it takes 2 + 1 = 3 bolts of fiber. </think> <answer> 3 </answer>"`
  3. *James's sprints (`GT = 540`):*
     - **Step 0 (`r=0, fmt=0`):** `"It would equate to 6 sprints * 60m per sprint * 3 sessions * 3 weeks = 810 meters of total distance. </answer>"`
     - **Step 140 (`r=1, fmt=1`):** `"James runs 3 sprints 3 times a week, and he runs 60 meters in each sprint. So, in one session, he runs 60 meters/sprint * 3 sprints = 180 meters. Since he does this 3 times a week, he runs 180 meters/session * 3 sessions = 540 meters a week. </think> <answer> 540 </answer>"`
  4. *House flipping (`GT = 70000`, remaining error at step 140):* At step 140 the model cleanly computes `$80,000 + $50,000 = $130,000` and formats `<answer>` properly, but still slips on percentage phrasing (`"increased in value by 150%"` computed as `* 1.15` on the total cost rather than `+$80,000 * 1.5`).

---

### Problem (`grpo_learning_rate`): Learning Rate Sweep

Compared `lr ∈ {3e-6, 1e-5, 3e-5, 1e-4}` at step 80 (`r1_zero`, `n=2` seeds per new LR, `n=3` for `1e-5`):
- **`3e-6` (`0.24% ± 0.07%`):** Far too conservative — step size is too small to escape the sparse-reward cold-start plateau within 80 rollout batches (`fmt = 63.4%`).
- **`1e-5` (`37.43% ± 8.25%` at step 80; `45.64% ± 2.88%` at step 140):** Clear sweet spot — every seed reliably escapes the plateau and improves steadily.
- **`3e-5` (`25.20% ± 27.76%`):** Severe **bimodal instability** across seeds: `seed_1` raced to **`48.24%` by step 40** (`44.82%` at step 80, `len=218.1`), whereas `seed_0` **collapsed to degenerate 14.0-token terse guesses** (`fmt = 100.0%`, `val_r = 5.57%`) because `1/len(y)` sequence normalization amplified gradients on short lucky early guesses!
- **`1e-4` (`0.00% ± 0.00%`):** **Complete divergence** on both seeds — format drops to `0.0%` and responses saturate `max_tokens` (`462.0` tok avg gibberish).
- **Choice for downstream suites:** We retain **`lr = 1e-5`** for all subsequent comparisons so every suite directly shares the 3-seed `standard_on_policy` baseline without risking `3e-5` collapse.

![GRPO Learning Rate Sweep](results/main/plots/fig3_lr_sweep.png)

---

### Problem (`grpo_prompt_ablation`): Prompt Ablation

Compared `question_only` (0-shot), `r1_zero` (0-shot), and `r1_zero_three_shot` (3-shot) at step 80 (`lr=1e-5`):
- **`r1_zero_three_shot` (`47.51% ± 1.73%`; seeds `46.3%, 48.7%`):** **Best mean accuracy (+10.1 pts over `r1_zero` at step 80!) and dramatically lower variance (`±1.73%` vs. `±8.25%`).** Because 3-shot demonstrations initialize accuracy at ~20.6% (`fmt = 94%`) from step 0, *every* rollout batch immediately provides rich learning signal — eliminating the cold-start phase-transition noise completely. The trade-off is wall-clock cost: the ~400-token 3-shot prefix makes 80 steps take **`919 s`** vs. **`508 s`** (`1.81×` slower).
- **`r1_zero` (`37.43% ± 8.25%` at step 80; `45.64% ± 2.88%` at step 140):** Catches up close to 3-shot given ~60 extra steps (45.6% vs. 47.5%), with much higher mid-training variance (`±8.25%` at step 80).
- **`question_only` (`3.12% ± 0.55%`; seeds `2.7%, 3.5%`):** Stays near floor throughout 80 steps, retaining high token entropy (`0.988` vs. `0.16–0.19` nats) and noisy format (`seed_0` 31.4% vs. `seed_1` 95.9%). Without explicit `<think>`/`<answer>` scaffolding, the base model rarely discovers structured multi-step reasoning from sparse binary rewards alone.
- **Confidence:** The separation between `question_only` (~3%) and both `r1_zero` variants (37–48%) is orders of magnitude larger than cross-seed variance (very high confidence). At step 80, `r1_zero_three_shot` (`46.3%–48.7%`) also cleanly exceeds all three `r1_zero` seeds (`28.1%–43.8%`), giving strong confidence in its faster early convergence and lower variance.

![Prompt Ablation on On-Policy GRPO](results/main/plots/fig4_prompt_ablation.png)

---

## Section 5 — On-Policy RL Algorithm Variants

### Problem (`think_about_length_normalization`): Sequence vs. Constant Normalization
- **Per-sequence length normalization (`1 / len(y)`):** Downweights individual tokens in longer responses relative to shorter responses. *Pros:* Keeps the gradient magnitude of each rollout roughly comparable regardless of length, preventing a single 512-token outlier from dominating a step. *Cons:* Introduces a systematic **length bias** — when `A > 0`, dividing by `len(y)` rewards *shorter* correct responses more strongly per token (encouraging premature reasoning collapse, as we saw in `lr=3e-5/seed_0` collapsing to `14.0` tokens!); conversely, when `A < 0`, dividing by `len(y)` penalizes *longer* wrong responses *less* per token (allowing rambling incorrect traces to grow toward `max_tokens`).
- **Constant normalization (`1 / Z`, e.g., `Z = B·G·L`):** Preserves the exact unbiased policy-gradient weighting across sequences (`∇_θ log π_θ(y|x) = ∑_t ∇_θ log π_θ(y_t|x, y_<t)`). *Pros:* Eliminates the asymmetry between short correct and long wrong responses; better suited for complex multi-step reasoning where longer valid CoT chains should not be penalized. *Cons:* Gradient norm scales with average response length (`len(y) / L`), yielding smaller effective gradients early on when responses are short (requiring LR rescaling) and larger variance when rollout lengths vary dramatically.

### Problem (`think_about_rft`): Comparing RFT and On-Policy Dr. GRPO
For binary `r(y|x) ∈ {0, 1}`, `1{r(y|x) = 1} = r(y|x)`, so RFT's gradient `(1/Z) ∑_x ∑_{j=1}^G r(y^{(j)}|x) ∇_θ log π_θ(y^{(j)}|x)` is literally **unbaselined REINFORCE** scaled by `BG/Z`!
- **Expectation:** By Eq. (24), Dr. GRPO's group-mean baseline preserves expectation up to the factor `(G - 1)/G`:
  `E[ĝ_DrGRPO] = ((G - 1)/G) · E[ĝ_RFT] = (B(G - 1)/Z) · ∇_θ J_θ`.
  Thus both optimize the **same expected-reward objective `J_θ`** up to a constant `(G - 1)/G` rescaling (`7/8` for `G = 8`).
- **Variance:** By our `baseline_calcs` result, subtracting the baseline reduces variance whenever prompt pass rate `η(x) < 2/3` (which covers almost all GSM8K prompts during early/mid training!), so **Dr. GRPO generally has lower gradient variance than RFT** on hard/medium problems. Conversely, on very easy prompts (`η(x) > 2/3`), RFT can have *lower* variance because it never applies large negative gradients to rare mistakes.
- **When to prefer each:** Prefer **Dr. GRPO** when `η(x)` is low-to-moderate and negative feedback helps eliminate systematic format/reasoning errors quickly. Prefer **RFT** when compute is tight (all `r = 0` rollouts are skipped completely!), when training near high pass rates (`η > 2/3`), or when negative policy gradients destabilize fluency / collapse entropy.

### Problem (`derive_difficulty_reweightings`): Difficulty Reweightings (`Z = G`, `G → ∞`)
Let `η(x) = E_{y ~ π_θ}[r(y | x)] ∈ [0, 1]` denote the current policy's binary pass rate (`r ∈ {0, 1} ~ Bernoulli(η(x))`). Recall `∇_θ E_{y ~ π_θ}[r(y|x)] = E_{y ~ π_θ}[(r(y|x) - c) ∇_θ log π_θ(y|x)]` for any `y`-independent constant `c`.

- **(a) Dr. GRPO:** For finite `G`, `E[(1/G) ∑_{j=1}^G (r_j - μ) ∇_θ log π_θ(y_j|x)] = ((G - 1)/G) ∇_θ η(x)`. Taking `G → ∞`, `(G - 1)/G → 1`, so:
  ```text
  w_DrGRPO(x, stopgrad(π_θ)) = 1.
  ```
  Dr. GRPO weights all prompts uniformly (optimizing unweighted expected accuracy `J_θ`).

- **(b) GRPO (constant normalization, dividing by `std`):** For `0 < η(x) < 1`, by the Strong Law of Large Numbers as `G → ∞`, `μ → η(x)` and `std → √(η(x)(1 - η(x)))` almost surely. Pulling the deterministic limit `1 / √(η(x)(1 - η(x)))` outside the inner expectation over `y`:
  ```text
  w_GRPO(x, stopgrad(π_θ)) = 1 / √(η(x)(1 - η(x)))   for 0 < η(x) < 1   (and 0 if η(x) ∈ {0, 1}).
  ```
  (Note that at `η(x) ∈ {0, 1}`, every rollout in the group has identical reward so `r_j - μ ≡ 0`.)

- **(c) MaxRL (dividing by group mean `μ`):** For `η(x) > 0`, as `G → ∞`, `μ → η(x)` almost surely. Pulling `1 / η(x)` outside the inner expectation:
  ```text
  w_MaxRL(x, stopgrad(π_θ)) = 1 / η(x)   for η(x) > 0   (and 0 if η(x) = 0).
  ```
  Notice `w_MaxRL · ∇_θ η(x) = (1 / η(x)) ∇_θ η(x) = ∇_θ log η(x)` — so as `G → ∞`, MaxRL maximizes **`E_{x ~ ρ}[log P_{y ~ π_θ}(r(y|x) = 1)]`**, the marginal log-likelihood of solving each prompt!

### Problem (`think_about_advantage_normalization`): Comparing `none`, `std`, and `mean`
- **No normalization (`Dr. GRPO`, `w = 1`):** Unbiased estimator of dataset accuracy; naturally focuses updates on medium-difficulty prompts (`η ≈ 0.5`) whose reward variance `η(1 - η)` is largest, and avoids blowing up on noisy extreme prompts. However, very hard (`η ≈ 0.05`) prompts receive weak gradient signal.
- **Std normalization (`GRPO`, `w = 1 / √(η(1 - η))`):** Equalizes per-group gradient scale across prompts, aiding optimizer conditioning. However, its weighting is **symmetric U-shaped** — it aggressively upweights *both* very hard prompts (`η → 0`) *and* nearly-solved trivial prompts (`η → 1`), wasting capacity over-optimizing easy problems and amplifying noise when a single rollout out of `G` flips (`std` small).
- **Mean normalization (`MaxRL`, `w = 1 / η`):** **Monotonically** prioritizes hard prompts (`η` small) while giving easy prompts (`η → 1`) modest weight `≈ 1`, aligning with `pass@k` / maximum likelihood reasoning improvements. Downside: when `η(x)` is tiny (`1/G` lucky solve), dividing by `μ = 1/G` amplifies a single possibly spurious reasoning trace by `G×`, increasing sensitivity to false-positive rewards or noisy grading.

### Problem (`grpo_experiments_variants_on_policy`): Empirical Comparison of On-Policy Variants

Evaluated at step 80 (`r1_zero`, `lr=1e-5`, `Z = 256 × 512 = 131,072` for all constant-normalized methods):
- **`Dr_GRPO` (`40.77% ± 1.59%`, seeds `39.6%, 41.9%`):** **Highest mean validation accuracy**, shortest average response length (`117.4` tok vs. `131.9` tok for sequence-normalized GRPO), and **5.2× smaller seed std** than standard GRPO (`±1.59%` vs. `±8.25%`).
- **`GRPO_constant` (`40.67% ± 2.42%`, seeds `39.0%, 42.4%`):** Essentially tied with `Dr_GRPO` (+3.24 pts over standard sequence-normalized `GRPO`'s `37.43% ± 8.25%`), showing that **switching from sequence to constant length normalization** accounted for most of the gain and variance reduction!
- **`MaxRL` (`39.36% ± 0.55%`, seeds `39.0%, 39.7%`):** **Tightest cross-seed variance (`±0.55%`!)** and concise length (`117.9` tok), outperforming standard GRPO by `+1.93` pts with strong format compliance (`95.1%`).
- **`RFT` (`37.26% ± 2.28%`, seeds `35.6%, 38.9%`):** Matches standard GRPO's mean accuracy (`37.26%` vs. `37.43%`) with **much tighter variance (`±2.28%`)**, higher retained entropy (`0.189` nats — no negative gradients suppressing exploration), and **25% faster wall-clock time (`380 s` vs. `508 s`)** because zero-advantage pruning skips *all* incorrect rollouts!
- **Hyperparameter tuning & confidence:** Notice the mean pre-clip gradient norms for constant-normalized methods are **3×–12× smaller** than standard GRPO (`RFT`: `0.05`, `Dr_GRPO`: `0.06`, `GRPO_constant`: `0.14`, `MaxRL`: `0.22` vs. `GRPO`: `0.62`), because dividing by `Z = B·G·512` scales gradients down by `~len(y)/512 ≈ 0.25`. While `AdamW` is partially scale-invariant, `RFT`, `Dr_GRPO`, and `MaxRL` would all likely benefit from dedicated LR tuning. With `n=2` seeds per variant (and `n=3` for standard GRPO), the narrow 1–3 pt gaps among `Dr_GRPO`, `GRPO_constant`, `MaxRL`, and `RFT` have overlapping seed intervals, so we have **high confidence** that all four constant-normalized methods train stably with lower seed variance than sequence-normalized GRPO, and **moderate/low confidence** in strict pairwise ranking between `Dr_GRPO` (`40.8%`) and `GRPO_constant` (`40.7%`).

![On-Policy RL Algorithm Variants Comparison](results/main/plots/fig5_on_policy_variants.png)

---

## Section 6 — Off-Policy RL

### Problem (`derive_surrogate_objectives`): Pairwise Importance Reweighting Surrogate

Given the pairwise estimator (Eq. 55) for responses of even length `L` sampled from stale policy `y ~ π_0(y | x)`:
```text
ĝ_pair = ∑_{t=1}^{L/2} [ π_θ(y_{2t-1}|x, y_{<2t-1}) π_θ(y_{2t}|x, y_{<2t})
                        / (π_0(y_{2t-1}|x, y_{<2t-1}) π_0(y_{2t}|x, y_{<2t})) ]
                       · r(y|x) · ∇_θ log(π_θ(y_{2t-1}|x, y_{<2t-1}) π_θ(y_{2t}|x, y_{<2t})).
```
Define, for each pair index `t ∈ {1, ..., L/2}`, the **pairwise surrogate policy `π̃_t^{pair}(y | x)`** that samples *every* token from the stale policy `π_0` **except the adjacent pair `(y_{2t-1}, y_{2t})`, which is sampled from `π_θ`**:
```text
π̃_t^{pair}(y | x) = (∏_{s=1}^{2t-2} π_0(y_s | x, y_{<s}))
                    · π_θ(y_{2t-1} | x, y_{<2t-1}) · π_θ(y_{2t} | x, y_{<2t})
                    · (∏_{s=2t+1}^{L} π_0(y_s | x, y_{<s})).
```
Notice that the density ratio cancels all `π_0` factors outside `{2t-1, 2t}`:
```text
π̃_t^{pair}(y | x) / π_0(y | x) = [π_θ(y_{2t-1}|x, y_{<2t-1}) π_θ(y_{2t}|x, y_{<2t})]
                                / [π_0(y_{2t-1}|x, y_{<2t-1}) π_0(y_{2t}|x, y_{<2t})].
```
Differentiating **`J_θ^{pair} = E_{x ~ ρ}[ ∑_{t=1}^{L/2} E_{y ~ π̃_t^{pair}(y | x)}[r(y | x)] ]`** via importance sampling and the log-derivative trick (`∇_θ f = f ∇_θ log f` applied to `f = π_θ(y_{2t-1}|...) π_θ(y_{2t}|...)`):
```text
∇_θ J_θ^{pair}
  = E_{x ~ ρ}[ ∑_{t=1}^{L/2} ∇_θ E_{y ~ π_0}[ (π̃_t^{pair}(y|x) / π_0(y|x)) r(y|x) ] ]
  = E_{x ~ ρ} E_{y ~ π_0}[ ∑_{t=1}^{L/2} (π̃_t^{pair}(y|x) / π_0(y|x)) r(y|x)
                           · ∇_θ log(π_θ(y_{2t-1}|x, y_{<2t-1}) π_θ(y_{2t}|x, y_{<2t})) ]
  = E_{x ~ ρ} E_{y ~ π_0}[ ĝ_pair ].
```
Thus Eq. (55) optimizes **`J_θ^{pair} = E_{x ~ ρ}[ ∑_{t=1}^{L/2} E_{y ~ π̃_t^{pair}(y | x)}[r(y | x)] ]`**, capturing one-step coupling between adjacent tokens `(2t-1, 2t)` while still leaving prefixes `y_{<2t-1}` and suffixes `y_{>2t}` under `π_0`.

### Problem (`think_about_importance_reweighting`): Bias–Variance Trade-Off
- **(a) No importance reweighting (`naive`):** *Lowest variance* (no ratio multiplier), *highest off-policy bias* (treats stale `π_0` samples as drawn from `π_θ`, over-updating on samples that `π_θ` has already moved away from). Best when only mildly off-policy (tiny LR or few minibatch steps per rollout), where `π_θ ≈ π_0` and saving the `old_log_probs` pass saves compute.
- **(b) PPO/GRPO clipped token-level reweighting:** *Intermediate bias, moderate variance.* Drops exponential sequence products in favor of single-token ratios `w_t = π_θ(y_t)/π_0(y_t)` (introducing prefix/suffix bias as shown in Eq. 51) and zeroes gradients outside `[1 - ε, 1 + ε]` (adding clipping bias to prevent policy drift and outlier explosions). Works well across general dense-token updates with small-to-moderate staleness (`ε ≈ 0.1–0.2`).
- **(c) GSPO clipped sequence-level geometric-mean reweighting:** Uses `s = (∏_t w_t)^{1/L} = exp((1/L) ∑_t log(π_θ(y_t)/π_0(y_t)))` clipped to `[1 - ε, 1 + ε]`. Averaging log-ratios across the whole sequence **dramatically reduces single-token ratio variance** (preventing a few volatile tokens from triggering noisy spikes) and applies a **consistent weight across all tokens of a trajectory** (matching sequence-level binary reward!). Taking the `1/L`-th root introduces shrinkage bias relative to the unnormalized product `∏_t w_t`, and clipping requires a much tighter threshold (`ε ≈ 3e-4`) because sequence geometric means deviate far less from `1` than single-token ratios. Best for long CoT sequences and highly off-policy / MoE training where per-token ratios are noisy.

### Problem (`grpo_experiments_off_policy`): 32× Off-Policy Comparison

All off-policy runs use `rollout_batch_size = 256`, `train_batch_size = 8`, `gradient_accumulation_steps = 1` (**32 optimizer steps per rollout batch** = `2,560` optimizer steps over 80 rollout batches!), `r1_zero`, `lr = 1e-5`:
- **Sample efficiency vs. wall-clock speed:** *Every* 32× off-policy variant outperforms on-policy GRPO (`37.43%`) at 80 rollout batches (**`40.0%–44.5%`**, reaching at step 80 roughly what on-policy GRPO reaches at steps 120–140!). However, wall-clock time per 80 rollout batches is **higher** for importance-reweighted methods (`844–860 s` vs. `508 s` on-policy) due to the extra `old_log_probs` forward pass plus 32 separate optimizer steps/batch (`offpolicy_naive` skips `old_log_probs`, taking only `564 s`).
- **Stability, gradient norms, & entropy:**
  - `offpolicy_naive` reaches the **highest raw mean accuracy (`44.48% ± 5.87%`, seeds `40.3%, 48.6%`)**, likely because at `lr=1e-5` (still relatively small per step) taking 32 unrestricted steps accelerates convergence — *but* suffers sharp **entropy collapse** (`0.097` nats) and elevated mean gradient norms (`3.36` vs. `0.62` on-policy).
  - `offpolicy_noclip` (`39.99% ± 8.08%`) clearly demonstrates **unclipped ratio variance blow-up**: mean gradient norm jumps to **`3.93`** with a dramatic **spike to `~23.8`** around step 48 (see Figure 6!), entropy collapses lowest (`0.087` nats), and seed spread widens to `±8.08%`.
  - `offpolicy_clip` (`grpo`, `ε=0.2`, `40.82% ± 9.12%`, seeds `34.4%, 47.3%`) tames the worst gradient spikes (`mean gnorm = 2.68`) and preserves more entropy (`0.170` nats), with a **very small clip fraction (`0.78%` mean, max `3.4%`)** — showing that `ε = 0.2` only occasionally triggers at `lr = 1e-5`, leaving noticeable seed variance (`±9.12%`).
  - **`offpolicy_gspo` (`gspo`, `ε=3e-4`, `43.51% ± 1.86%`, seeds `42.2%, 44.8%`):** **Clearly the most stable off-policy method!** Its tight sequence-level threshold `ε = 3e-4` clips **`23.51%` of tokens/sequences on average** (peaking at `48%–56%` during the mid-training surge!), yielding the **lowest off-policy gradient norm (`1.87`)**, **highest retained token entropy (`0.223` nats — even higher than on-policy GRPO's `0.189`!)**, **highest format rate (`96.7%`)**, and **~5× lower seed std (`±1.86%` vs. `±9.12%` for `offpolicy_clip`)**.
- **Hyperparameter tuning & confidence:** `offpolicy_clip` (`0.78%` clip fraction) would likely benefit from tuning a tighter `cliprange` (e.g. `0.05–0.1`) or larger LR; `offpolicy_naive` may degrade or collapse on longer runs (200+ steps) given its `0.097` entropy. With `n=2` seeds, we have **very high confidence** in the qualitative stability differences (`clip_fraction`: `23.5%` vs `0.78%`; `grad_norm`: `1.87` GSPO vs `3.93` noclip + spike to `23.8`; entropy preservation) and **moderate confidence** in the small final accuracy difference between `offpolicy_naive` (`44.5%`) and `offpolicy_gspo` (`43.5%`).

![32x Off-Policy GRPO Variants Comparison](results/main/plots/fig6_off_policy_variants.png)

---

## Section 7 — Try Your Own Policy Gradient Estimator

### Problem (`try_your_own`): Off-Policy CISPO (Clipped Importance Sampling Policy Optimization)

- **Proposed single-change modification:** Starting from **`offpolicy_clip`** (`32×` off-policy GRPO with `rollout_batch_size = 256`, `train_batch_size = 8`, `grad_accum = 1`, `r1_zero`, `lr = 1e-5`, `ε = 0.2`, sequence normalization, group `mean`/`std` advantages), we change **only the importance-weight clipping rule** to **CISPO** (MiniMax et al., 2025; Eq. 61 of the handout):
  ```text
  L_CISPO(θ) = -(1 / BG) ∑_{i,j} (1 / len(y^{(i,j)})) ∑_t stopgrad(min(w_t^{(i,j)}, 1 + ε)) · A^{(i,j)} · log π_θ(y_t^{(i,j)} | x^{(i)}, y_{<t}^{(i,j)})
  ```
  Taking the gradient yields:
  ```text
  ∇_θ J_CISPO(θ) = (1 / BG) ∑_{i,j} (1 / len(y^{(i,j)})) ∑_t min(w_t^{(i,j)}, 1 + ε) · A^{(i,j)} · ∇_θ log π_θ(y_t^{(i,j)} | x^{(i)}, y_{<t}^{(i,j)}).
  ```
- **Theoretical justification & intuition:** In PPO/GRPO clipping (`offpolicy_clip`), once a token's ratio crosses `1 + ε` (for `A > 0`) or `1 - ε` (for `A < 0`), `min(w_t A, clip(w_t) A)` takes the constant branch and **completely zeroes out the gradient (`mask_t = 0`)**. For reasoning tokens that carry pivotal credit (e.g., rare reflection words or final numeric tokens whose probability moves quickly during 32× off-policy minibatch updates), zeroing out their gradient discards valuable signal. CISPO instead treats clipping purely as a **variance-control upper cap on the importance weight `min(w_t, 1 + ε)`** via `stopgrad`: it prevents unbounded ratio explosions (`w_t ≫ 1`, which caused `offpolicy_noclip`'s `23.8` gradient norm spike), while **retaining bounded, non-zero gradient flow** on all tokens!
- **Implementation:** Added `importance_reweighting_method = "cispo"` in `cs336_alignment/grpo.py` (exact single-change switch relative to `"grpo"`).
- **Empirical results (`2 seeds`, `80` steps, `ε = 0.2`, `lr = 1e-5`):**
  - `seed_0` trajectory: `0.10% → 2.54% (step 20) → 11.52% (step 40) → 33.69% (step 60) → 41.50% (step 80)`.
  - `seed_1` trajectory: `0.10% → 0.00% (step 20) → 4.10% (step 40) → 38.67% (step 60) → 41.50% (step 80)`.
  - **Comparison vs. direct single-change baseline (`offpolicy_clip`):**
    - **Mean accuracy:** **`41.50% ± 0.00%`** vs. **`40.82% ± 9.12%`** (**+0.68 pts higher mean**, **dramatically lower seed variance** — both seeds independently converged to `425/1024 = 41.50%` despite very different step-40 trajectories!).
    - **Optimization stability:** Lower mean pre-clip gradient norm (**`2.37`** vs. `2.68` for `offpolicy_clip`, `3.36` for `naive`, `3.93` for `noclip`) with comparable upper-bound clip fraction (**`0.69%`** vs. `0.78%`) and slightly faster runtime (**`807 s`** vs. `860 s`).
    - **Entropy & length:** Because CISPO keeps updating beyond `1 + ε` instead of zeroing gradients, its final entropy drops slightly lower than `offpolicy_clip` (`0.137` vs. `0.170` nats) and its responses grow slightly longer (`142.4` vs. `116.2` tok).
  - **Comparison vs. broader baselines:** `offpolicy_cispo` beats **On-policy GRPO** (`+4.07 pts` at step 80: `41.50%` vs. `37.43%`), **`offpolicy_noclip`** (`+1.51 pts`: `39.99%`), and **`offpolicy_clip`** (`+0.68 pts`: `40.82%`), while modestly trailing **`offpolicy_gspo`** (`43.51% ± 1.86%`) and **`offpolicy_naive`** (`44.48% ± 5.87%`). A natural next step would be combining CISPO's non-zero clipped gradient with GSPO's sequence-level geometric-mean ratio or a lower upper cap (`ε = 0.05–0.1`).

![Section 7 Custom Estimator CISPO vs Baselines](results/main/plots/fig7_custom_cispo.png)
