# CS336: Language Modeling from Scratch

Coursework and implementations for Stanford CS336 (Language Modeling from Scratch), covering the full modern LLM stack from tokenization and Transformer architecture to distributed systems, pretraining data pipelines, and post-training alignment.

> **Note**: All experiments and training runs in this repository were completed under a compute budget using **2× NVIDIA A100-40GB GPUs**.

## Assignments

### [`assignment1-basics/`](./assignment1-basics) — Transformer & BPE Basics
End-to-end mechanics of modern autoregressive Transformer LMs from scratch in `PyTorch`, including `Byte-Pair Encoding (BPE)` vocabulary construction, `Pre-Norm Transformer` blocks, `RMSNorm`, `SwiGLU`, `RoPE` (Rotary Positional Embeddings), numerically stable `Softmax`, and causal `Multi-Head Self-Attention`.

### [`assignment2-systems/`](./assignment2-systems) — Systems, Kernels & Distributed Training
Where GPU time and memory actually go (activations vs. parameters vs. optimizer states) via `CUDA Memory & NVTX Profiling` and `Mixed Precision (BF16)`; writing custom `Triton GPU Kernels`; benchmarking `NCCL Collectives` (`All-Reduce`, `All-Gather`, `Reduce-Scatter`); overlapping backward compute with gradient communication via `DDP` and `Gradient Bucketing`; and trading communication for memory across `ZeRO / Sharded Optimizer` and `FSDP`.

### [`assignment4-data/`](./assignment4-data) — Pretraining Data Filtering & Deduplication
How raw `Common Crawl (WARC/WET)` web data degrades LM quality; balancing precision vs. recall across `Gopher Heuristics`, `fastText` language/quality/NSFW/toxicity classifiers, and regex `PII Redaction`; and why `Exact Deduplication` and fuzzy `MinHash + LSH` (`Jaccard Similarity`) heavily drive downstream pretraining performance at scale on `Modal`.

### [`assignment5-alignment/`](./assignment5-alignment) — Reasoning RL, SFT & RLHF
Post-training alignment and `RLVR` dynamics—policy gradient variance reduction, length and advantage normalization trade-offs, and on-policy vs. off-policy `Importance Sampling` across `GRPO`, `Dr. GRPO`, `GSPO`, `MaxRL`, and custom `CISPO` with `vLLM Rollouts & Weight Syncing`; plus how `SFT` (with `Sequence Packing`) and `DPO` (`RLHF`) shape reasoning, helpfulness, and safety across `MMLU`, `GSM8K`, `AlpacaEval`, `SimpleSafetyTests`, and `Red-Teaming`.
