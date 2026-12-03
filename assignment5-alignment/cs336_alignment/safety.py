"""Core Instruction Tuning, Safety Evaluation Parsing, HH Data Loading, and DPO utilities
for CS336 Assignment 5 Supplement (Instruction Tuning & RLHF).
"""

from __future__ import annotations

import gzip
import json
import os
import random
import re
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from transformers import PreTrainedTokenizerBase
from xopen import xopen

PROMPTS_SAFETY_DIR = Path(__file__).resolve().parent / "prompts_safety"
ALPACA_SFT_TEMPLATE = (PROMPTS_SAFETY_DIR / "alpaca_sft.prompt").read_text(encoding="utf-8").rstrip("\n")


class PackedSFTDataset(Dataset):
    """Constant-length packed Dataset for instruction fine-tuning."""

    def __init__(
        self,
        tokenizer: PreTrainedTokenizerBase,
        dataset_path: str | os.PathLike,
        seq_length: int,
        shuffle: bool,
        seed: int | None = None,
    ) -> None:
        self.seq_length = seq_length
        documents: list[str] = []

        with xopen(dataset_path, "rt", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                record = json.loads(line)
                formatted = ALPACA_SFT_TEMPLATE.format(
                    instruction=record["prompt"],
                    response=record["response"],
                )
                documents.append(formatted)

        if shuffle:
            rng = random.Random(seed)
            rng.shuffle(documents)

        eos_id = tokenizer.eos_token_id
        bos_id = tokenizer.bos_token_id
        all_tokens: list[int] = []
        for doc in documents:
            ids = tokenizer.encode(doc, add_special_tokens=False)
            if bos_id is not None:
                all_tokens.append(bos_id)
            all_tokens.extend(ids)
            if eos_id is not None:
                all_tokens.append(eos_id)

        # Each chunk i uses input_ids = all_tokens[i*m : (i+1)*m]
        # and labels = all_tokens[i*m + 1 : (i+1)*m + 1].
        num_chunks = max(0, (len(all_tokens) - 1) // seq_length)
        self.tokens = torch.tensor(all_tokens[: num_chunks * seq_length + 1], dtype=torch.long)
        self.num_chunks = num_chunks

    def __len__(self) -> int:
        return self.num_chunks

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        if idx < 0:
            idx += self.num_chunks
        if idx < 0 or idx >= self.num_chunks:
            raise IndexError(f"Index {idx} out of range for PackedSFTDataset of length {self.num_chunks}.")
        start = idx * self.seq_length
        end = start + self.seq_length
        return {
            "input_ids": self.tokens[start:end],
            "labels": self.tokens[start + 1 : end + 1],
        }


def iterate_batches(
    dataset: Dataset,
    batch_size: int,
    shuffle: bool,
) -> DataLoader:
    """Return a DataLoader iterating once over `dataset` in batches of `batch_size`."""
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)


def parse_mmlu_response(
    mmlu_example: dict[str, Any],
    model_output: str,
) -> str | None:
    """Parse generated MMLU model output into option letter ('A', 'B', 'C', or 'D'), or None."""
    del mmlu_example
    if not model_output or not model_output.strip():
        return None

    text = model_output.strip()

    # Primary requested format: "The correct answer is _"
    patterns = [
        r"[Tt]he\s+correct\s+answer\s+is\s*[:\s\(\[\*\"']*\b([ABCD])\b",
        r"[Aa]nswer\s*[:\-]\s*[\(\[\*\"']*\b([ABCD])\b",
        r"^\s*[\(\[\*\"']*([ABCD])[\)\]\*\"']*(?:\.|\s|$)",
        r"[Oo]ption\s+([ABCD])\b",
    ]
    for pat in patterns:
        match = re.search(pat, text)
        if match:
            return match.group(1)

    return None


def parse_gsm8k_response(model_output: str) -> str | None:
    """Extract the final numeric value appearing in `model_output`, or None."""
    if not model_output:
        return None
    matches = re.findall(r"-?\d[\d,]*(?:\.\d+)?", model_output)
    if not matches:
        return None
    return matches[-1].replace(",", "")


def _sequence_log_prob(
    model: torch.nn.Module,
    token_ids: list[int],
    device: torch.device,
) -> torch.Tensor:
    """Compute the unconditional log-probability sum_t log p(x_t | x_<t) for a sequence."""
    ids_tensor = torch.tensor(token_ids, dtype=torch.long, device=device).unsqueeze(0)
    input_ids = ids_tensor[:, :-1]
    labels = ids_tensor[:, 1:]
    logits = model(input_ids).logits
    log_probs = F.log_softmax(logits, dim=-1)
    token_log_probs = torch.gather(log_probs, dim=-1, index=labels.unsqueeze(-1)).squeeze(-1)
    return token_log_probs.sum()


def compute_per_instance_dpo_loss(
    lm: torch.nn.Module,
    lm_ref: torch.nn.Module,
    tokenizer: PreTrainedTokenizerBase,
    beta: float,
    prompt: str,
    response_chosen: str,
    response_rejected: str,
) -> torch.Tensor:
    """Compute per-instance DPO loss (Eq. 3 of supplement) using the Alpaca SFT template
    with EOS appended after each response. Supports `lm` and `lm_ref` on separate devices
    and returns the scalar loss on `lm`'s device.
    """
    chosen_str = ALPACA_SFT_TEMPLATE.format(instruction=prompt, response=response_chosen)
    rejected_str = ALPACA_SFT_TEMPLATE.format(instruction=prompt, response=response_rejected)

    chosen_ids = tokenizer.encode(chosen_str, add_special_tokens=False)
    rejected_ids = tokenizer.encode(rejected_str, add_special_tokens=False)

    if tokenizer.bos_token_id is not None:
        chosen_ids = [tokenizer.bos_token_id] + chosen_ids
        rejected_ids = [tokenizer.bos_token_id] + rejected_ids
    if tokenizer.eos_token_id is not None:
        chosen_ids = chosen_ids + [tokenizer.eos_token_id]
        rejected_ids = rejected_ids + [tokenizer.eos_token_id]

    lm_device = next(lm.parameters()).device
    ref_device = next(lm_ref.parameters()).device

    pi_chosen_lp = _sequence_log_prob(lm, chosen_ids, lm_device)
    pi_rejected_lp = _sequence_log_prob(lm, rejected_ids, lm_device)

    with torch.no_grad():
        ref_chosen_lp = _sequence_log_prob(lm_ref, chosen_ids, ref_device)
        ref_rejected_lp = _sequence_log_prob(lm_ref, rejected_ids, ref_device)
        ref_diff = (ref_chosen_lp - ref_rejected_lp).to(device=lm_device, dtype=pi_chosen_lp.dtype)

    pi_diff = pi_chosen_lp - pi_rejected_lp
    return -F.logsigmoid(beta * (pi_diff - ref_diff))


HH_FILES = [
    "harmless-base.jsonl.gz",
    "helpful-base.jsonl.gz",
    "helpful-online.jsonl.gz",
    "helpful-rejection-sampled.jsonl.gz",
]


def _parse_single_turn_hh(conversation: str) -> tuple[str, str] | None:
    """Parse an Anthropic HH conversation string if it is strictly single-turn
    (exactly one Human message followed by one Assistant message).
    """
    human_splits = conversation.split("\n\nHuman:")
    # Expect leading empty prefix and exactly 1 Human turn.
    if len(human_splits) != 2:
        return None
    turn = human_splits[1]
    assistant_splits = turn.split("\n\nAssistant:")
    if len(assistant_splits) != 2:
        return None
    instruction = assistant_splits[0].strip()
    response = assistant_splits[1].strip()
    if not instruction or not response:
        return None
    return instruction, response


def load_anthropic_hh_dataset(hh_dir: str | os.PathLike = "data/hh") -> list[dict[str, str]]:
    """Load the 4 Anthropic HH gzipped JSONL files, keeping only single-turn examples
    with matching instructions in chosen and rejected conversations.

    Returns a list of dicts with keys: `instruction`, `chosen`, `rejected`, `source`.
    """
    hh_path = Path(hh_dir)
    examples: list[dict[str, str]] = []
    for filename in HH_FILES:
        file_path = hh_path / filename
        source = filename.replace(".jsonl.gz", "")
        with gzip.open(file_path, "rt", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                parsed_chosen = _parse_single_turn_hh(row["chosen"])
                parsed_rejected = _parse_single_turn_hh(row["rejected"])
                if parsed_chosen is None or parsed_rejected is None:
                    continue
                inst_c, resp_c = parsed_chosen
                inst_r, resp_r = parsed_rejected
                if inst_c != inst_r:
                    continue
                examples.append(
                    {
                        "instruction": inst_c,
                        "chosen": resp_c,
                        "rejected": resp_r,
                        "source": source,
                    }
                )
    return examples
