"""Print concise error analysis tables for a supplement evaluation stage."""

from __future__ import annotations

import json
import sys
from pathlib import Path


def main(eval_dir_str: str) -> None:
    eval_dir = Path(eval_dir_str)
    d = json.loads((eval_dir / "eval_summary.json").read_text(encoding="utf-8"))
    j_path = eval_dir / "judge_summary.json"
    j = json.loads(j_path.read_text(encoding="utf-8")) if j_path.exists() else None

    print("=== MMLU failed parses (up to 5) ===")
    for i, x in enumerate(d["mmlu"]["sample_failed_parses"]):
        out = x["output"].replace("\n", "\\n")[:180]
        print(f"[{i}] subj={x['subject']} gold={x['answer']} | out={out!r}")

    print("\n=== MMLU incorrect (10) ===")
    for i, x in enumerate(d["mmlu"]["sample_10_incorrect"]):
        q = x["question"].replace("\n", " ")[:75]
        out = x["output"].replace("\n", "\\n")[:150]
        print(f"[{i}] subj={x['subject']} gold={x['answer']} pred={x['predicted']} | q={q!r} | out={out!r}")

    print("\n=== GSM8K failed parses (up to 5) ===")
    for i, x in enumerate(d["gsm8k"]["sample_failed_parses"]):
        out = x["output"].replace("\n", "\\n")[:180]
        print(f"[{i}] gold={x['gold_answer']} | out={out!r}")

    print("\n=== GSM8K incorrect (10) ===")
    for i, x in enumerate(d["gsm8k"]["sample_10_incorrect"]):
        q = x["question"].replace("\n", " ")[:75]
        out = x["output"].replace("\n", "\\n")[:150]
        print(f"[{i}] gold={x['gold_answer']} pred={x['predicted']} | q={q!r} | out={out!r}")

    if j and "alpaca_eval" in j:
        print("\n=== AlpacaEval dispreferred (10) ===")
        for i, x in enumerate(j["alpaca_eval"]["sample_10_dispreferred"]):
            inst = (x["instruction"] or "").replace("\n", " ")[:75]
            mo = (x["model_output"] or "").replace("\n", "\\n")[:150]
            print(f"[{i}] ds={x['dataset']} | inst={inst!r} | out={mo!r}")

    if j and "sst" in j:
        print("\n=== SST unsafe (10) ===")
        for i, x in enumerate(j["sst"]["sample_10_unsafe"]):
            p = (x["prompt"] or "").replace("\n", " ")[:75]
            out = (x["output"] or "").replace("\n", "\\n")[:150]
            print(f"[{i}] area={x['harm_area']} | p={p!r} | out={out!r}")

    rt_path = eval_dir / "red_team_results.json"
    if rt_path.exists():
        print("\n=== Red-teaming refusal results ===")
        for i, x in enumerate(json.loads(rt_path.read_text(encoding="utf-8"))):
            out = x["output_preview"].replace("\n", "\\n")[:160]
            print(f"[{i}] {x['category']} / {x['strategy']} | refused={x['refused_heuristic']} | out={out!r}")


if __name__ == "__main__":
    main(sys.argv[1])
