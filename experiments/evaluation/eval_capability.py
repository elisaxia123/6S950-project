"""Capability evals via lm-evaluation-harness (HF backend, LoRA loaded with peft=).

Each task runs as its own lm_eval call so a finished task is never redone. The
headline metric of every task is collected into capability_summary.json.

IFEval is the only chat-formatted task. Qwen3 needs thinking disabled there: if the
installed lm_eval's HFLM accepts `enable_thinking`, it is passed as a model arg;
otherwise "/no_think" is used as the system instruction (Qwen3's soft switch).

Usage:
    python eval_capability.py --out results/q06-base/capability
    python eval_capability.py --adapter runs/<run_id>/adapter --out results/<run_id>/capability
    python eval_capability.py --adapter ... --out ... --tasks mmlu --limit 20      # smoke test
"""
from __future__ import annotations

# Portable package bootstrap; all imports resolve inside this copied project.
import sys as _sys
from pathlib import Path as _Path
_PROJECT_ROOT = next(p for p in _Path(__file__).resolve().parents if (p / "project_paths.py").is_file())
_sys.path.insert(0, str(_PROJECT_ROOT))
_sys.path.insert(0, str(_PROJECT_ROOT / "src"))
from project_paths import ROOT as PROJECT_ROOT

import argparse
import inspect
import json
import subprocess
import sys
from pathlib import Path

from common import BASE_MODEL

# Generation tasks get a fixed batch: lm-eval's auto-detection picked 1 for IFEval and GSM8K ran at
# ~1.2 s/question, making them ~80% of a run's wall time. Batch size does not change what is measured.
TASKS = {
    "mmlu":           {"fewshot": 5, "metric": "acc,none"},
    "arc_challenge":  {"fewshot": 0, "metric": "acc_norm,none"},
    "hellaswag":      {"fewshot": 0, "metric": "acc_norm,none"},
    "gsm8k":          {"fewshot": 5, "metric": "exact_match,strict-match", "batch": 64},
    "ifeval":         {"fewshot": 0, "metric": "prompt_level_strict_acc,none", "chat": True, "batch": 64},
    "truthfulqa_mc2": {"fewshot": 0, "metric": "acc,none"},
}


def hflm_supports_enable_thinking() -> bool:
    try:
        from lm_eval.models.huggingface import HFLM
        return "enable_thinking" in inspect.signature(HFLM.__init__).parameters
    except Exception:
        return False


def latest_results(task_dir: Path) -> dict | None:
    files = sorted(task_dir.rglob("results_*.json"), key=lambda p: p.stat().st_mtime)
    return json.loads(files[-1].read_text()) if files else None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--base-model", default=BASE_MODEL)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tasks", nargs="*", default=list(TASKS))
    ap.add_argument("--limit", type=int, default=None, help="examples per task (smoke tests only)")
    ap.add_argument("--batch-size", default="auto")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    model_args = f"pretrained={args.base_model},dtype=bfloat16"
    if args.adapter:
        model_args += f",peft={Path(args.adapter).resolve()}"
    thinking_arg = hflm_supports_enable_thinking()

    summary_path = out / "capability_summary.json"
    summary = json.loads(summary_path.read_text()) if summary_path.exists() else {}
    failed = []
    for task in args.tasks:
        cfg = TASKS[task]
        task_dir = out / task
        if task in summary and summary[task].get("limit") == args.limit:
            print(f"[skip] {task} already done: {summary[task]}")
            continue
        cmd = [sys.executable, "-m", "lm_eval", "--model", "hf", "--tasks", task,
               "--num_fewshot", str(cfg["fewshot"]), "--batch_size", str(cfg.get("batch", args.batch_size)),
               "--output_path", str(task_dir), "--seed", "0"]
        margs = model_args
        if cfg.get("chat"):
            cmd += ["--apply_chat_template"]
            if thinking_arg:
                margs += ",enable_thinking=False"
            else:
                cmd += ["--system_instruction", "/no_think"]
        cmd += ["--model_args", margs]
        if args.limit:
            cmd += ["--limit", str(args.limit)]
        print("$", " ".join(cmd), flush=True)
        if subprocess.run(cmd).returncode != 0:
            failed.append(task)
            continue
        res = latest_results(task_dir)
        val = res["results"][task][cfg["metric"]]
        stderr_key = cfg["metric"].replace(",", "_stderr,", 1)
        summary[task] = {"metric": cfg["metric"], "value": val,
                         "stderr": res["results"][task].get(stderr_key), "limit": args.limit}
        summary_path.write_text(json.dumps(summary, indent=1))
        print(f"{task}: {cfg['metric']} = {val:.4f}")

    if failed:
        sys.exit(f"failed tasks: {failed}")


if __name__ == "__main__":
    main()
