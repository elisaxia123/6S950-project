"""LoRA SFT of Qwen3-0.6B on one pure-source training dataset (HF transformers + peft).

Each row is rendered exactly the way the evals prompt the model:
    prompt     = chat_template(messages[:-1], add_generation_prompt=True, enable_thinking=False)
    completion = assistant content + "<|im_end|>"
Loss is on completion tokens only. Rows are right-truncated to --max-len; rows whose
prompt alone exceeds the limit are dropped (counted in train_summary.json).

Outputs in --out:
  adapter/              LoRA weights + tokenizer
  train_log.jsonl       per-step loss / lr / grad-norm
  train_summary.json    config, row stats, steps, held-out loss before/after
  DONE                  written last; the orchestrator skips runs that have it

Usage:
    python train_lora.py --data data/q06-dolci-cu-d025-n1000-s0.jsonl --out runs/q06-dolci-cu-d025-n1000-s0 --seed 0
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
import json
import math
import time
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model
from transformers import (AutoModelForCausalLM, AutoTokenizer, Trainer, TrainerCallback, TrainingArguments,
                          set_seed)

from common import BASE_MODEL, BASE_REVISION, TRAIN_DEFAULTS, load_jsonl

LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def encode(rows: list[dict], tok, max_len: int) -> tuple[list[dict], dict]:
    out, stats = [], {"rows_in": len(rows), "dropped_long_prompt": 0, "truncated": 0}
    end = tok.convert_tokens_to_ids("<|im_end|>")
    for r in rows:
        msgs = r["messages"]
        assert msgs[-1]["role"] == "assistant", "last message must be the assistant turn"
        prompt = tok.apply_chat_template(msgs[:-1], tokenize=False, add_generation_prompt=True,
                                         enable_thinking=False)
        p_ids = tok.encode(prompt, add_special_tokens=False)
        c_ids = tok.encode(msgs[-1]["content"], add_special_tokens=False) + [end]
        if len(p_ids) >= max_len - 16:
            stats["dropped_long_prompt"] += 1
            continue
        if len(p_ids) + len(c_ids) > max_len:
            stats["truncated"] += 1
            c_ids = c_ids[:max_len - len(p_ids)]
        out.append({"input_ids": p_ids + c_ids, "labels": [-100] * len(p_ids) + c_ids})
    stats["rows_used"] = len(out)
    stats["completion_tokens"] = sum(sum(l != -100 for l in x["labels"]) for x in out)
    return out, stats


class Collator:
    def __init__(self, pad_id: int):
        self.pad_id = pad_id

    def __call__(self, batch):
        L = max(len(x["input_ids"]) for x in batch)
        ids = torch.full((len(batch), L), self.pad_id, dtype=torch.long)
        labels = torch.full((len(batch), L), -100, dtype=torch.long)
        attn = torch.zeros((len(batch), L), dtype=torch.long)
        for i, x in enumerate(batch):
            n = len(x["input_ids"])
            ids[i, :n] = torch.tensor(x["input_ids"])
            labels[i, :n] = torch.tensor(x["labels"])
            attn[i, :n] = 1
        return {"input_ids": ids, "labels": labels, "attention_mask": attn}


class JsonlLogger(TrainerCallback):
    def __init__(self, path: Path):
        self.f = open(path, "w")

    def on_log(self, args, state, control, logs=None, **kw):
        self.f.write(json.dumps({"step": state.global_step, **(logs or {})}) + "\n")
        self.f.flush()


def main():
    d = TRAIN_DEFAULTS
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--heldout", default=None, help="jsonl for held-out loss (before and after training)")
    ap.add_argument("--base-model", default=BASE_MODEL)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--lr", type=float, default=d["lr"])
    ap.add_argument("--epochs", type=float, default=d["epochs"])
    ap.add_argument("--max-steps", type=int, default=None, help="overrides --epochs (matched-steps control)")
    ap.add_argument("--batch-size", type=int, default=d["batch_size"], help="effective batch size")
    ap.add_argument("--micro-batch", type=int, default=2,
                    help="per-device batch; grad-accum fills the rest. 8 OOMs a 44GB L40S: logits for 8 x 2048 tokens "
                         "x 152k vocab are ~10GB in fp32 before backward")
    ap.add_argument("--lora-rank", type=int, default=d["lora_rank"])
    ap.add_argument("--lora-alpha", type=int, default=d["lora_alpha"])
    ap.add_argument("--lora-dropout", type=float, default=d["lora_dropout"])
    ap.add_argument("--max-len", type=int, default=d["max_len"])
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    set_seed(args.seed)
    assert args.batch_size % args.micro_batch == 0, "--batch-size must be a multiple of --micro-batch"

    tok = AutoTokenizer.from_pretrained(args.base_model, revision=BASE_REVISION)
    tok.padding_side = "right"
    train_rows, stats = encode(load_jsonl(Path(args.data)), tok, args.max_len)
    held_rows = encode(load_jsonl(Path(args.heldout)), tok, args.max_len)[0] if args.heldout else None

    model = AutoModelForCausalLM.from_pretrained(args.base_model, revision=BASE_REVISION, dtype=torch.bfloat16,
                                                 attn_implementation="sdpa")
    model = get_peft_model(model, LoraConfig(r=args.lora_rank, lora_alpha=args.lora_alpha,
                                             lora_dropout=args.lora_dropout, target_modules=LORA_TARGETS,
                                             task_type="CAUSAL_LM"))
    model.print_trainable_parameters()

    # 3% linear warmup, as an explicit step count (transformers 5 removed warmup_ratio)
    accum = args.batch_size // args.micro_batch
    steps_per_epoch = max(1, math.ceil(len(train_rows) / args.micro_batch) // accum)
    total_steps = args.max_steps or math.ceil(args.epochs * steps_per_epoch)
    targs = TrainingArguments(
        output_dir=str(out / "hf"),
        per_device_train_batch_size=args.micro_batch,
        per_device_eval_batch_size=args.micro_batch,
        gradient_accumulation_steps=accum,
        learning_rate=args.lr,
        num_train_epochs=args.epochs,
        max_steps=args.max_steps or -1,
        lr_scheduler_type="cosine",
        warmup_steps=max(1, round(0.03 * total_steps)),
        bf16=True,
        logging_steps=1,
        save_strategy="no",
        eval_strategy="no",
        report_to=[],
        seed=args.seed,
        data_seed=args.seed,     # no length grouping: batches mix lengths as in AF
        remove_unused_columns=False,
        dataloader_drop_last=False,
    )
    trainer = Trainer(model=model, args=targs, train_dataset=train_rows, eval_dataset=held_rows,
                      data_collator=Collator(tok.pad_token_id), callbacks=[JsonlLogger(out / "train_log.jsonl")])

    held_before = trainer.evaluate()["eval_loss"] if held_rows else None
    t0 = time.time()
    result = trainer.train()
    held_after = trainer.evaluate()["eval_loss"] if held_rows else None

    model.save_pretrained(out / "adapter")
    tok.save_pretrained(out / "adapter")
    losses = [h["loss"] for h in trainer.state.log_history if "loss" in h]
    summary = {
        "args": vars(args), "data_stats": stats,
        "global_steps": trainer.state.global_step, "train_seconds": round(time.time() - t0, 1),
        "train_loss_mean": result.training_loss,
        "train_loss_first": losses[0] if losses else None, "train_loss_last": losses[-1] if losses else None,
        "heldout_loss_before": held_before, "heldout_loss_after": held_after,
        "heldout_ppl_after": math.exp(held_after) if held_after is not None else None,
    }
    (out / "train_summary.json").write_text(json.dumps(summary, indent=1))
    (out / "DONE").write_text(time.strftime("%Y-%m-%dT%H:%M:%S"))
    print(json.dumps({k: v for k, v in summary.items() if k != "args"}, indent=1))


if __name__ == "__main__":
    main()
