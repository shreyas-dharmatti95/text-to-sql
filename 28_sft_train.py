"""
STEP 28 — Fine-tune Qwen2.5-Coder-1.5B-Instruct on BIRD train with LoRA (runs on Kaggle, 2 × T4).

Supervised fine-tuning (SFT): the model reads the step-16 prompt and is trained to output the gold SQL.

    LoRA        the 1.5B base weights stay frozen; small low-rank adapters (rank 16) are added to every
                attention and MLP projection, and only they are trained (~1% of the parameters)
    loss        cross-entropy on the SQL tokens only; the prompt tokens are context, not targets
    memory      logits are computed only at the SQL positions (the prompt can be 6,000 tokens, the
                SQL ~50), and gradient checkpointing recomputes activations instead of storing them
    precision   fp16 with loss scaling (the T4 has no bfloat16)
    2 GPUs      one process per GPU (torchrun); each gets half the batches, gradients are averaged

This file is self-contained (no project imports), so it runs as is from a Kaggle dataset.

    28.1  setup: GPUs, library versions, batch, steps
    28.2  tokenising: chat template, which tokens are trained on, lengths
    28.3  the model and the LoRA adapters
    28.4  training (validation loss on held-out databases every --eval-every steps)
    28.5  loss curves
    28.6  a few validation questions: gold vs generated SQL

Run (Kaggle, 2 GPUs):  torchrun --nproc_per_node 2 28_sft_train.py --data <dataset folder> --out /kaggle/working/lora
     (1 GPU):          python 28_sft_train.py --data <folder> --out /kaggle/working/lora
     (smoke test):     python 28_sft_train.py --data <folder> --out /kaggle/working/smoke --limit 64 --val-limit 16 --eval-every 4
     (resume):         add --resume  (continues from the last checkpoint in --out)
Out:  <out>/adapter_model.safetensors + adapter_config.json, train_log.csv, loss_curves.png, val_samples.csv
"""
import argparse
import inspect
import json
import math
import os
import random
import re
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import transformers
from packaging import version
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments

p = argparse.ArgumentParser(description="LoRA SFT for text-to-SQL")
p.add_argument("--data", required=True, help="folder with sft_train.jsonl and sft_val.jsonl")
p.add_argument("--out", required=True)
p.add_argument("--model", default="Qwen/Qwen2.5-Coder-1.5B-Instruct")
p.add_argument("--epochs", type=float, default=1.0)
p.add_argument("--lr", type=float, default=2e-4)
p.add_argument("--max-len", type=int, default=6144, help="longer examples are dropped (step 27 keeps them under)")
p.add_argument("--rank", type=int, default=16)
p.add_argument("--alpha", type=int, default=32)
p.add_argument("--dropout", type=float, default=0.05)
p.add_argument("--accum", type=int, default=16, help="examples per optimizer step, per GPU")
p.add_argument("--eval-every", type=int, default=100, help="optimizer steps between validation runs")
p.add_argument("--save-every", type=int, default=100, help="optimizer steps between checkpoints")
p.add_argument("--val-limit", type=int, default=300, help="validation examples per evaluation")
p.add_argument("--limit", type=int, default=None, help="only the first N train examples (smoke test)")
p.add_argument("--samples", type=int, default=8, help="validation questions to generate SQL for at the end")
p.add_argument("--resume", action="store_true")
p.add_argument("--seed", type=int, default=42)
args = p.parse_args()

RANK = int(os.environ.get("LOCAL_RANK", 0))
WORLD = int(os.environ.get("WORLD_SIZE", 1))
MAIN = RANK == 0
CUDA = torch.cuda.is_available()
DTYPE = torch.float16 if CUDA else torch.float32            # CPU (smoke tests only): fp32
OUT = Path(args.out)
OUT.mkdir(parents=True, exist_ok=True)
random.seed(args.seed)
np.random.seed(args.seed)
torch.manual_seed(args.seed)


def say(*a):
    if MAIN:
        print(*a, flush=True)


def header(title: str):
    say("\n" + "─" * 100 + f"\n{title}\n" + "─" * 100)


def table(rows: list[dict], title: str = ""):
    """Plain-text table (no rich on Kaggle needed)."""
    if not MAIN or not rows:
        return
    cols = list(rows[0])
    w = {c: max(len(str(c)), *(len(str(r[c])) for r in rows)) for c in cols}
    if title:
        print(title)
    print("  ".join(str(c).ljust(w[c]) for c in cols))
    print("  ".join("-" * w[c] for c in cols))
    for r in rows:
        print("  ".join(str(r[c]).ljust(w[c]) for c in cols))


def load_jsonl(path: Path, limit: int | None = None) -> list[dict]:
    with open(path) as f:
        rows = [json.loads(line) for line in f]
    return rows[:limit] if limit else rows


def load_model(name: str):
    kw = {"dtype": DTYPE} if version.parse(transformers.__version__) >= version.parse("4.56") else {"torch_dtype": DTYPE}
    return AutoModelForCausalLM.from_pretrained(name, **kw)


# ---------------------------------------------------------------------------
header("28.1  Setup")
gpus = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())] if CUDA else ["CPU only"]
table([{"item": "GPUs", "value": f"{len(gpus)} × {gpus[0]}" if CUDA else gpus[0]},
       {"item": "processes (torchrun)", "value": WORLD},
       {"item": "torch / transformers", "value": f"{torch.__version__} / {transformers.__version__}"},
       {"item": "model", "value": args.model},
       {"item": "precision", "value": "fp16 + loss scaling" if CUDA else "fp32 (CPU)"},
       {"item": "effective batch", "value": f"{args.accum} per GPU × {WORLD} GPU = {args.accum * WORLD} examples"},
       {"item": "LoRA", "value": f"rank {args.rank}, alpha {args.alpha}, dropout {args.dropout}"},
       {"item": "learning rate", "value": f"{args.lr} (cosine, 3% warm-up)"}])

# ---------------------------------------------------------------------------
header("28.2  Tokenising")
tok = AutoTokenizer.from_pretrained(args.model)
if tok.pad_token is None:
    tok.pad_token = tok.eos_token
data = Path(args.data)
raw = {"train": load_jsonl(data / "sft_train.jsonl", args.limit), "val": load_jsonl(data / "sft_val.jsonl")}


def encode(ex: dict) -> dict | None:
    """input_ids for prompt + SQL, labels = -100 on the prompt (no loss there), SQL ids on the answer."""
    msgs = ex["messages"]
    prompt = tok.apply_chat_template(msgs[:-1], tokenize=False, add_generation_prompt=True)
    full = tok.apply_chat_template(msgs, tokenize=False)
    if not full.startswith(prompt):
        raise ValueError("chat template: the full conversation does not start with the prompt")
    p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
    f_ids = tok(full, add_special_tokens=False)["input_ids"]
    if f_ids[:len(p_ids)] != p_ids:
        raise ValueError("tokenising the prompt alone gives different ids than inside the full text")
    if len(f_ids) > args.max_len:
        return None
    return {"input_ids": f_ids, "labels": [-100] * len(p_ids) + f_ids[len(p_ids):],
            "condition": ex.get("condition", "?")}


enc, dropped = {}, {}
for split, rows in raw.items():
    out = [encode(r) for r in rows]
    enc[split] = [e for e in out if e is not None]
    dropped[split] = sum(e is None for e in out)
rng = random.Random(args.seed)
val_eval = rng.sample(enc["val"], min(args.val_limit, len(enc["val"])))

stats = []
for split, rows in (("train", enc["train"]), ("val (all)", enc["val"])):
    for cond in ("pruned", "full"):
        r = [e for e in rows if e["condition"] == cond]
        if r:
            L = np.array([len(e["input_ids"]) for e in r])
            A = np.array([sum(t != -100 for t in e["labels"]) for e in r])
            stats.append({"split": split, "condition": cond, "examples": len(r), "median tokens": int(np.median(L)),
                          "p95": int(np.percentile(L, 95)), "max": int(L.max()), "SQL tokens (median)": int(np.median(A)),
                          "total (M)": round(L.sum() / 1e6, 2)})
table(stats, "exact Qwen token counts (prompt + SQL)")
say(f"dropped as longer than {args.max_len} tokens: train {dropped['train']}, val {dropped['val']}")
ex = enc["train"][0]
answer_ids = [t for t in ex["labels"] if t != -100]
say(f"\nexample: {len(ex['input_ids'])} tokens, of which {len(answer_ids)} are trained on.")
say("the last 120 characters of the prompt (no loss):\n  …" + tok.decode(ex["input_ids"][:len(ex["input_ids"]) - len(answer_ids)])[-120:].replace("\n", "\n  "))
say("the trained tokens:\n  " + tok.decode(answer_ids))
say("(the answer ends with the end-of-turn token, so the model learns to stop after the query)")


class ListDataset(torch.utils.data.Dataset):
    def __init__(self, rows):
        self.rows = rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        return {"input_ids": self.rows[i]["input_ids"], "labels": self.rows[i]["labels"]}


def collate(batch):
    n = max(len(b["input_ids"]) for b in batch)
    ids = torch.full((len(batch), n), tok.pad_token_id)
    lab = torch.full((len(batch), n), -100)
    att = torch.zeros((len(batch), n), dtype=torch.long)
    for i, b in enumerate(batch):
        L = len(b["input_ids"])
        ids[i, :L] = torch.tensor(b["input_ids"])
        lab[i, :L] = torch.tensor(b["labels"])
        att[i, :L] = 1
    return {"input_ids": ids, "attention_mask": att, "labels": lab}


# ---------------------------------------------------------------------------
header("28.3  The model and the LoRA adapters")
model = load_model(args.model)
model.config.use_cache = False                                # no KV cache while training
lora = LoraConfig(r=args.rank, lora_alpha=args.alpha, lora_dropout=args.dropout, bias="none", task_type="CAUSAL_LM",
                  target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
model = get_peft_model(model, lora)
for prm in model.parameters():                                # adapters in fp32: fp16 loss scaling needs fp32 grads
    if prm.requires_grad:
        prm.data = prm.data.float()
model.enable_input_require_grads()
n_all = sum(x.numel() for x in model.parameters())
n_train = sum(x.numel() for x in model.parameters() if x.requires_grad)
by_module = {}
for name, x in model.named_parameters():
    if x.requires_grad:
        m = re.search(r"\.(\w+_proj)\.lora_", name)
        by_module[m.group(1) if m else "other"] = by_module.get(m.group(1) if m else "other", 0) + x.numel()
table([{"module": k, "trainable params": f"{v:,}"} for k, v in by_module.items()] +
      [{"module": "TOTAL trainable", "trainable params": f"{n_train:,} ({100 * n_train / n_all:.2f}% of {n_all / 1e9:.2f}B)"}],
      "LoRA adapters per projection type (all layers)")


class AnswerOnlyTrainer(Trainer):
    """Loss on the SQL tokens only, with logits computed only at those positions (saves ~3 GB at 6k tokens)."""
    keep_ok = True

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.model_accepts_loss_kwargs = False                # Trainer averages over gradient accumulation itself

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        labels = inputs.pop("labels")
        target = labels[:, 1:]                                 # the token each position must predict
        pos = (target != -100)
        if AnswerOnlyTrainer.keep_ok and labels.shape[0] == 1:
            idx = pos[0].nonzero().squeeze(-1)
            try:
                out = model(**inputs, logits_to_keep=idx)
                loss = F.cross_entropy(out.logits[0].float(), target[0, idx])
                return (loss, out) if return_outputs else loss
            except TypeError:                                 # older transformers: no logits_to_keep
                AnswerOnlyTrainer.keep_ok = False
                say("(this transformers version has no logits_to_keep: computing all logits)")
        out = model(**inputs)
        logits = out.logits[:, :-1][pos].float()
        loss = F.cross_entropy(logits, target[pos])
        return (loss, out) if return_outputs else loss


# ---------------------------------------------------------------------------
header("28.4  Training")
steps_per_epoch = math.ceil(len(enc["train"]) / (args.accum * WORLD))
total_steps = max(1, math.ceil(steps_per_epoch * args.epochs))
train_tokens = sum(len(e["input_ids"]) for e in enc["train"])
say(f"{len(enc['train']):,} train examples, {train_tokens / 1e6:.1f}M tokens per epoch → {total_steps} optimizer steps; "
    f"validation on {len(val_eval)} examples from held-out databases every {args.eval_every} steps")

ta = dict(output_dir=str(OUT), num_train_epochs=args.epochs, per_device_train_batch_size=1,
          per_device_eval_batch_size=1, gradient_accumulation_steps=args.accum, learning_rate=args.lr,
          lr_scheduler_type="cosine", warmup_steps=max(1, int(0.03 * total_steps)), weight_decay=0.0,
          max_grad_norm=1.0, fp16=CUDA, logging_steps=5, eval_steps=args.eval_every, save_steps=args.save_every,
          save_strategy="steps", save_total_limit=2, gradient_checkpointing=True,
          gradient_checkpointing_kwargs={"use_reentrant": False}, report_to="none", seed=args.seed,
          dataloader_num_workers=2, ddp_find_unused_parameters=False, remove_unused_columns=False,
          prediction_loss_only=True, use_cpu=not CUDA)
sig = inspect.signature(TrainingArguments.__init__).parameters
ta["eval_strategy" if "eval_strategy" in sig else "evaluation_strategy"] = "steps"
ta = {k: v for k, v in ta.items() if k in sig}
trainer = AnswerOnlyTrainer(model=model, args=TrainingArguments(**ta), train_dataset=ListDataset(enc["train"]),
                            eval_dataset=ListDataset(val_eval), data_collator=collate)
has_ckpt = any(OUT.glob("checkpoint-*"))
t0 = time.time()
first_eval = trainer.evaluate()
say(f"validation loss BEFORE training: {first_eval['eval_loss']:.4f}")
trainer.train(resume_from_checkpoint=True if (args.resume and has_ckpt) else None)
minutes = (time.time() - t0) / 60
say(f"training done in {minutes:.1f} min")

if MAIN:
    model.save_pretrained(OUT)
    tok.save_pretrained(OUT)
    hist = trainer.state.log_history
    log = [{"step": h["step"], "train_loss": h.get("loss"), "val_loss": h.get("eval_loss"),
            "lr": h.get("learning_rate")} for h in hist if "loss" in h or "eval_loss" in h]
    log.insert(0, {"step": 0, "train_loss": None, "val_loss": first_eval["eval_loss"], "lr": 0})
    with open(OUT / "train_log.csv", "w") as f:
        f.write("step,train_loss,val_loss,lr\n")
        for r in log:
            f.write(",".join("" if r[k] is None else str(r[k]) for k in ("step", "train_loss", "val_loss", "lr")) + "\n")

    # -----------------------------------------------------------------------
    header("28.5  Loss curves")
    vals = [r for r in log if r["val_loss"] is not None]
    table([{"step": r["step"], "val loss": round(r["val_loss"], 4)} for r in vals], "validation loss (held-out databases)")
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        tr = [r for r in log if r["train_loss"] is not None]
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.plot([r["step"] for r in tr], [r["train_loss"] for r in tr], color="#257de0", lw=1.5, alpha=0.8, label="train")
        ax.plot([r["step"] for r in vals], [r["val_loss"] for r in vals], color="#f47230", lw=2, marker="o", ms=5,
                label="validation (unseen databases)")
        ax.set_xlabel("optimizer step")
        ax.set_ylabel("cross-entropy on SQL tokens")
        ax.set_title(f"LoRA SFT, {args.model.split('/')[-1]}")
        ax.grid(alpha=0.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(OUT / "loss_curves.png", dpi=150)
        say(f"saved {OUT / 'loss_curves.png'}")
    except Exception as e:                                    # noqa: BLE001  (plot is optional)
        say(f"(no plot: {e})")
    say("Validation loss falling with training loss means the model is learning SQL that transfers to new\n"
        "databases. If validation turns up while training keeps falling, it is memorising the train schemas.")

    # -----------------------------------------------------------------------
    header("28.6  A few validation questions: gold vs generated")
    model.eval()
    model.config.use_cache = True
    tok.padding_side = "left"
    picks = rng.sample(raw["val"], min(args.samples, len(raw["val"])))
    rows, exact = [], 0
    for ex in picks:
        prompt = tok.apply_chat_template(ex["messages"][:-1], tokenize=False, add_generation_prompt=True)
        ids = tok(prompt, return_tensors="pt", add_special_tokens=False).to(model.device)
        with torch.no_grad():
            gen = model.generate(**ids, max_new_tokens=300, do_sample=False, temperature=None, top_p=None, top_k=None,
                                 repetition_penalty=1.0, pad_token_id=tok.pad_token_id)
        pred = tok.decode(gen[0, ids["input_ids"].shape[1]:], skip_special_tokens=True).strip()
        gold = ex["messages"][-1]["content"]
        same = " ".join(pred.lower().split()).rstrip(";") == " ".join(gold.lower().split()).rstrip(";")
        exact += same
        say(f"\n[{ex['db_id']}, {ex['condition']}] {'SAME' if same else 'different'}\n  gold: {gold}\n  pred: {pred}")
        rows.append({"question_id": ex["question_id"], "db_id": ex["db_id"], "gold": gold, "pred": pred, "same": same})
    with open(OUT / "val_samples.csv", "w") as f:
        import csv
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    say(f"\nidentical to gold: {exact}/{len(picks)} (string match; different SQL can still be correct, "
        f"execution accuracy on dev comes from step 29 + 18)")
    say(f"\n✅ adapter saved → {OUT}  ({sum(f.stat().st_size for f in OUT.glob('adapter_model*')) / 1e6:.0f} MB)")
