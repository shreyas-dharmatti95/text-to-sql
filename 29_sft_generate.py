"""
STEP 29 — Generate SQL for every dev prompt with the base or the fine-tuned model (runs on Kaggle).

The same 7,670 prompts (1,534 dev questions × 5 schema conditions) that gpt-4.1-mini and Qwen3-Coder
answered, with the same decoding: greedy (temperature 0), at most 400 new tokens. Run it twice:

    base   Qwen2.5-Coder-1.5B-Instruct as downloaded         → how good is a small model out of the box
    sft    the same model + the LoRA adapter from step 28     → what fine-tuning on BIRD train adds

Prompts are sorted by length and batched up to a token budget, so short pruned prompts go 32 at a time
and long full-schema prompts a few at a time. With 2 GPUs, run 2 shards in parallel (one per GPU).
Answers are appended to a part file as they come, so a stopped run resumes where it left off.

    29.1  plan: prompts per condition, already done, batches
    29.2  generating
    29.3  (--merge) combine the shards into the generations_*.parquet that step 18 scores

Run:  CUDA_VISIBLE_DEVICES=0 python 29_sft_generate.py --data <folder> --name qwen2.5-coder-1.5b-base --shard 0 --num-shards 2
      CUDA_VISIBLE_DEVICES=1 python 29_sft_generate.py --data <folder> --name qwen2.5-coder-1.5b-base --shard 1 --num-shards 2
      python 29_sft_generate.py --data <folder> --name qwen2.5-coder-1.5b-base --merge
      (fine-tuned: the same three with --adapter /kaggle/working/lora --name qwen2.5-coder-1.5b-sft)
Out:  <out>/generations_local-<name>_dev_test.parquet and _dev_promptdev.parquet
      → copy to outputs/data/ on the Mac, then:  python 18_execute_and_score.py --provider local --model <name> --set test
"""
import argparse
import json
import re
import time
from pathlib import Path

import torch
import transformers
from packaging import version
from transformers import AutoModelForCausalLM, AutoTokenizer

p = argparse.ArgumentParser(description="Generate SQL for the dev prompts")
p.add_argument("--data", required=True, help="folder with dev_prompts.jsonl")
p.add_argument("--name", required=True, help="model name for the file names, e.g. qwen2.5-coder-1.5b-sft")
p.add_argument("--model", default="Qwen/Qwen2.5-Coder-1.5B-Instruct")
p.add_argument("--adapter", default=None, help="LoRA adapter folder from step 28 (omit for the base model)")
p.add_argument("--out", default="/kaggle/working")
p.add_argument("--shard", type=int, default=0)
p.add_argument("--num-shards", type=int, default=1)
p.add_argument("--max-new-tokens", type=int, default=400)
p.add_argument("--token-budget", type=int, default=48_000, help="max (batch size × longest prompt) per batch")
p.add_argument("--max-batch", type=int, default=32)
p.add_argument("--conditions", default="full,ours,ours_plus,bm25,oracle")
p.add_argument("--limit", type=int, default=None, help="only the first N questions (smoke test)")
p.add_argument("--merge", action="store_true", help="combine the shard files into parquet and stop")
args = p.parse_args()

OUT = Path(args.out)
OUT.mkdir(parents=True, exist_ok=True)
TAG = re.sub(r"[^A-Za-z0-9.]+", "-", f"local-{args.name}").strip("-").lower()   # = llm_client's Provider.tag
CONDS = [c for c in args.conditions.split(",") if c]


def part_path(i: int) -> Path:
    return OUT / f"gen_{TAG}_part{i}.jsonl"


def table(rows: list[dict], title: str = ""):
    if not rows:
        return
    cols = list(rows[0])
    w = {c: max(len(str(c)), *(len(str(r[c])) for r in rows)) for c in cols}
    if title:
        print(title)
    print("  ".join(str(c).ljust(w[c]) for c in cols))
    print("  ".join("-" * w[c] for c in cols))
    for r in rows:
        print("  ".join(str(r[c]).ljust(w[c]) for c in cols))


def extract_sql(text: str) -> str:
    """Same as llm_client.extract_sql: first fenced block if any, no 'SQL:' prefix, no trailing ';'."""
    if not text:
        return ""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S | re.I)
    m = re.search(r"```(?:sql|sqlite)?\s*(.*?)```", text, re.S | re.I)
    sql = m.group(1) if m else text
    sql = re.sub(r"^\s*(?:sql|sqlite)\s*:\s*", "", sql.strip(), flags=re.I)
    return sql.strip().rstrip(";").strip()


# ---------------------------------------------------------------------------
if args.merge:
    import pandas as pd
    print("─" * 100 + f"\n29.3  Merge shards for {TAG}\n" + "─" * 100)
    recs = [json.loads(line) for f in sorted(OUT.glob(f"gen_{TAG}_part*.jsonl")) for line in open(f)]
    G = pd.DataFrame(recs).drop_duplicates(["question_id", "condition"], keep="last")
    G["repeat"], G["cached"], G["model"] = 0, False, TAG
    cols = ["question_id", "db_id", "condition", "repeat", "raw", "sql", "prompt_tokens", "completion_tokens",
            "latency_s", "cached", "error", "model"]
    expected = sum(1 for line in open(Path(args.data) / "dev_prompts.jsonl")
                   if json.loads(line)["condition"] in CONDS)
    print(f"{len(G):,} answers from {len(list(OUT.glob(f'gen_{TAG}_part*.jsonl')))} shard files "
          f"(expected {expected:,}{'' if args.limit is None else ', fewer with --limit'})")
    summ = (G.groupby("condition").agg(answers=("sql", "size"), empty_sql=("sql", lambda s: (s == "").sum()),
                                       prompt_tokens=("prompt_tokens", "mean"), output_tokens=("completion_tokens", "mean"),
                                       sec_per_answer=("latency_s", "mean")).round(2).reset_index())
    table(summ.to_dict("records"), "per condition")
    for qset in ("test", "promptdev"):
        part = G[G.split_set == qset][cols].sort_values(["question_id", "condition"]).reset_index(drop=True)
        path = OUT / f"generations_{TAG}_dev_{qset}.parquet"
        part.to_parquet(path, index=False)
        print(f"✅ {len(part):,} answers → {path}")
    ex = G[G.sql != ""].iloc[0]
    print(f"\nexample (question {ex.question_id}, {ex.condition}):\n  {ex.sql}")
    raise SystemExit(0)

# ---------------------------------------------------------------------------
print("─" * 100 + f"\n29.1  Plan: {TAG}, shard {args.shard + 1} of {args.num_shards}\n" + "─" * 100)
prompts = [json.loads(line) for line in open(Path(args.data) / "dev_prompts.jsonl")]
prompts = [r for r in prompts if r["condition"] in CONDS]
if args.limit:
    keep = sorted({r["question_id"] for r in prompts})[: args.limit]
    prompts = [r for r in prompts if r["question_id"] in set(keep)]
prompts = [r for i, r in enumerate(sorted(prompts, key=lambda r: (r["question_id"], r["condition"])))
           if i % args.num_shards == args.shard]
done = set()
if part_path(args.shard).exists():
    done = {(r["question_id"], r["condition"]) for r in map(json.loads, open(part_path(args.shard)))}
todo = [r for r in prompts if (r["question_id"], r["condition"]) not in done]

CUDA = torch.cuda.is_available()
DTYPE = torch.float16 if CUDA else torch.float32
tok = AutoTokenizer.from_pretrained(args.adapter or args.model)
tok.padding_side = "left"
if tok.pad_token is None:
    tok.pad_token = tok.eos_token
for r in todo:
    r["text"] = tok.apply_chat_template(r["messages"], tokenize=False, add_generation_prompt=True)
    r["ids"] = tok(r["text"], add_special_tokens=False)["input_ids"]
todo.sort(key=lambda r: -len(r["ids"]))                       # longest first: an out-of-memory shows up at once

batches, i = [], 0
while i < len(todo):
    longest = len(todo[i]["ids"]) + args.max_new_tokens
    bs = max(1, min(args.max_batch, args.token_budget // longest))
    batches.append(todo[i:i + bs])
    i += bs
by_cond = {}
for r in prompts:
    c = by_cond.setdefault(r["condition"], {"condition": r["condition"], "prompts": 0, "done": 0})
    c["prompts"] += 1
    c["done"] += (r["question_id"], r["condition"]) in done
table(list(by_cond.values()), "this shard")
print(f"to generate: {len(todo):,} in {len(batches)} batches  ·  model {args.model}"
      f"{' + adapter ' + args.adapter if args.adapter else ' (base)'}  ·  greedy, max {args.max_new_tokens} new tokens")
if not todo:
    print("nothing to do (run --merge)")
    raise SystemExit(0)

kw = {"dtype": DTYPE} if version.parse(transformers.__version__) >= version.parse("4.56") else {"torch_dtype": DTYPE}
model = AutoModelForCausalLM.from_pretrained(args.model, **kw)
if args.adapter:
    from peft import PeftModel
    model = PeftModel.from_pretrained(model, args.adapter).merge_and_unload()   # adapter folded into the weights
model.to("cuda" if CUDA else "cpu").eval()
GEN = dict(max_new_tokens=args.max_new_tokens, do_sample=False, temperature=None, top_p=None, top_k=None,
           repetition_penalty=1.0, pad_token_id=tok.pad_token_id)  # Qwen's default config samples: switch it off


def generate(batch: list[dict]) -> list[dict]:
    n = max(len(r["ids"]) for r in batch)
    ids = torch.full((len(batch), n), tok.pad_token_id)
    att = torch.zeros((len(batch), n), dtype=torch.long)
    for j, r in enumerate(batch):
        ids[j, n - len(r["ids"]):] = torch.tensor(r["ids"])
        att[j, n - len(r["ids"]):] = 1
    t0 = time.time()
    with torch.no_grad():
        out = model.generate(input_ids=ids.to(model.device), attention_mask=att.to(model.device), **GEN)
    sec = (time.time() - t0) / len(batch)
    recs = []
    for j, r in enumerate(batch):
        new = out[j, n:].tolist()
        stop = [k for k, t in enumerate(new) if t in (tok.pad_token_id, tok.eos_token_id)]
        new = new[:stop[0]] if stop else new
        raw = tok.decode(new, skip_special_tokens=True)
        recs.append({"question_id": r["question_id"], "db_id": r["db_id"], "condition": r["condition"],
                     "split_set": r["split_set"], "raw": raw, "sql": extract_sql(raw), "prompt_tokens": len(r["ids"]),
                     "completion_tokens": len(new), "latency_s": round(sec, 3), "error": ""})
    return recs


# ---------------------------------------------------------------------------
print("─" * 100 + "\n29.2  Generating\n" + "─" * 100)
t_start, n_done = time.time(), 0
queue = list(batches)
with open(part_path(args.shard), "a") as f:
    while queue:
        batch = queue.pop(0)
        try:
            recs = generate(batch)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            if len(batch) == 1:
                r = batch[0]
                recs = [{"question_id": r["question_id"], "db_id": r["db_id"], "condition": r["condition"],
                         "split_set": r["split_set"], "raw": "", "sql": "", "prompt_tokens": len(r["ids"]),
                         "completion_tokens": 0, "latency_s": 0.0, "error": "out of memory"}]
            else:
                half = len(batch) // 2
                queue[:0] = [batch[:half], batch[half:]]       # split and retry
                print(f"  out of memory at batch size {len(batch)} ({len(batch[0]['ids'])} tokens): splitting")
                continue
        for rec in recs:
            f.write(json.dumps(rec) + "\n")
        f.flush()
        n_done += len(recs)
        el = time.time() - t_start
        if n_done == len(recs) or n_done // 200 != (n_done - len(recs)) // 200 or not queue:
            rate = n_done / el
            print(f"  {n_done:5d}/{len(todo)}  {rate:5.1f} answers/s  "
                  f"eta {(len(todo) - n_done) / max(rate, 1e-9) / 60:5.1f} min  "
                  f"(batch {len(batch)} × {len(batch[0]['ids'])} tokens)  e.g. {recs[0]['sql'][:70]}", flush=True)
print(f"✅ shard {args.shard}: {n_done:,} answers in {(time.time() - t_start) / 60:.1f} min → {part_path(args.shard)}")
