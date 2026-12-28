"""
llm_client.py — ask an LLM for SQL, whichever provider, with caching, rate limits and retries.

Providers (pick with --provider in 17_generate_sql.py):
    azure            Azure OpenAI / Microsoft Foundry "v1" endpoint   (.env: AZURE_OPENAI_*)
    ollama           local model on your Mac via Ollama                (default qwen2.5-coder:7b)
    openai_compat    any OpenAI-compatible API: OpenRouter, Gemini's OpenAI endpoint, ... (.env: COMPAT_*)
    gold             TEST ONLY: returns the gold SQL       → scoring must give 100% execution accuracy
    gold-if-covered  TEST ONLY: gold SQL if the schema holds every gold column, else a dead query
                                                          → execution accuracy must equal schema coverage

Every answer is cached on disk, keyed by (model, exact messages, settings, repeat number):
    outputs/llm_cache/<model tag>/<ab>/<sha256>.json
So a crash, Ctrl-C or a daily rate limit loses nothing: run the same command again and it
continues. Re-running the analysis never pays for a call twice.

.env (in the project folder, never committed):
    AZURE_OPENAI_BASE_URL=https://<resource>.services.ai.azure.com/openai/v1/
    AZURE_OPENAI_API_KEY=...
    AZURE_OPENAI_DEPLOYMENT=gpt-4.1-mini        (default deployment; others via --model <deployment name>)
    AZURE_OPENAI_RPM=200            (optional: your deployment's limits)
    AZURE_OPENAI_WORKERS=8          (optional: parallel requests; raise for a self-hosted managed-compute model)
    AZURE_OPENAI_TPM=200000
    PRICE_IN_PER_M=0.40             (optional: USD per 1M tokens, only for the cost estimate;
    PRICE_OUT_PER_M=1.60             used for models not in MODEL_PRICES below)
    REASONING_EFFORT=low            (optional: for reasoning models such as gpt-6-luna; default low)

Reasoning models (GPT-5.x, GPT-6.x, o-series; detected from the deployment name, so name the
deployment after the model, e.g. "gpt-6-luna") get different settings: no temperature,
reasoning_effort instead, and max_completion_tokens (which also covers the hidden reasoning tokens,
billed as output). Their tag includes the effort: azure-gpt-6-luna-low.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import threading
import time
import uuid
from collections import deque
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass

import config

CACHE_DIR = config.OUT_DIR / "llm_cache"
GEN_PARAMS = {"temperature": 0, "max_tokens": 400}     # same for every (non-reasoning) provider and condition
REASONING_MAX_TOKENS = 4000          # reasoning + answer; generous so the SQL is never cut off
REASONING_RE = re.compile(r"gpt-?[56]|(^|[^a-z0-9])o[1-9]", re.I)
# USD per 1M tokens (input, output), Azure Global Standard list prices, checked 2026-12-25.
# Matched by substring of the deployment name; .env PRICE_*_PER_M covers anything else.
MODEL_PRICES = {"gpt-4.1-mini": (0.40, 1.60), "gpt-6-luna": (0.10, 0.50), "gpt-5.6-luna": (0.20, 1.20),
                "gpt-5.4-mini": (0.75, 4.50), "gpt-5.4-nano": (0.20, 1.25),
                "gpt-5-mini": (0.25, 2.00), "gpt-5-nano": (0.05, 0.40),         # 2025 list prices
                "gpt-4.1-nano": (0.10, 0.40), "gpt-4o-mini": (0.15, 0.60),
                "qwen": (0.0, 0.0)}      # Foundry managed compute: billed per GPU-hour, not per token
TEST_PROVIDERS = ("gold", "gold-if-covered")


# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------
def load_env():
    """Read .env from the project folder (python-dotenv if installed, else a tiny parser)."""
    path = config.ROOT / ".env"
    if not path.exists():
        return
    try:
        from dotenv import load_dotenv
        load_dotenv(path)
    except ImportError:
        for line in path.read_text().splitlines():
            if "=" in line and not line.strip().startswith("#"):
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


@dataclass
class Provider:
    name: str
    model: str
    base_url: str | None = None
    api_key: str | None = None
    rpm: int | None = None          # requests per minute allowed (None = no limit)
    tpm: int | None = None          # tokens per minute allowed
    workers: int = 8                # parallel requests
    price_in: float = 0.0           # USD per 1M input tokens (estimate only)
    price_out: float = 0.0
    reasoning: bool = False         # GPT-5.x / GPT-6.x / o-series: no temperature, reasoning_effort instead
    effort: str = "low"

    @property
    def tag(self) -> str:
        """Folder-safe name, e.g. 'azure-gpt-4.1-mini', 'azure-gpt-6-luna-low'."""
        base = f"{self.name}-{self.model}" + (f"-{self.effort}" if self.reasoning else "")
        return re.sub(r"[^A-Za-z0-9.]+", "-", base).strip("-").lower()

    @property
    def is_test(self) -> bool:
        return self.name in TEST_PROVIDERS

    @property
    def out_tokens_est(self) -> int:
        """Rough output tokens per call, for cost and time estimates (reasoning tokens included)."""
        return {"minimal": 150, "none": 100, "low": 600, "medium": 1500, "high": 3500}.get(self.effort, 800) \
            if self.reasoning else 80


def gen_params(provider: "Provider") -> dict:
    """The request settings. Unchanged for non-reasoning models, so their cache keys stay the same."""
    if provider.reasoning:
        return {"reasoning_effort": provider.effort, "max_completion_tokens": REASONING_MAX_TOKENS}
    return GEN_PARAMS


def describe_params(provider: "Provider") -> str:
    if provider.reasoning:
        return f"reasoning effort {provider.effort}, max {REASONING_MAX_TOKENS} completion tokens (reasoning + answer)"
    return f"temperature {GEN_PARAMS['temperature']}, max {GEN_PARAMS['max_tokens']} output tokens"


def _prices(model: str) -> tuple[float, float]:
    for name, p in MODEL_PRICES.items():
        if name in model.lower():
            return p
    return float(os.environ.get("PRICE_IN_PER_M", 0.40)), float(os.environ.get("PRICE_OUT_PER_M", 1.60))


def _need(var: str) -> str:
    if var not in os.environ:
        raise SystemExit(f"Missing {var} in .env (project folder). See llm_client.py for the format.")
    return os.environ[var]


def get_provider(name: str, model: str | None = None, effort: str | None = None) -> Provider:
    load_env()
    if name == "azure":
        model = model or _need("AZURE_OPENAI_DEPLOYMENT")
        p_in, p_out = _prices(model)
        return Provider("azure", model, _need("AZURE_OPENAI_BASE_URL"),
                        _need("AZURE_OPENAI_API_KEY"), rpm=int(os.environ.get("AZURE_OPENAI_RPM", 200)),
                        tpm=int(os.environ.get("AZURE_OPENAI_TPM", 200_000)),
                        workers=int(os.environ.get("AZURE_OPENAI_WORKERS", 8)),
                        price_in=p_in, price_out=p_out, reasoning=bool(REASONING_RE.search(model)),
                        effort=effort or os.environ.get("REASONING_EFFORT", "low"))
    if name == "ollama":
        return Provider("ollama", model or os.environ.get("OLLAMA_MODEL", "qwen2.5-coder:7b"),
                        os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434/v1"), "ollama", workers=1)
    if name == "openai_compat":
        return Provider("compat", model or _need("COMPAT_MODEL"), _need("COMPAT_BASE_URL"), _need("COMPAT_API_KEY"),
                        rpm=int(os.environ.get("COMPAT_RPM", 30)), tpm=None, workers=2,
                        price_in=float(os.environ.get("PRICE_IN_PER_M", 0)),
                        price_out=float(os.environ.get("PRICE_OUT_PER_M", 0)))
    if name == "local":                                 # answers generated elsewhere (Kaggle, step 29): scoring only
        if not model:
            raise SystemExit("--provider local needs --model <name used in step 29>, e.g. qwen2.5-coder-1.5b-sft")
        return Provider("local", model, workers=1)
    if name in TEST_PROVIDERS:
        return Provider(name, "test", workers=8)
    raise SystemExit(f"Unknown provider {name!r}: azure | ollama | openai_compat | local | gold | gold-if-covered")


# ---------------------------------------------------------------------------
# Tokens, SQL extraction
# ---------------------------------------------------------------------------
try:
    import tiktoken
    _ENC = tiktoken.get_encoding("o200k_base")
except Exception:                                   # not installed / no network for the vocab file
    _ENC = None


def est_tokens(text: str) -> int:
    """Token count (tiktoken's GPT-4o vocabulary if available, else ~4 characters per token)."""
    if _ENC is not None:
        return len(_ENC.encode(text, disallowed_special=()))
    return max(1, len(text) // 4)


def extract_sql(text: str) -> str:
    """'```sql\\nSELECT ...;\\n```' → 'SELECT ...'. Takes the first fenced block if there is one."""
    if not text:
        return ""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S | re.I)   # thinking models (e.g. Qwen3) reason first
    m = re.search(r"```(?:sql|sqlite)?\s*(.*?)```", text, re.S | re.I)
    sql = m.group(1) if m else text
    sql = re.sub(r"^\s*(?:sql|sqlite)\s*:\s*", "", sql.strip(), flags=re.I)
    return sql.strip().rstrip(";").strip()


# ---------------------------------------------------------------------------
# Rate limiting, cache
# ---------------------------------------------------------------------------
class RateLimiter:
    """Sliding 60-second window over requests and tokens; keeps 10% headroom below the limits."""

    def __init__(self, rpm: int | None, tpm: int | None):
        self.rpm, self.tpm = rpm, tpm
        self.events: deque = deque()                # (time, tokens)
        self.lock = threading.Lock()

    def acquire(self, tokens: int):
        if not self.rpm and not self.tpm:
            return
        while True:
            with self.lock:
                now = time.time()
                while self.events and now - self.events[0][0] > 60:
                    self.events.popleft()
                used = sum(t for _, t in self.events)
                ok_r = not self.rpm or len(self.events) < 0.9 * self.rpm
                ok_t = not self.tpm or used + tokens <= 0.9 * self.tpm
                if ok_r and ok_t:
                    self.events.append((now, tokens))
                    return
                wait = 60 - (now - self.events[0][0]) + 0.05 if self.events else 1.0
            time.sleep(min(max(wait, 0.05), 5.0))


def cache_key(provider: Provider, messages: list, repeat: int) -> str:
    blob = json.dumps({"model": provider.tag, "messages": messages, "params": gen_params(provider), "repeat": repeat},
                      sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(blob.encode()).hexdigest()


def _cache_path(provider: Provider, key: str):
    return CACHE_DIR / provider.tag / key[:2] / f"{key}.json"


def cached(provider: Provider, messages: list, repeat: int) -> dict | None:
    p = _cache_path(provider, cache_key(provider, messages, repeat))
    return json.loads(p.read_text()) if p.exists() else None


def _store(provider: Provider, key: str, record: dict):
    p = _cache_path(provider, key)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(f"{p.stem}.{uuid.uuid4().hex}.tmp")      # unique: two threads may store the same key
    tmp.write_text(json.dumps(record, ensure_ascii=False))
    tmp.replace(p)


# ---------------------------------------------------------------------------
# Calling
# ---------------------------------------------------------------------------
def _retryable(e: Exception) -> tuple[bool, float | None]:
    """(retry?, seconds the server asked us to wait)."""
    status = getattr(e, "status_code", None) or getattr(getattr(e, "response", None), "status_code", None)
    wait = None
    try:
        wait = float(e.response.headers.get("retry-after"))           # type: ignore[union-attr]
    except Exception:
        pass
    name = type(e).__name__
    if status in (408, 409, 429) or (status and status >= 500) or name in ("APITimeoutError", "APIConnectionError"):
        return True, wait
    return False, None


def run_requests(requests: list[dict], provider: Provider, on_done=None, max_retries: int = 6) -> list[dict]:
    """
    requests: dicts with 'messages', 'repeat', plus any id fields (kept in the output).
              Test providers also read 'gold_sql' and 'covers_all_gold'.
    Returns one record per request: id fields + raw, sql, prompt_tokens, completion_tokens,
    reasoning_tokens (part of completion_tokens; reasoning models only), latency_s, cached, error.
    """
    limiter = RateLimiter(provider.rpm, provider.tpm)
    params = gen_params(provider)
    client = None
    if not provider.is_test:
        from openai import OpenAI
        client = OpenAI(base_url=provider.base_url, api_key=provider.api_key, timeout=120, max_retries=0)

    def one(req: dict) -> dict:
        ids = {k: v for k, v in req.items() if k not in ("messages", "gold_sql", "covers_all_gold")}
        if provider.is_test:
            hit = provider.name == "gold" or bool(req.get("covers_all_gold"))
            raw = req["gold_sql"] if hit else "SELECT 'schema missed a gold column' AS note"
            return {**ids, "raw": raw, "sql": extract_sql(raw), "prompt_tokens": 0, "completion_tokens": 0,
                    "latency_s": 0.0, "cached": False, "error": ""}
        key = cache_key(provider, req["messages"], req["repeat"])
        p = _cache_path(provider, key)
        if p.exists():
            rec = json.loads(p.read_text())
            return {**ids, **rec, "sql": extract_sql(rec["raw"]), "cached": True, "error": ""}
        prompt_est = sum(est_tokens(m["content"]) for m in req["messages"])
        err = ""
        for attempt in range(max_retries):
            limiter.acquire(prompt_est + provider.out_tokens_est)
            t0 = time.time()
            try:
                r = client.chat.completions.create(model=provider.model, messages=req["messages"], **params)
                details = getattr(r.usage, "completion_tokens_details", None)
                rec = {"raw": r.choices[0].message.content or "",
                       "prompt_tokens": getattr(r.usage, "prompt_tokens", 0) or 0,
                       "completion_tokens": getattr(r.usage, "completion_tokens", 0) or 0,
                       "reasoning_tokens": (getattr(details, "reasoning_tokens", 0) or 0) if details else 0,
                       "finish_reason": r.choices[0].finish_reason or "",
                       "latency_s": round(time.time() - t0, 3)}
                _store(provider, key, rec)
                return {**ids, **rec, "sql": extract_sql(rec["raw"]), "cached": False, "error": ""}
            except Exception as e:                      # noqa: BLE001  (we classify below)
                retry, wait = _retryable(e)
                err = f"{type(e).__name__}: {str(e)[:300]}"
                if not retry:
                    break
                time.sleep(wait if wait else min(60, 2 ** attempt + 0.5 * attempt))
        return {**ids, "raw": "", "sql": "", "prompt_tokens": 0, "completion_tokens": 0, "latency_s": 0.0,
                "cached": False, "error": err}

    # identical prompts (e.g. 'ours' and 'bm25' picking the same columns) are sent once, answer shared
    groups: dict = {}
    for r in requests:
        k = "test" + str(id(r)) if provider.is_test else cache_key(provider, r["messages"], r["repeat"])
        groups.setdefault(k, []).append(r)
    out = []
    with ThreadPoolExecutor(max_workers=provider.workers) as pool:
        futures = {pool.submit(one, reqs[0]): reqs for reqs in groups.values()}
        for f in as_completed(futures):
            rec = f.result()
            for i, r in enumerate(futures[f]):
                ids = {k: v for k, v in r.items() if k not in ("messages", "gold_sql", "covers_all_gold")}
                shared = {**rec, **ids}
                if i > 0 and not rec["error"]:
                    shared["cached"] = True          # answer reused from an identical prompt
                out.append(shared)
                if on_done:
                    on_done(shared)
    return out
