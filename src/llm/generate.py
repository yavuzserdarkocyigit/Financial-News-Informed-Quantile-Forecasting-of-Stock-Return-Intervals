"""One deterministic answer per prompt, from a local model or through the OpenRouter API.

Local models run in fp16 with greedy decoding. API calls use temperature 0 and only providers that serve the
model in 8-bit precision or higher; reasoning is switched off, or set to its lowest level where it cannot be.
Raw answers are cached in answers_<model>.jsonl under a hash of model and prompt, so an interrupted run resumes
and identical prompts are answered once. Invalid answers are not asked again; score.py parses them.

The API key is read from the environment variable OPENROUTER_API_KEY. `--budget` stops a paid run.

Usage:
    python src/llm/generate.py --model google/gemma-3-1b-it --arms none,titles
    python src/llm/generate.py --model google/gemma-4-31b-it --api --budget 2
"""
import argparse
import hashlib
import json
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config as C
from llm.prompts import ARMS, SYSTEM

URL = "https://openrouter.ai/api/v1/chat/completions"


def answer_file(llm_dir, model):
    return os.path.join(llm_dir, f"answers_{model.replace('/', '__')}.jsonl")


def prompt_key(model, prompt):
    return hashlib.sha1("\x00".join((model, SYSTEM, prompt)).encode()).hexdigest()


def load_answers(llm_dir, model):
    """Prompt key -> raw answer."""
    path = answer_file(llm_dir, model)
    if not os.path.exists(path):
        return {}
    with open(path, encoding="utf-8") as f:
        return {o["key"]: o["answer"] for o in map(json.loads, f)}


def run_local(model_id, todo, write, batch_size, max_new=96, max_length=2048):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(model_id, padding_side="left", truncation_side="left")   # keep the instruction
    tok.pad_token = tok.pad_token or tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.float16 if device == "cuda" else torch.float32)
    model = model.to(device).eval()

    def render(prompt):
        kw = {"tokenize": False, "add_generation_prompt": True, "enable_thinking": False}
        try:
            return tok.apply_chat_template([{"role": "system", "content": SYSTEM},
                                            {"role": "user", "content": prompt}], **kw)
        except Exception:                                      # chat templates without a system role
            return tok.apply_chat_template([{"role": "user", "content": f"{SYSTEM}\n\n{prompt}"}], **kw)

    for i in range(0, len(todo), batch_size):
        part = todo[i:i + batch_size]
        enc = tok([render(p) for _, p in part], return_tensors="pt", padding=True, truncation=True,
                  max_length=max_length).to(device)
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=max_new, do_sample=False, pad_token_id=tok.pad_token_id)
        for (key, _), o in zip(part, out[:, enc["input_ids"].shape[1]:]):
            write(key, tok.decode(o, skip_special_tokens=True))


def request_body(model, prompt):
    body = {"model": model, "temperature": 0, "seed": 0, "max_tokens": 200, "usage": {"include": True},
            "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}],
            "provider": {"require_parameters": True, "quantizations": ["fp8", "fp16", "bf16", "fp32"]}}
    if model.startswith("openai/gpt-oss"):
        body.update(reasoning={"effort": "low", "exclude": True}, max_tokens=2000)
    elif model.startswith(("qwen/qwen3-32b", "qwen/qwen3.8")):
        body["reasoning"] = {"enabled": False}
    return body


def call_api(model, prompt, key, retries=4):
    """(answer, cost in USD); raises on a refused request, returns (None, 0) when the retries are used up."""
    import requests
    for k in range(retries):
        try:
            r = requests.post(URL, headers={"Authorization": f"Bearer {key}"}, json=request_body(model, prompt), timeout=120)
            if r.status_code == 200 and r.json().get("choices"):
                j = r.json()
                return j["choices"][0]["message"].get("content") or "", float((j.get("usage") or {}).get("cost") or 0)
            if r.status_code not in (200, 408, 429, 500, 502, 503, 504):
                raise SystemExit(f"[generate] request refused with status {r.status_code}")
        except requests.RequestException:
            pass
        time.sleep(2 ** k)
    return None, 0.0


def run_api(model, todo, write, budget, workers):
    key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if not key:
        raise SystemExit("[generate] OPENROUTER_API_KEY is not set")
    try:                                                       # use the operating system's certificates
        import truststore
        truststore.inject_into_ssl()
    except ImportError:
        pass
    lock, state = threading.Lock(), {"cost": 0.0, "failed": 0, "stop": False}

    def one(item):
        if state["stop"]:
            return
        try:
            answer, cost = call_api(model, item[1], key)
        except SystemExit as e:
            state["stop"] = True
            print(e, flush=True)
            return
        with lock:
            state["cost"] += cost
            state["stop"] |= state["cost"] >= budget
            state["failed"] += answer is None
            if answer is not None:
                write(item[0], answer)

    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(one, todo))
    print(f"[generate] cost ${state['cost']:.2f}, {state['failed']} failed calls"
          + (" (stopped early; run again to resume)" if state["stop"] else ""))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", required=True, help="Hugging Face or OpenRouter model id")
    ap.add_argument("--api", action="store_true", help="call OpenRouter instead of a local model")
    ap.add_argument("--arms", default=",".join(ARMS))
    ap.add_argument("--budget", type=float, default=1.0, help="stop a paid run at this cost (USD)")
    ap.add_argument("--limit", type=int, default=0, help="answer only a random subset of prompts (pilot)")
    ap.add_argument("--batch-size", type=int, default=16, help="local models")
    ap.add_argument("--workers", type=int, default=8, help="parallel API calls")
    ap.add_argument("--llm-dir", default=C.LLM_DIR)
    args = ap.parse_args()
    P = pd.read_parquet(os.path.join(args.llm_dir, "prompts.parquet"))
    prompts = P.loc[P["arm"].isin(args.arms.split(",")), "prompt"].drop_duplicates()
    if args.limit:
        prompts = prompts.sample(min(args.limit, len(prompts)), random_state=0)
    done = load_answers(args.llm_dir, args.model)
    todo = [(k, p) for k, p in ((prompt_key(args.model, p), p) for p in prompts) if k not in done]
    print(f"[generate] {args.model}: {len(prompts):,} unique prompts, {len(todo):,} to answer")
    if not todo:
        return
    with open(answer_file(args.llm_dir, args.model), "a", encoding="utf-8") as f:
        def write(key, answer):
            f.write(json.dumps({"key": key, "answer": answer}) + "\n")
            f.flush()
        if args.api:
            run_api(args.model, todo, write, args.budget, args.workers)
        else:
            run_local(args.model, todo, write, args.batch_size)


if __name__ == "__main__":
    main()
