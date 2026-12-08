"""
Step 4: the LLM study. Takes the images the gate routed (gated_samples.csv
from evaluate.py), sends the exact prompt from TotalDataSetLLm/llm_reviewer.py
to one or more LLMs through OpenRouter, and measures whether the LLM's
DISAGREE actually lands on the CNN's mistakes, compared with the offline
rule-based reviewer on the same images.

Needs OPENROUTER_API_KEY. Responses are cached in outputs/llm/, so a run
can be stopped and resumed without paying twice.

    python llm_eval.py --dry-run                       # print one prompt, no API calls
    python llm_eval.py --n 400
    python llm_eval.py --models meta-llama/llama-3.1-8b-instruct meta-llama/llama-3.3-70b-instruct
"""

import argparse
import json
import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import pandas as pd
import requests

import common
from llm_reviewer import SIGN_NAMES, LLMReviewer

URL = "https://openrouter.ai/api/v1/chat/completions"
SYSTEM = ("You are a traffic sign recognition verifier. "
          "Analyze CNN predictions for logical consistency. Output ONLY valid JSON.")
DECISIONS = {"AGREE", "DISAGREE", "UNCERTAIN"}


def pick_samples(df, n, seed=0):
    """Routed CNN errors (all of them, or n/2 if there are more) plus a random
    sample of routed correct predictions, so both kinds are well represented."""
    errors = df[~df.correct]
    if len(errors) > n // 2:
        errors = errors.sample(n // 2, random_state=seed)
    correct = df[df.correct]
    k = max(0, min(len(correct), n - len(errors)))
    chosen = pd.concat([errors, correct.sample(k, random_state=seed)]) if k else errors
    return chosen.sample(frac=1, random_state=seed).reset_index(drop=True)


def to_cnn_output(row):
    return {
        "predictions": [{"class_id": int(row[f"top{j}_id"]),
                         "class_name": SIGN_NAMES[int(row[f"top{j}_id"])],
                         "confidence": float(row[f"top{j}_conf"])} for j in (1, 2, 3)],
        "entropy": float(row["entropy"]),
        "margin": float(row["margin"]),
    }


def parse(text):
    if not text:
        return None
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        return None
    try:
        obj = json.loads(m.group(0))
    except json.JSONDecodeError:
        return None
    d = str(obj.get("decision", "")).strip().upper()
    return obj | {"decision": d} if d in DECISIONS else None


def call(model, prompt, key, retries=4):
    body = {"model": model, "temperature": 0.1, "max_tokens": 500,
            "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}]}
    for attempt in range(retries):
        t0 = time.time()
        try:
            r = requests.post(URL, json=body, timeout=60,
                              headers={"Authorization": f"Bearer {key}"})
            if r.status_code == 429 or r.status_code >= 500:
                raise requests.HTTPError(f"HTTP {r.status_code}")
            r.raise_for_status()
            data = r.json()
            text = data["choices"][0]["message"].get("content") or ""
            return {"text": text, "latency_s": time.time() - t0, "usage": data.get("usage", {}),
                    "error": None}
        except (requests.RequestException, KeyError, ValueError) as e:
            err = str(e)
            time.sleep(2 ** attempt * 2)
    return {"text": "", "latency_s": None, "usage": {}, "error": err}


def run_model(model, samples, key, workers):
    cache_path = common.ROOT / "outputs" / "llm" / f"{re.sub(r'[^A-Za-z0-9._-]', '_', model)}.jsonl"
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    done = {}
    if cache_path.exists():
        for line in cache_path.read_text(encoding="utf-8").splitlines():
            rec = json.loads(line)
            if rec["error"] is None:
                done[(rec["split"], rec["index"])] = rec
    todo = [r for _, r in samples.iterrows() if (r["split"], int(r["index"])) not in done]
    print(f"\n{model}: {len(done)} cached, {len(todo)} to call")

    reviewer = LLMReviewer.__new__(LLMReviewer)  # only create_prompt is used; no key check
    lock = threading.Lock()

    def work(row):
        prompt = reviewer.create_prompt(to_cnn_output(row))
        rec = {"split": row["split"], "index": int(row["index"]), "model": model, **call(model, prompt, key)}
        with lock, cache_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
        return rec

    with ThreadPoolExecutor(workers) as pool:
        futures = [pool.submit(work, r) for r in todo]
        for i, fut in enumerate(as_completed(futures), 1):
            rec = fut.result()
            if rec["error"] is None:
                done[(rec["split"], rec["index"])] = rec
            if i % 25 == 0 or i == len(futures):
                print(f"  {i}/{len(futures)}", flush=True)
    return done


def score(decisions, wrong):
    """Treat DISAGREE as 'this prediction is wrong'."""
    flag = decisions == "DISAGREE"
    tp = (flag & wrong).sum()
    return {
        "n": len(wrong),
        "cnn_errors": int(wrong.sum()),
        "agree_%": 100 * (decisions == "AGREE").mean(),
        "disagree_%": 100 * flag.mean(),
        "uncertain_%": 100 * (decisions == "UNCERTAIN").mean(),
        "error_recall_%": 100 * tp / max(wrong.sum(), 1),
        "error_precision_%": 100 * tp / max(flag.sum(), 1),
        "false_alarm_%": 100 * (flag & ~wrong).sum() / max((~wrong).sum(), 1),
        "accuracy_if_disagree_rejected_%": 100 * (1 - wrong[~flag].mean()) if (~flag).any() else np.nan,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="main")
    ap.add_argument("--models", nargs="+", default=["meta-llama/llama-3.1-8b-instruct"])
    ap.add_argument("--n", type=int, default=400, help="Images per model (all routed errors are always kept)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    res_dir = common.RESULT_DIR / args.tag
    df = pd.read_csv(res_dir / "gated_samples.csv")
    samples = pick_samples(df, args.n)
    print(f"routed images available: {len(df):,} ({(~df.correct).sum()} CNN errors) | "
          f"study set: {len(samples)} ({(~samples.correct).sum()} errors)")

    if args.dry_run:
        reviewer = LLMReviewer.__new__(LLMReviewer)
        print("\n" + reviewer.create_prompt(to_cnn_output(samples.iloc[0])))
        return

    key = os.environ.get("OPENROUTER_API_KEY")
    if not key:
        raise SystemExit("Set OPENROUTER_API_KEY first.")

    wrong = ~samples.correct.to_numpy()
    summary = [{"reviewer": "rule-based (offline)", "parse_fail_%": 0.0,
                **score(samples.rule_decision.to_numpy(), wrong)}]
    per_image = samples.copy()

    for model in args.models:
        done = run_model(model, samples, key, args.workers)
        parsed, lat, toks = [], [], []
        for _, r in samples.iterrows():
            rec = done.get((r["split"], int(r["index"])))
            obj = parse(rec["text"]) if rec else None
            parsed.append(obj)
            if rec and rec["latency_s"] is not None:
                lat.append(rec["latency_s"])
                toks.append(rec["usage"].get("total_tokens", np.nan))
        dec = np.array([o["decision"] if o else "UNCERTAIN" for o in parsed])
        col = model.split("/")[-1]
        per_image[f"{col}_decision"] = dec
        per_image[f"{col}_type"] = [o.get("confusion_type", "") if o else "" for o in parsed]
        per_image[f"{col}_reason"] = [o.get("reason", "") if o else "" for o in parsed]
        summary.append({
            "reviewer": model,
            "parse_fail_%": 100 * np.mean([o is None for o in parsed]),
            **score(dec, wrong),
            "agrees_with_rules_%": 100 * (dec == samples.rule_decision.to_numpy()).mean(),
            "median_latency_s": float(np.median(lat)) if lat else np.nan,
            "mean_tokens": float(np.nanmean(toks)) if toks else np.nan,
        })

    out = pd.DataFrame(summary).round(2)
    out.to_csv(res_dir / "llm_summary.csv", index=False)
    per_image.to_csv(res_dir / "llm_per_image.csv", index=False)
    print("\n== LLM vs rule-based reviewer on routed images ==")
    print(out.to_string(index=False))
    print(f"\nper-image decisions and reasons: {res_dir / 'llm_per_image.csv'}")
    print("Read a sample of the reasons by hand: count how often the LLM puts a sign "
          "in the wrong semantic group (a hallucination rate is worth reporting).")


if __name__ == "__main__":
    main()
