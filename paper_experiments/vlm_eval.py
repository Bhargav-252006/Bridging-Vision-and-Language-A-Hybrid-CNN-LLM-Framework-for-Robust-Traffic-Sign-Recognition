"""
Step 5: the vision-language model (VLM) study. Free: runs an open model
locally on the GPU, no API key.

On the images the gate routed (gated_samples.csv from evaluate.py), the same
local model is run in three settings:

  text    no image, only the CNN's top-3 classes and confidences
          (the paper's original text-only verifier idea)
  verify  the image plus the CNN's top-3
  blind   the image alone, pick one of the 43 classes (VLM as a classifier)

Each setting is compared with the CNN itself, the rule-based reviewer and the
plain entropy score on the same images. Because `text` and `verify` use the
same model and the same prompt, the difference between them is exactly what
seeing the image adds.

The VLM sees the same 32x32 pixels the CNN saw (with the same corruption),
enlarged to 224x224.

    python vlm_eval.py                                   # Qwen2.5-VL-7B, all three settings
    python vlm_eval.py --model Qwen/Qwen2.5-VL-3B-Instruct --n 200
    python vlm_eval.py --dry-run                         # print the prompts, load nothing

Answers are cached in outputs/vlm/, so a stopped run resumes where it left off.
"""

import argparse
import json
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import roc_auc_score

import common
import corruptions
from llm_eval import pick_samples, score
from llm_reviewer import SIGN_NAMES

MODES = ["text", "verify", "blind"]
VIEW_SIZE = 224
CLASS_LIST = "\n".join(f"{i}: {SIGN_NAMES[i]}" for i in range(common.NUM_CLASSES))


# ── prompts ──────────────────────────────────────────────────────────────────

def candidates(row):
    return "\n".join(f"{j}. class {int(row[f'top{j}_id'])} - {SIGN_NAMES[int(row[f'top{j}_id'])]} "
                     f"(confidence {float(row[f'top{j}_conf']):.2f})" for j in (1, 2, 3))


def prompt(mode, row):
    if mode == "blind":
        return ("This is a German traffic sign, cropped and shown at low resolution.\n"
                f"The possible classes are:\n{CLASS_LIST}\n\n"
                'Which class is it? Reply with JSON only: {"class_id": <number>}')
    seen = ("Look at the traffic sign image." if mode == "verify"
            else "You cannot see the image; judge only from the classifier output.")
    return ("A CNN classified a German traffic sign. Its top-3 guesses are:\n"
            f"{candidates(row)}\n\n"
            f"{seen} Decide whether guess 1 is correct. If it is not, give the correct class: "
            "one of the other guesses or any class from this list:\n"
            f"{CLASS_LIST}\n\n"
            'Reply with JSON only: {"decision": "AGREE" or "DISAGREE", "class_id": <number>, '
            '"reason": "<one short sentence>"}')


def parse(text, mode, row):
    """Returns (decision, class_id) or None."""
    m = re.search(r"\{.*?\}", text or "", re.S)
    if not m:
        return None
    try:
        obj = json.loads(m.group(0))
        cid = int(obj.get("class_id", -1))
    except (json.JSONDecodeError, TypeError, ValueError):
        return None
    if mode == "blind":
        return ("", cid) if 0 <= cid < common.NUM_CLASSES else None
    d = str(obj.get("decision", "")).strip().upper()
    if d not in ("AGREE", "DISAGREE"):
        return None
    top1 = int(row["top1_id"])
    if d == "AGREE" or not 0 <= cid < common.NUM_CLASSES:
        cid = top1
    return (d if cid != top1 else "AGREE"), cid


# ── images: exactly what the CNN saw ──────────────────────────────────────────

class Images:
    def __init__(self):
        self.test = common.load_split("test")
        self.corrupters = {}

    def get(self, split, index):
        img = Image.open(self.test[index][0]).convert("RGB")
        if split == "test":
            img = img.resize((common.IMG_SIZE, common.IMG_SIZE), Image.BILINEAR)
        else:
            name, sev = split[len("test_"):].rsplit("_", 1)
            key = (name, int(sev))
            if key not in self.corrupters:
                self.corrupters[key] = corruptions.make_corrupter(*key)
            img = self.corrupters[key](img, index)
        return img.resize((VIEW_SIZE, VIEW_SIZE), Image.BICUBIC)


# ── model ────────────────────────────────────────────────────────────────────

class VLM:
    def __init__(self, name):
        import torch
        from transformers import AutoProcessor
        try:
            from transformers import Qwen2_5_VLForConditionalGeneration as Model
        except ImportError:
            from transformers import AutoModelForImageTextToText as Model
        self.torch = torch
        self.processor = AutoProcessor.from_pretrained(name)
        try:  # transformers >= 4.56 calls it dtype; older versions torch_dtype
            self.model = Model.from_pretrained(name, dtype=torch.bfloat16, device_map="cuda").eval()
        except TypeError:
            self.model = Model.from_pretrained(name, torch_dtype=torch.bfloat16, device_map="cuda").eval()

    def ask(self, text, image=None):
        content = ([{"type": "image"}] if image is not None else []) + [{"type": "text", "text": text}]
        chat = self.processor.apply_chat_template([{"role": "user", "content": content}],
                                                  add_generation_prompt=True)
        inputs = self.processor(text=[chat], images=[image] if image is not None else None,
                                return_tensors="pt").to("cuda")
        with self.torch.inference_mode():
            out = self.model.generate(**inputs, max_new_tokens=120, do_sample=False)
        return self.processor.batch_decode(out[:, inputs["input_ids"].shape[1]:],
                                           skip_special_tokens=True)[0]


def run_mode(vlm, mode, samples, images, cache_path):
    done = {}
    if cache_path.exists():
        for line in cache_path.read_text(encoding="utf-8").splitlines():
            rec = json.loads(line)
            done[(rec["split"], rec["index"])] = rec
    todo = [r for _, r in samples.iterrows() if (r["split"], int(r["index"])) not in done]
    print(f"\n{mode}: {len(done)} cached, {len(todo)} to run", flush=True)
    with cache_path.open("a", encoding="utf-8") as f:
        for i, row in enumerate(todo, 1):
            image = None if mode == "text" else images.get(row["split"], int(row["index"]))
            t0 = time.time()
            text = vlm.ask(prompt(mode, row), image)
            rec = {"split": row["split"], "index": int(row["index"]), "text": text,
                   "latency_s": time.time() - t0}
            f.write(json.dumps(rec) + "\n")
            f.flush()
            done[(rec["split"], rec["index"])] = rec
            if i % 50 == 0 or i == len(todo):
                print(f"  {i}/{len(todo)}", flush=True)
    return done


# ── scoring ──────────────────────────────────────────────────────────────────

def summarize(samples, results):
    y = samples.label.to_numpy()
    wrong = ~samples.correct.to_numpy()
    in_top3 = np.any([samples[f"top{j}_id"].to_numpy() == y for j in (1, 2, 3)], axis=0)
    rows = [
        {"method": "CNN ensemble (no review)", "accuracy_%": 100 * (1 - wrong.mean())},
        {"method": "oracle: best of CNN top-3", "accuracy_%": 100 * in_top3.mean()},
        {"method": "rule-based reviewer (offline)", **score(samples.rule_decision.to_numpy(), wrong)},
    ]
    if wrong.any() and (~wrong).any():
        rows.append({"method": "entropy score (AUROC for spotting errors)",
                     "error_AUROC_%": 100 * roc_auc_score(wrong, samples.entropy.to_numpy())})
    for mode, (dec, cid, fail, lat) in results.items():
        row = {"method": f"VLM {mode}", "accuracy_%": 100 * (cid == y).mean(),
               "parse_fail_%": 100 * fail.mean(), "median_latency_s": float(np.median(lat))}
        if mode != "blind":
            row |= score(dec, wrong)
            row["fixed_errors"] = int(((cid == y) & wrong).sum())
            row["broke_correct"] = int(((cid != y) & ~wrong).sum())
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="main")
    ap.add_argument("--model", default="Qwen/Qwen2.5-VL-7B-Instruct")
    ap.add_argument("--modes", nargs="+", default=MODES, choices=MODES)
    ap.add_argument("--n", type=int, default=1000, help="Routed images to study (all errors up to n/2)")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    res_dir = common.RESULT_DIR / args.tag
    df = pd.read_csv(res_dir / "gated_samples.csv")
    samples = pick_samples(df, args.n)
    print(f"routed images available: {len(df):,} ({(~df.correct).sum()} CNN errors) | "
          f"study set: {len(samples)} ({(~samples.correct).sum()} errors)")

    if args.dry_run:
        row = samples.iloc[0]
        for mode in args.modes:
            print(f"\n----- {mode} -----\n{prompt(mode, row)}")
        Images().get(row["split"], int(row["index"])).save(res_dir / "vlm_example_input.png")
        print(f"\nexample image the VLM sees: {res_dir / 'vlm_example_input.png'}")
        return

    images = Images()
    vlm = VLM(args.model)
    short = args.model.split("/")[-1]
    cache_dir = common.ROOT / "outputs" / "vlm"
    cache_dir.mkdir(parents=True, exist_ok=True)

    per_image = samples.copy()
    results = {}
    for mode in args.modes:
        done = run_mode(vlm, mode, samples, images, cache_dir / f"{short}_{mode}.jsonl")
        dec, cid, fail, lat = [], [], [], []
        for _, r in samples.iterrows():
            rec = done[(r["split"], int(r["index"]))]
            p = parse(rec["text"], mode, r)
            fail.append(p is None)
            # Unparseable answers fall back to keeping the CNN's prediction.
            d, c = p if p else ("AGREE", int(r["top1_id"]))
            dec.append(d)
            cid.append(c)
            lat.append(rec["latency_s"])
        results[mode] = tuple(map(np.array, (dec, cid, fail, lat)))
        per_image[f"{mode}_class"] = cid
        per_image[f"{mode}_decision"] = dec
        per_image[f"{mode}_raw"] = [done[(r["split"], int(r["index"]))]["text"] for _, r in samples.iterrows()]

    pools = {"all": np.ones(len(samples), bool),
             "clean": (samples.split == "test").to_numpy(),
             "corrupted": (samples.split != "test").to_numpy()}
    tables = []
    for pool, m in pools.items():
        if not m.any():
            continue
        sub = {k: tuple(a[m] for a in v) for k, v in results.items()}
        t = summarize(samples[m].reset_index(drop=True), sub)
        t.insert(0, "data", pool)
        t.insert(1, "images", int(m.sum()))
        tables.append(t)
    out = pd.concat(tables).round(2)
    out.insert(0, "vlm", short)
    out.to_csv(res_dir / f"vlm_summary_{short}.csv", index=False, encoding="utf-8-sig")
    per_image.to_csv(res_dir / f"vlm_per_image_{short}.csv", index=False, encoding="utf-8-sig")
    print("\n== VLM study on routed images ==")
    print(out.to_string(index=False))
    print(f"\nsaved: {res_dir / f'vlm_summary_{short}.csv'}")


if __name__ == "__main__":
    main()
