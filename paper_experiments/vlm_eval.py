"""
Step 5: the vision-language model (VLM) study. Free: runs an open model
locally on the GPU, no API key.

On the images the gate routed (gated_samples.csv from evaluate.py), the same
local model is run in three settings:

  text    no image, only the CNN's top-3 classes and confidences
          (the paper's original text-only verifier idea)
  verify  the image plus the CNN's top-3
  blind   the image alone, pick one of the 43 classes (VLM as a classifier)
  verify_hires, blind_hires
          the same two settings, but the VLM sees the original camera crop
          (GTSRB crops are 15-250 px) instead of the 32x32 CNN input. This
          tests whether the VLM fails only because the CNN input is tiny.
          Corruptions are defined on the 32x32 input, so these two settings
          run on the clean routed images only.
  verify_ref, verify_hires_ref
          like verify / verify_hires, but the VLM also sees one clear
          reference photo of each of the CNN's three candidate classes
          (the largest training crop of that class). This gives the VLM what
          a human checker would have: an example of what each class looks like.

Each setting is compared with the CNN itself, the rule-based reviewer and the
plain entropy score on the same images. Because `text` and `verify` use the
same model and the same prompt, the difference between them is exactly what
seeing the image adds.

In text/verify/blind the VLM sees the same 32x32 pixels the CNN saw (with the
same corruption), enlarged to 224x224. All clean routed images are always in
the study set, so the 32x32 and full-resolution settings are compared on
exactly the same clean images.

    python vlm_eval.py                                   # Qwen2.5-VL-7B, all three settings
    python vlm_eval.py --model Qwen/Qwen2.5-VL-3B-Instruct --n 200
    python vlm_eval.py --dry-run                         # print the prompts, load nothing
    python vlm_eval.py --model Qwen/Qwen3-VL-8B-Instruct  # a second, newer VLM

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

MODES = ["text", "verify", "blind", "verify_hires", "blind_hires", "verify_ref", "verify_hires_ref"]
VIEW_SIZE = 224
CLASS_LIST = "\n".join(f"{i}: {SIGN_NAMES[i]}" for i in range(common.NUM_CLASSES))


# ── prompts ──────────────────────────────────────────────────────────────────

def candidates(row):
    return "\n".join(f"{j}. class {int(row[f'top{j}_id'])} - {SIGN_NAMES[int(row[f'top{j}_id'])]} "
                     f"(confidence {float(row[f'top{j}_conf']):.2f})" for j in (1, 2, 3))


def base_mode(mode):
    return mode.replace("_hires", "").replace("_ref", "")


def is_hires(mode):
    return "_hires" in mode


def uses_refs(mode):
    return mode.endswith("_ref")


def prompt(mode, row):
    full = mode
    if mode == "blind_hires":
        return ("This is a German traffic sign, cropped from a road photo.\n"
                f"The possible classes are:\n{CLASS_LIST}\n\n"
                'Which class is it? Reply with JSON only: {"class_id": <number>}')
    mode = base_mode(mode)
    if mode == "blind":
        return ("This is a German traffic sign, cropped and shown at low resolution.\n"
                f"The possible classes are:\n{CLASS_LIST}\n\n"
                'Which class is it? Reply with JSON only: {"class_id": <number>}')
    if uses_refs(full):
        seen = ("Image 1 is the traffic sign to check. Images 2, 3 and 4 are reference photos of "
                "guesses 1, 2 and 3, in that order. Compare image 1 with the references.")
    elif mode == "verify":
        seen = "Look at the traffic sign image."
    else:
        seen = "You cannot see the image; judge only from the classifier output."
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
    if base_mode(mode) == "blind":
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
        self._refs = None

    def reference(self, cls):
        """One clear example per class: the largest training crop of that class."""
        if self._refs is None:
            best = {}
            for path, label in common.load_split("train"):
                w, h = Image.open(path).size
                if w * h > best.get(label, (0, None))[0]:
                    best[label] = (w * h, path)
            self._refs = {c: p for c, (_, p) in best.items()}
        return Image.open(self._refs[cls]).convert("RGB").resize((VIEW_SIZE, VIEW_SIZE), Image.BICUBIC)

    def get(self, split, index, hires=False):
        img = Image.open(self.test[index][0]).convert("RGB")
        if hires:  # original camera crop, clean only
            assert split == "test", "full-resolution view exists only for clean images"
            return img.resize((VIEW_SIZE, VIEW_SIZE), Image.BICUBIC)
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
        from transformers import AutoModelForImageTextToText as Model
        self.torch = torch
        self.processor = AutoProcessor.from_pretrained(name)
        try:  # transformers >= 4.56 calls it dtype; older versions torch_dtype
            self.model = Model.from_pretrained(name, dtype=torch.bfloat16, device_map="cuda").eval()
        except TypeError:
            self.model = Model.from_pretrained(name, torch_dtype=torch.bfloat16, device_map="cuda").eval()

    def ask(self, text, images=None):
        images = [] if images is None else (images if isinstance(images, list) else [images])
        content = [{"type": "image"} for _ in images] + [{"type": "text", "text": text}]
        chat = self.processor.apply_chat_template([{"role": "user", "content": content}],
                                                  add_generation_prompt=True)
        inputs = self.processor(text=[chat], images=images or None, return_tensors="pt").to("cuda")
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
    if is_hires(mode):
        samples = samples[samples.split == "test"]
    todo = [r for _, r in samples.iterrows() if (r["split"], int(r["index"])) not in done]
    print(f"\n{mode}: {len(done)} cached, {len(todo)} to run", flush=True)
    with cache_path.open("a", encoding="utf-8") as f:
        for i, row in enumerate(todo, 1):
            image = None if mode == "text" else images.get(row["split"], int(row["index"]), is_hires(mode))
            if uses_refs(mode):
                image = [image] + [images.reference(int(row[f"top{j}_id"])) for j in (1, 2, 3)]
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
    for mode, (dec, cid, fail, lat, avail) in results.items():
        if not avail.any():
            continue
        a = avail
        row = {"method": f"VLM {mode}", "images_scored": int(a.sum()),
               "accuracy_%": 100 * (cid[a] == y[a]).mean(),
               "parse_fail_%": 100 * fail[a].mean(), "median_latency_s": float(np.median(lat[a]))}
        if base_mode(mode) != "blind":
            row |= score(dec[a], wrong[a])
            row["fixed_errors"] = int(((cid[a] == y[a]) & wrong[a]).sum())
            row["broke_correct"] = int(((cid[a] != y[a]) & ~wrong[a]).sum())
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="main")
    ap.add_argument("--model", default="Qwen/Qwen2.5-VL-7B-Instruct")
    ap.add_argument("--modes", nargs="+", default=MODES, choices=MODES)
    ap.add_argument("--n", type=int, default=1500,
                    help="Routed images to study: all clean ones, then corrupted ones (errors up to half)")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    res_dir = common.RESULT_DIR / args.tag
    df = pd.read_csv(res_dir / "gated_samples.csv")
    clean = df[df.split == "test"]
    corrupted = pick_samples(df[df.split != "test"], max(0, args.n - len(clean)))
    samples = pd.concat([clean, corrupted]).sample(frac=1, random_state=0).reset_index(drop=True)
    print(f"routed images available: {len(df):,} ({(~df.correct).sum()} CNN errors) | "
          f"study set: {len(samples)} ({(~samples.correct).sum()} errors)")

    if args.dry_run:
        row = samples.iloc[0]
        for mode in args.modes:
            print(f"\n----- {mode} -----\n{prompt(mode, row)}")
        imgs = Images()
        if any(uses_refs(m) for m in args.modes):
            refs = [imgs.reference(int(row[f"top{j}_id"])) for j in (1, 2, 3)]
            strip = Image.new("RGB", (VIEW_SIZE * 4, VIEW_SIZE))
            for k, im in enumerate([imgs.get(row["split"], int(row["index"]))] + refs):
                strip.paste(im, (k * VIEW_SIZE, 0))
            strip.save(res_dir / "vlm_example_input_ref.png")
            print(f"example with references: {res_dir / 'vlm_example_input_ref.png'}")
        imgs.get(row["split"], int(row["index"])).save(res_dir / "vlm_example_input.png")
        print(f"\nexample image the VLM sees: {res_dir / 'vlm_example_input.png'}")
        c = samples[samples.split == "test"]
        if len(c):
            r = c.iloc[0]
            imgs.get("test", int(r["index"]), hires=True).save(res_dir / "vlm_example_input_hires.png")
            imgs.get("test", int(r["index"])).save(res_dir / "vlm_example_input_32.png")
            print(f"same clean image at 32x32 and full resolution: vlm_example_input_32.png / _hires.png")
        return

    images = Images()
    vlm = VLM(args.model)
    short = args.model.split("/")[-1]
    cache_dir = common.OUT_ROOT / "outputs" / "vlm"
    cache_dir.mkdir(parents=True, exist_ok=True)

    per_image = samples.copy()
    results = {}
    for mode in args.modes:
        done = run_mode(vlm, mode, samples, images, cache_dir / f"{short}_{mode}.jsonl")
        dec, cid, fail, lat, avail = [], [], [], [], []
        for _, r in samples.iterrows():
            rec = done.get((r["split"], int(r["index"])))
            avail.append(rec is not None)
            if rec is None:  # full-resolution setting on a corrupted image: not run
                dec.append("")
                cid.append(-1)
                fail.append(False)
                lat.append(np.nan)
                continue
            p = parse(rec["text"], mode, r)
            fail.append(p is None)
            # Unparseable answers fall back to keeping the CNN's prediction.
            d, c = p if p else ("AGREE", int(r["top1_id"]))
            dec.append(d)
            cid.append(c)
            lat.append(rec["latency_s"])
        results[mode] = tuple(map(np.array, (dec, cid, fail, lat, avail)))
        per_image[f"{mode}_class"] = cid
        per_image[f"{mode}_decision"] = dec
        per_image[f"{mode}_raw"] = [done.get((r["split"], int(r["index"])), {}).get("text", "")
                                    for _, r in samples.iterrows()]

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
