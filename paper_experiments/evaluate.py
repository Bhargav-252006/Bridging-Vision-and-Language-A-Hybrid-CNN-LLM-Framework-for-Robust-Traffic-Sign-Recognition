"""
Step 3: everything the paper reports, computed from the saved logits.
CPU only; reruns in minutes.

  classification.csv      accuracy / macro-F1 / NLL / ECE / Brier, mean ± std over seeds
  calibration.csv         ensemble before vs after temperature scaling
  error_detection.csv     how well each uncertainty score flags wrong predictions
                          (AUROC, AUPR, AURC, risk at fixed coverage) on clean and corrupted test
  gate.csv                the paper's gate (0.85 / 0.50) and gates tuned on val to a routing rate
  corruption_accuracy.csv ensemble accuracy per corruption and severity
  gated_samples.csv       per-image records for llm_eval.py (seed 0)
  figures/                reliability diagrams, risk-coverage curves, accuracy vs severity

    python evaluate.py
    python evaluate.py --tag ce
"""

import argparse
import json
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from scipy.special import log_softmax, softmax  # noqa: E402
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score  # noqa: E402

import common  # noqa: E402
import corruptions  # noqa: E402
from llm_reviewer import llm_reviewer_mock  # noqa: E402

PAPER_CONF, PAPER_ENT = 0.85, 0.50
ROUTE_RATES = [0.01, 0.02, 0.05, 0.10, 0.20]
COVERAGES = [0.90, 0.95, 0.99]
RULE_SCORE = {"AGREE": 0, "UNCERTAIN": 1, "DISAGREE": 2}


# ── Loading ─────────────────────────────────────────────────────────────────

def load(split, tag):
    path = common.logit_path(split, tag)
    if not path.exists():
        return None
    z = np.load(path)
    return z["labels"], {k: z[k] for k in z.files if k != "labels"}


def seeds_of(logits):
    by_seed = defaultdict(list)
    for key in logits:
        model, seed = key.rsplit("_s", 1)
        by_seed[int(seed)].append(key)
    return {s: sorted(k) for s, k in sorted(by_seed.items())}


# ── Calibration ─────────────────────────────────────────────────────────────

def fit_temperature(logits, labels):
    x = torch.as_tensor(logits, dtype=torch.float64)
    y = torch.as_tensor(labels)
    log_t = torch.zeros(1, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([log_t], lr=0.1, max_iter=200)

    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.cross_entropy(x / log_t.exp(), y)
        loss.backward()
        return loss

    opt.step(closure)
    return float(log_t.exp())


def ece(probs, labels, bins=15):
    conf, pred = probs.max(1), probs.argmax(1)
    edges = np.linspace(0, 1, bins + 1)
    total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            total += m.mean() * abs((pred[m] == labels[m]).mean() - conf[m].mean())
    return total


def metrics(probs, labels):
    pred = probs.argmax(1)
    onehot = np.eye(probs.shape[1])[labels]
    return {
        "accuracy": 100 * (pred == labels).mean(),
        "macro_f1": 100 * f1_score(labels, pred, average="macro"),
        "nll": float(-np.log(np.clip(probs[np.arange(len(labels)), labels], 1e-12, 1)).mean()),
        "ece": 100 * ece(probs, labels),
        "brier": float(((probs - onehot) ** 2).sum(1).mean()),
        "n_errors": int((pred != labels).sum()),
    }


# ── Ensemble and uncertainty scores ─────────────────────────────────────────

def member_probs(logits, keys, temps=None):
    return [softmax(logits[k] / (temps[k] if temps else 1.0), axis=1) for k in keys]


def entropy(p):
    return -(p * np.log(np.clip(p, 1e-12, 1))).sum(1)


def rule_decisions(probs):
    """Run the offline rule-based reviewer from TotalDataSetLLm/llm_reviewer.py."""
    top = np.argsort(-probs, axis=1)[:, :3]
    ent = entropy(probs)
    out = []
    for i in range(len(probs)):
        p = probs[i, top[i]]
        cnn = {"predictions": [{"class_id": int(c), "class_name": common.SIGN_NAMES[int(c)],
                                "confidence": float(q)} for c, q in zip(top[i], p)],
               "entropy": float(ent[i]), "margin": float(p[0] - p[1])}
        out.append(llm_reviewer_mock(cnn)["decision"])
    return np.array(out)


def uncertainty_scores(members, with_rules=True):
    """Higher score = more likely to be wrong."""
    p = np.mean(members, axis=0)
    srt = np.sort(p, axis=1)
    pred = p.argmax(1)
    scores = {
        "max_prob": 1 - srt[:, -1],
        "entropy": entropy(p),
        "margin": -(srt[:, -1] - srt[:, -2]),
        "member_disagreement": np.mean([m.argmax(1) != pred for m in members], axis=0),
        "mutual_information": entropy(p) - np.mean([entropy(m) for m in members], axis=0),
    }
    if with_rules:
        scores["rule_reviewer"] = np.vectorize(RULE_SCORE.get)(rule_decisions(p)).astype(float)
    return p, scores


def selective(score, wrong):
    """AURC and risk (error rate on kept samples) at fixed coverages."""
    order = np.argsort(score, kind="stable")  # most confident first
    w = wrong[order].astype(float)
    risk = np.cumsum(w) / np.arange(1, len(w) + 1)
    out = {"aurc": 1000 * risk.mean()}
    for c in COVERAGES:
        out[f"risk@{int(c * 100)}"] = 100 * risk[max(0, int(c * len(w)) - 1)]
    return out, risk


def detection(score, wrong):
    if wrong.all() or not wrong.any():
        return {"auroc": np.nan, "aupr_err": np.nan}
    return {"auroc": 100 * roc_auc_score(wrong, score),
            "aupr_err": 100 * average_precision_score(wrong, score)}


def mean_std(rows, group_cols):
    df = pd.DataFrame(rows)
    num = [c for c in df.columns if c not in group_cols + ["seed"]]
    g = df.groupby(group_cols, sort=False)[num]
    out = g.mean().round(3).astype(str) + " ± " + g.std(ddof=0).round(3).astype(str)
    return out.reset_index()


# ── Main ────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="main")
    ap.add_argument("--route-rate", type=float, default=0.05,
                    help="Routing rate used for gated_samples.csv")
    ap.add_argument("--no-rules", action="store_true", help="Skip the rule-based reviewer (faster)")
    args = ap.parse_args()

    res_dir = common.RESULT_DIR / args.tag
    fig_dir = common.FIG_DIR / args.tag
    res_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    y_val, L_val = load("val", args.tag)
    y_test, L_test = load("test", args.tag)
    seeds = seeds_of(L_test)
    print(f"seeds: {list(seeds)} | checkpoints: {sum(len(v) for v in seeds.values())}")

    temps = {k: fit_temperature(L_val[k], y_val) for k in L_val}
    (res_dir / "temperatures.json").write_text(json.dumps(temps, indent=2))
    print("temperatures:", {k: round(v, 3) for k, v in temps.items()})

    tta = [load(f"test_tta{i}", args.tag) for i in range(1, len(common.tta_transforms))]
    tta = [t[1] for t in tta if t is not None]

    # 1. Classification + calibration ------------------------------------------------
    cls_rows, cal_rows = [], []
    for seed, keys in seeds.items():
        for k in keys:
            model = k.rsplit("_s", 1)[0]
            for scaled in (False, True):
                p = softmax(L_test[k] / (temps[k] if scaled else 1.0), axis=1)
                cls_rows.append({"system": model, "temp_scaled": scaled, "seed": seed, **metrics(p, y_test)})
        for scaled in (False, True):
            t = temps if scaled else None
            p = np.mean(member_probs(L_test, keys, t), axis=0)
            cls_rows.append({"system": "ensemble", "temp_scaled": scaled, "seed": seed, **metrics(p, y_test)})
            if len(tta) == len(common.tta_transforms) - 1:
                views = [L_test] + tta
                p_tta = np.mean([np.mean(member_probs(v, keys, t), axis=0) for v in views], axis=0)
                cls_rows.append({"system": "ensemble+tta", "temp_scaled": scaled, "seed": seed,
                                 **metrics(p_tta, y_test)})
    cls = mean_std(cls_rows, ["system", "temp_scaled"])
    cls.to_csv(res_dir / "classification.csv", index=False, encoding="utf-8-sig")
    print("\n== classification (test, mean ± std over seeds) ==")
    print(cls.to_string(index=False))

    # Reliability diagram, seed 0 ensemble
    seed0, keys0 = next(iter(seeds.items()))
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.2))
    for ax, scaled in zip(axes, (False, True)):
        p = np.mean(member_probs(L_test, keys0, temps if scaled else None), axis=0)
        conf, ok = p.max(1), p.argmax(1) == y_test
        edges = np.linspace(0, 1, 16)
        mids, accs, counts = [], [], []
        for lo, hi in zip(edges[:-1], edges[1:]):
            m = (conf > lo) & (conf <= hi)
            if m.any():
                mids.append((lo + hi) / 2)
                accs.append(ok[m].mean())
                counts.append(m.sum())
        ax.bar(mids, accs, width=1 / 15, edgecolor="k", alpha=0.8, label="accuracy")
        ax.plot([0, 1], [0, 1], "r--", label="perfect calibration")
        ax.set_title(f"{'After' if scaled else 'Before'} temperature scaling  (ECE {100 * ece(p, y_test):.2f}%)")
        ax.set_xlabel("confidence")
        ax.set_ylabel("accuracy")
        ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(fig_dir / "reliability_ensemble.png", dpi=200)
    plt.close(fig)

    # 2. Gate + error detection on clean and corrupted data ---------------------------
    corrupted = [s for s in corruptions.all_corrupted_splits() if common.logit_path(s, args.tag).exists()]
    print(f"\ncorrupted splits found: {len(corrupted)}")

    det_rows, gate_rows, corr_rows = [], [], []
    curves = {}
    gated_records = []
    for seed, keys in seeds.items():
        # Gate thresholds are tuned on VALIDATION only.
        p_val = np.mean(member_probs(L_val, keys, temps), axis=0)
        val_conf, val_ent = p_val.max(1), entropy(p_val)
        # Second option, common in deployment studies: tune on one random half
        # of the clean TEST set and report on the other half (validation here is
        # easier than test, so val-tuned gates route more than their target).
        half = np.random.default_rng(1234).permutation(len(y_test))
        half_a, half_b = half[:len(half) // 2], half[len(half) // 2:]
        p_t = np.mean(member_probs(L_test, keys, temps), axis=0)
        tuned_test = {r: (np.quantile(p_t.max(1)[half_a], r), np.quantile(entropy(p_t)[half_a], 1 - r))
                      for r in ROUTE_RATES}
        tuned = {r: (np.quantile(val_conf, r), np.quantile(val_ent, 1 - r))
                 for r in sorted(set(ROUTE_RATES + [args.route_rate]))}

        pools = {"clean": [("test", y_test, L_test)], "corrupted": []}
        for split in corrupted:
            y_c, L_c = load(split, args.tag)
            pools["corrupted"].append((split, y_c, L_c))

        for pool_name, items in pools.items():
            if not items:
                continue
            all_scores, all_wrong, raw_gate, cal_gate = defaultdict(list), [], [], []
            for split, y, L in items:
                members = member_probs(L, keys, temps)
                p, scores = uncertainty_scores(members, with_rules=not args.no_rules)
                wrong = p.argmax(1) != y
                for k, v in scores.items():
                    all_scores[k].append(v)
                all_wrong.append(wrong)
                p_raw = np.mean(member_probs(L, keys), axis=0)
                raw_gate.append((p_raw.max(1), entropy(p_raw)))
                if not args.no_rules:  # the rules were written for raw softmax outputs
                    all_scores["rule_reviewer_raw_probs"].append(
                        np.vectorize(RULE_SCORE.get)(rule_decisions(p_raw)).astype(float))
                cal_gate.append((p.max(1), entropy(p)))
                if pool_name == "corrupted":
                    name, sev = split[len("test_"):].rsplit("_", 1)
                    corr_rows.append({"corruption": name, "severity": int(sev), "seed": seed,
                                      "accuracy": 100 * (1 - wrong.mean())})
                # Per-image records for the LLM study: clean test + every corruption at severity 3
                if seed == seed0 and (split == "test" or split.endswith("_3")):
                    c_thr, e_thr = tuned[args.route_rate]
                    top = np.argsort(-p, axis=1)[:, :3]
                    ent = entropy(p)
                    rules = rule_decisions(p) if not args.no_rules else np.full(len(p), "")
                    for i in range(len(p)):
                        routed = p[i, top[i, 0]] < c_thr or ent[i] > e_thr
                        if not routed:
                            continue
                        gated_records.append({
                            "split": split, "index": i, "label": int(y[i]), "pred": int(top[i, 0]),
                            "correct": bool(top[i, 0] == y[i]),
                            **{f"top{j + 1}_id": int(top[i, j]) for j in range(3)},
                            **{f"top{j + 1}_conf": float(p[i, top[i, j]]) for j in range(3)},
                            "entropy": float(ent[i]), "margin": float(p[i, top[i, 0]] - p[i, top[i, 1]]),
                            "rule_decision": rules[i],
                        })

            wrong = np.concatenate(all_wrong)
            for name, parts in all_scores.items():
                s = np.concatenate(parts)
                sel, risk = selective(s, wrong)
                det_rows.append({"data": pool_name, "score": name, "seed": seed,
                                 **detection(s, wrong), **sel})
                if seed == seed0:
                    curves[(pool_name, name)] = risk

            for label, gate in (("raw", raw_gate), ("temp_scaled", cal_gate)):
                conf = np.concatenate([g[0] for g in gate])
                ent = np.concatenate([g[1] for g in gate])
                settings = [("paper 0.85/0.50", PAPER_CONF, PAPER_ENT)]
                if label == "temp_scaled":
                    settings += [(f"val-tuned {int(r * 100)}%", *tuned[r]) for r in ROUTE_RATES]
                keep_all = np.ones(len(conf), bool)
                if label == "temp_scaled":
                    # clean: report on test half B only; corrupted: all images
                    keep_b = np.zeros(len(conf), bool)
                    keep_b[half_b] = True
                    keep_b = keep_b if pool_name == "clean" else keep_all
                    settings = [(g, c, e, keep_all) for g, c, e in settings]
                    settings += [(f"test-half-tuned {int(r * 100)}%", *tuned_test[r], keep_b) for r in ROUTE_RATES]
                else:
                    settings = [(g, c, e, keep_all) for g, c, e in settings]
                for gname, c_thr, e_thr, keep in settings:
                    routed = ((conf < c_thr) | (ent > e_thr))[keep]
                    w = wrong[keep]
                    gate_rows.append({
                        "data": pool_name, "probs": label, "gate": gname, "seed": seed,
                        "conf_thr": c_thr, "ent_thr": e_thr,
                        "routed_%": 100 * routed.mean(),
                        "errors_routed_%": 100 * (routed & w).sum() / max(w.sum(), 1),
                        "direct_accuracy_%": 100 * (1 - w[~routed].mean()) if (~routed).any() else np.nan,
                        "routed_error_rate_%": 100 * w[routed].mean() if routed.any() else np.nan,
                    })
        print(f"seed {seed}: done")

    det = mean_std(det_rows, ["data", "score"])
    det.to_csv(res_dir / "error_detection.csv", index=False, encoding="utf-8-sig")
    print("\n== error detection (higher AUROC/AUPR better, lower AURC/risk better) ==")
    print(det.to_string(index=False))

    gate = mean_std(gate_rows, ["data", "probs", "gate"])
    gate.to_csv(res_dir / "gate.csv", index=False, encoding="utf-8-sig")
    print("\n== confidence gate ==")
    print(gate.to_string(index=False))

    if corr_rows:
        corr = pd.DataFrame(corr_rows).groupby(["corruption", "severity"])["accuracy"].agg(["mean", "std"])
        corr.round(2).to_csv(res_dir / "corruption_accuracy.csv")
        piv = corr["mean"].unstack()
        fig, ax = plt.subplots(figsize=(7, 4.5))
        for name, row in piv.iterrows():
            ax.plot(row.index, row.values, marker="o", label=name)
        ax.set_xlabel("severity")
        ax.set_ylabel("ensemble accuracy (%)")
        ax.set_xticks(corruptions.SEVERITIES)
        ax.legend(fontsize=7, ncol=2)
        fig.tight_layout()
        fig.savefig(fig_dir / "corruption_accuracy.png", dpi=200)
        plt.close(fig)

    for pool_name in ("clean", "corrupted"):
        names = [n for (p, n) in curves if p == pool_name]
        if not names:
            continue
        fig, ax = plt.subplots(figsize=(6, 4.5))
        for n in names:
            r = curves[(pool_name, n)]
            ax.plot(np.arange(1, len(r) + 1) / len(r), 100 * r, label=n)
        ax.set_xlabel("coverage (share of predictions kept)")
        ax.set_ylabel("error rate on kept predictions (%)")
        ax.set_title(f"Risk-coverage, {pool_name} test (seed {seed0})")
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(fig_dir / f"risk_coverage_{pool_name}.png", dpi=200)
        plt.close(fig)

    pd.DataFrame(gated_records).to_csv(res_dir / "gated_samples.csv", index=False, encoding="utf-8-sig")
    print(f"\n{len(gated_records):,} routed samples written for the LLM study "
          f"(seed {seed0}, val-tuned {int(args.route_rate * 100)}% gate)")
    print(f"results: {res_dir}\nfigures: {fig_dir}")


if __name__ == "__main__":
    main()
