"""
Turn the result CSVs into LaTeX tables for the paper.

    python make_tables.py               # reads outputs/results/main (+ ce), writes outputs/paper_tables/*.tex

Every table is a standalone tabular body that the paper pulls in with
\\input{tables/<name>.tex}. Missing result files are skipped with a note,
so this can be run at any point of the pipeline.
"""

import argparse
import re
from pathlib import Path

import pandas as pd

import common

SYSTEM_NAMES = {"convnext_tiny": "ConvNeXt-Tiny", "resnet18": "ResNet-18",
                "efficientnet_b0": "EfficientNet-B0", "ensemble": "Ensemble (3 models)",
                "ensemble+tta": "Ensemble + TTA"}
SCORE_NAMES = {"max_prob": "Max. probability", "entropy": "Entropy", "margin": "Margin",
               "member_disagreement": "Member disagreement", "mutual_information": "Mutual information",
               "rule_reviewer": "Rule-based reviewer (calibrated probs.)",
               "rule_reviewer_raw_probs": "Rule-based reviewer (raw probs.)"}


def pm(cell, digits=2):
    """'99.4 ± 0.05' -> '99.40 $\\pm$ 0.05'; plain numbers are rounded."""
    if pd.isna(cell):
        return "--"
    s = str(cell)
    m = re.match(r"\s*(-?[\d.eE+-]+|nan)\s*±\s*(-?[\d.eE+-]+|nan)", s)
    if m:
        mean, std = float(m.group(1)), float(m.group(2))
        if mean != mean:
            return "--"
        return f"{mean:.{digits}f} $\\pm$ {std:.{digits}f}"
    try:
        return f"{float(s):.{digits}f}"
    except ValueError:
        return s.replace("%", "\\%").replace("_", "\\_")


def tabular(header, rows, align):
    lines = [f"\\begin{{tabular}}{{{align}}}", "\\toprule", " & ".join(header) + " \\\\", "\\midrule"]
    for r in rows:
        lines.append("\\midrule" if r == "MID" else " & ".join(r) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(lines) + "\n"


def classification(res):
    df = pd.read_csv(res / "classification.csv")
    rows = []
    for scaled in (False, True):
        sub = df[df.temp_scaled == scaled]
        if rows:
            rows.append("MID")
        for _, r in sub.iterrows():
            rows.append([SYSTEM_NAMES.get(r.system, r.system), "yes" if scaled else "no",
                         pm(r.accuracy), pm(r.macro_f1), pm(r.nll, 3), pm(r.ece), pm(r.brier, 4)])
    return tabular(["System", "Temp. scaled", "Accuracy (\\%)", "Macro F1 (\\%)", "NLL", "ECE (\\%)", "Brier"],
                   rows, "llccccc")


def ablation(res_main, res_ce):
    rows = []
    for name, res in (("Smoothing + focal + mixup", res_main), ("Plain cross-entropy", res_ce)):
        df = pd.read_csv(res / "classification.csv")
        df = df[(df.system == "ensemble") & (df.temp_scaled == False)]  # noqa: E712
        for _, r in df.iterrows():
            rows.append([name, pm(r.accuracy), pm(r.ece), pm(r.nll, 3)])
    return tabular(["Training loss", "Accuracy (\\%)", "ECE (\\%)", "NLL"], rows, "lccc")


def gate(res):
    df = pd.read_csv(res / "gate.csv")
    rows = []
    for data in ("clean", "corrupted"):
        sub = df[df.data == data]
        if sub.empty:
            continue
        if rows:
            rows.append("MID")
        for _, r in sub.iterrows():
            probs = "raw" if r.probs == "raw" else "temp.\\ scaled"
            rows.append([data, probs, str(r.gate).replace("%", "\\%"), pm(r["routed_%"]),
                         pm(r["errors_routed_%"]), pm(r["direct_accuracy_%"])])
    return tabular(["Test data", "Probabilities", "Gate", "Routed (\\%)", "Errors routed (\\%)",
                    "Accuracy not routed (\\%)"], rows, "lllccc")


def error_detection(res):
    df = pd.read_csv(res / "error_detection.csv")
    rows = []
    for data in ("clean", "corrupted"):
        sub = df[df.data == data]
        if sub.empty:
            continue
        if rows:
            rows.append("MID")
        for _, r in sub.iterrows():
            rows.append([data, SCORE_NAMES.get(r.score, r.score), pm(r.auroc), pm(r.aupr_err),
                         pm(r.aurc), pm(r["risk@95"])])
    return tabular(["Test data", "Score", "AUROC (\\%)", "AUPR-err (\\%)", "AURC ($\\times 10^3$)",
                    "Risk @ 95\\% cov. (\\%)"], rows, "llcccc")


def corruption(res):
    df = pd.read_csv(res / "corruption_accuracy.csv")
    piv = df.pivot(index="corruption", columns="severity", values="mean")
    piv["avg"] = piv.mean(axis=1)
    piv = piv.sort_values("avg", ascending=False)
    rows = [[c.replace("_", " ")] + [f"{v:.1f}" for v in r.values] for c, r in piv.iterrows()]
    rows.append("MID")
    rows.append(["mean"] + [f"{v:.1f}" for v in piv.mean().values])
    sev = [str(s) for s in piv.columns[:-1]]
    return tabular(["Corruption"] + [f"Sev. {s}" for s in sev] + ["Mean"], rows, "l" + "c" * (len(sev) + 1))


def vlm(res):
    files = sorted(res.glob("vlm_summary_*.csv"))
    if not files:
        raise FileNotFoundError("vlm_summary_*.csv")
    df = pd.concat(pd.read_csv(f) for f in files)
    many = df.vlm.nunique() > 1
    is_vlm = df.method.str.startswith("VLM")
    if many:  # name the model on VLM rows; keep the shared baseline rows once
        df.loc[is_vlm, "method"] = df.loc[is_vlm, "vlm"].str.replace("-Instruct", "") + " " + \
            df.loc[is_vlm, "method"].str[4:]
        df = pd.concat([df[~is_vlm].drop_duplicates(["data", "method"]), df[is_vlm]])
    rows = []
    for data in ("clean", "corrupted", "all"):
        sub = df[df.data == data]
        if sub.empty:
            continue
        if rows:
            rows.append("MID")
        for _, r in sub.iterrows():
            if str(r.method).startswith("entropy"):
                continue
            if data == "all" and "hires" in str(r.method).lower():  # clean images only: shown in the clean block
                continue
            rows.append([data, str(r.method).replace("_", " "), pm(r.get("accuracy_%")),
                         pm(r.get("error_recall_%")), pm(r.get("error_precision_%")),
                         pm(r.get("false_alarm_%")),
                         "--" if pd.isna(r.get("fixed_errors")) else str(int(r.fixed_errors)),
                         "--" if pd.isna(r.get("broke_correct")) else str(int(r.broke_correct))])
    return tabular(["Routed images", "Reviewer", "Accuracy (\\%)", "Error recall (\\%)",
                    "Error precision (\\%)", "False alarms (\\%)", "Fixed", "Broken"], rows, "llcccccc")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="main")
    ap.add_argument("--out", type=Path, default=common.OUT_ROOT / "outputs" / "paper_tables")
    args = ap.parse_args()
    res = common.RESULT_DIR / args.tag
    args.out.mkdir(parents=True, exist_ok=True)

    jobs = {
        "classification": lambda: classification(res),
        "ablation_loss": lambda: ablation(res, common.RESULT_DIR / "ce"),
        "gate": lambda: gate(res),
        "error_detection": lambda: error_detection(res),
        "corruption": lambda: corruption(res),
        "vlm": lambda: vlm(res),
    }
    for name, fn in jobs.items():
        try:
            fname = f"{name}.tex" if common.DATASET == "gtsrb" else f"{common.DATASET}_{name}.tex"
            (args.out / fname).write_text(fn(), encoding="utf-8")
            print(f"wrote {fname}")
        except FileNotFoundError as e:
            print(f"skip {name}: {Path(str(e)).name if 'csv' in str(e) else e} not found yet")


if __name__ == "__main__":
    main()
