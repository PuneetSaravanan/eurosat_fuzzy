from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, Any, Tuple

import csv
import numpy as np
import pandas as pd

# loads the metrics csv from a run
def load_metrics_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Missing metrics file: {path}")
    return pd.read_csv(path)

# loads the test metrics from a run
def load_test_metrics_txt(path: Path) -> Dict[str, float]:
    out: Dict[str, float] = {}
    if path.exists():
        with path.open("r") as f:
            for line in f:
                if "=" in line:
                    k, v = line.strip().split("=", 1)
                    out[k.strip()] = float(v.strip())
    return out


def best_row(df: pd.DataFrame, key: str = "val_acc") -> pd.Series:
    if key not in df.columns or df.empty:
        raise ValueError(f"{key} not found in metrics or empty metrics")
    idx = int(df[key].idxmax())
    return df.loc[idx]

# creates a summary of the different output files from a run
def summarize_run(run_dir: Path) -> Dict[str, Any]:
    metrics_path = run_dir / "metrics.csv"
    test_txt = run_dir / "TEST_METRICS.txt"
    cm_val = run_dir / "confusion_matrix_val.npy"
    cm_test = run_dir / "confusion_matrix_test.npy"

    df = load_metrics_csv(metrics_path)
    best = best_row(df, "val_acc")
    test = load_test_metrics_txt(test_txt)
    out: Dict[str, Any] = {
        "best_epoch": int(best["epoch"]),
        "best_val_acc": float(best["val_acc"]),
        "best_val_loss": float(best["val_loss"]),
        "final_test_acc": float(test.get("test_acc", float("nan"))),
        "final_test_loss": float(test.get("test_loss", float("nan"))),
    }
    if cm_val.exists():
        out["cm_val_path"] = str(cm_val.resolve())
    if cm_test.exists():
        out["cm_test_path"] = str(cm_test.resolve())
    return out

# creates a summary table that compares the manual labels to the fuzzy ones
def write_summary_table(baseline: Dict[str, Any], fuzzy: Dict[str, Any], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    # CSV
    csv_path = out_dir / "compare_results.csv"
    with csv_path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["metric", "baseline", "fuzzy", "difference(fuzzy-baseline)"])
        def row(metric: str, fmt="{:.6f}"):
            b = baseline.get(metric, float("nan"))
            z = fuzzy.get(metric, float("nan"))
            try:
                d = z - b
                w.writerow([metric, fmt.format(b), fmt.format(z), fmt.format(d)])
            except Exception:
                w.writerow([metric, b, z, ""])
        row("best_epoch", "{:d}")
        row("best_val_acc")
        row("best_val_loss")
        row("final_test_acc")
        row("final_test_loss")

    md = out_dir / "summary.md"
    with md.open("w") as f:
        f.write("# Comparison: Baseline vs Fuzzy\n\n")
        f.write("## Key metrics\n\n")
        f.write("| metric | baseline | fuzzy | Δ (fuzzy-baseline) |\n")
        f.write("|---|---:|---:|---:|\n")
        def mdrow(metric: str, fmt="{:.6f}"):
            b = baseline.get(metric, float("nan"))
            z = fuzzy.get(metric, float("nan"))
            try:
                d = z - b
                f.write(f"| {metric} | {fmt.format(b)} | {fmt.format(z)} | {fmt.format(d)} |\n")
            except Exception:
                f.write(f"| {metric} | {b} | {z} |  |\n")
        mdrow("best_epoch", "{:d}")
        mdrow("best_val_acc")
        mdrow("best_val_loss")
        mdrow("final_test_acc")
        mdrow("final_test_loss")
        f.write("\n## Artifacts\n")
        if "cm_val_path" in baseline: f.write(f"- Baseline val CM: `{baseline['cm_val_path']}`\n")
        if "cm_test_path" in baseline: f.write(f"- Baseline test CM: `{baseline['cm_test_path']}`\n")
        if "cm_val_path" in fuzzy: f.write(f"- Fuzzy val CM: `{fuzzy['cm_val_path']}`\n")
        if "cm_test_path" in fuzzy: f.write(f"- Fuzzy test CM: `{fuzzy['cm_test_path']}`\n")

    print(f"Wrote: {csv_path}")
    print(f"Wrote: {md}")

def main():
    ap = argparse.ArgumentParser(description="Compare baseline vs fuzzy training runs.")
    ap.add_argument("--baseline_dir", type=str, required=True)
    ap.add_argument("--fuzzy_dir", type=str, required=True)
    ap.add_argument("--out_dir", type=str, required=True)
    args = ap.parse_args()

    baseline = summarize_run(Path(args.baseline_dir))
    fuzzy = summarize_run(Path(args.fuzzy_dir))
    write_summary_table(baseline, fuzzy, Path(args.out_dir))

if __name__ == "__main__":
    main()
