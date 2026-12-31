"""Compare mean held-out macro F1 from experiment summaries.

Run inside container:
    python -m finetuning_tasks.experiments.compare_results
"""

from __future__ import annotations

import json

import matplotlib.pyplot as plt
import pandas as pd

from finetuning_tasks.experiments.data_utils import OUTPUT_ROOT


def main() -> None:
    metric_files = sorted(OUTPUT_ROOT.glob("*/metrics.json"))
    if not metric_files:
        print(f"No metrics.json files found under {OUTPUT_ROOT}")
        return

    rows = [json.loads(path.read_text()) for path in metric_files]
    df = pd.DataFrame(rows).sort_values("macro_f1", ascending=False).reset_index(drop=True)

    keep_cols = [
        column
        for column in [
            "experiment",
            "macro_f1",
            "macro_f1_std",
        ]
        if column in df.columns
    ]
    summary = df[keep_cols]
    summary.to_csv(OUTPUT_ROOT / "comparison.csv", index=False)
    print(summary.to_string(index=False))

    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.barh(summary["experiment"], summary["macro_f1"], color="#2563eb")
    ax.set_xlabel("Mean held-out Macro F1")
    ax.set_xlim(0.0, 1.0)
    ax.invert_yaxis()
    ax.set_title("Ecommerce Text Classification — Stratified K-Fold")
    fig.tight_layout()
    fig.savefig(OUTPUT_ROOT / "comparison.png", dpi=150)
    plt.close(fig)
    print(f"Saved comparison to {OUTPUT_ROOT / 'comparison.csv'} and comparison.png")


if __name__ == "__main__":
    main()
