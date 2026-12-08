"""Sonuclardan ortalama +/- std tablolari ve makale grafikleri uretir.

Kullanim: python analyze.py results/<klasor>
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

STYLE = {
    "distilbert": ("DistilBERT", "#0072B2", "o"),
    "bert": ("BERT-base", "#D55E00", "s"),
    "roberta": ("RoBERTa-base", "#009E73", "^"),
    "albert": ("ALBERT-base", "#CC79A7", "D"),
}
CURVES = {
    "train_time_s": "Training time (s)",
    "infer_time_s": "Inference time (s)",
    "train_energy_j": "Training energy (J)",
    "infer_energy_j": "Inference energy (J)",
    "train_peak_ram_mb": "Training peak RAM (MB)",
    "train_peak_vram_mb": "Training peak VRAM (MB)",
    "infer_peak_ram_mb": "Inference peak RAM (MB)",
    "infer_peak_vram_mb": "Inference peak VRAM (MB)",
    "accuracy": "Accuracy",
    "f1": "F1-score",
    "yelp_accuracy": "Yelp accuracy (trained on IMDB)",
    "yelp_f1": "Yelp F1 (trained on IMDB)",
}
BASE_LEN, BASE_SIZE = 256, 5000


def save(fig, path):
    fig.tight_layout()
    fig.savefig(path.with_suffix(".png"), dpi=300)
    fig.savefig(path.with_suffix(".pdf"))
    plt.close(fig)


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    folder = Path(sys.argv[1])
    rows = [json.loads(f.read_text()) for f in folder.glob("*_seed*.json")]
    if not rows:
        sys.exit("Bu klasorde sonuc yok.")
    df = pd.DataFrame(rows)
    out = folder / "analysis"
    out.mkdir(exist_ok=True)
    df.sort_values(["model", "train_size", "seed"]).to_csv(out / "all_runs.csv", index=False)

    metrics = [m for m in CURVES if df[m].notna().any()]
    full = df.groupby(["model", "train_size", "max_len"])
    full[metrics].mean().add_suffix("_mean").join(
        full[metrics].std().add_suffix("_std")).to_csv(out / "summary.csv")
    print("Kosum sayisi:")
    print(full.size().unstack([1, 2]).T)

    exponents = []
    sizes = set(df["train_size"])
    length_size = BASE_SIZE if BASE_SIZE in sizes else min(sizes)
    experiments = [
        ("size", "train_size", df[df["max_len"] == BASE_LEN], "Training samples"),
        ("length", "max_len", df[df["train_size"] == length_size],
         "Sequence length (tokens)"),
    ]
    for exp, x, part, xlabel in experiments:
        grouped = part.groupby(["model", x])
        mean, std = grouped[metrics].mean(), grouped[metrics].std()
        for metric in metrics:
            if mean[metric].isna().all():
                continue
            fig, ax = plt.subplots(figsize=(3.5, 2.6))
            for key, (label, color, marker) in STYLE.items():
                if key not in mean.index.get_level_values(0):
                    continue
                m, s = mean.loc[key][metric], std.loc[key][metric].fillna(0)
                ax.errorbar(m.index, m, yerr=s, label=label, color=color,
                            marker=marker, capsize=3)
                # Deneysel us: maliyet ~ x^k  (log-log dogrusunun egimi)
                if ("time" in metric or "energy" in metric) and len(m) > 1 and (m > 0).all():
                    k = np.polyfit(np.log(m.index.to_numpy(float)), np.log(m.to_numpy(float)), 1)[0]
                    exponents.append({"experiment": exp, "model": key,
                                      "metric": metric, "k": round(k, 3)})
            ax.set_xlabel(xlabel)
            ax.set_ylabel(CURVES[metric])
            ax.grid(alpha=0.3)
            ax.legend(fontsize=7)
            save(fig, out / f"{exp}_{metric}")
    pd.DataFrame(exponents).to_csv(out / "exponents.csv", index=False)

    base = df[df["max_len"] == BASE_LEN]
    grouped = base.groupby(["model", "train_size"])
    mean, std = grouped[metrics].mean(), grouped[metrics].std()

    # Basari - maliyet dengesi (en buyuk veri boyutunda)
    largest = base["train_size"].max()
    for cost in ["train_time_s", "train_energy_j", "train_peak_vram_mb", "infer_energy_j"]:
        if cost not in metrics:
            continue
        fig, ax = plt.subplots(figsize=(3.5, 2.6))
        for key, (label, color, marker) in STYLE.items():
            if (key, largest) not in mean.index:
                continue
            ax.scatter(mean.loc[(key, largest), cost], mean.loc[(key, largest), "f1"],
                       color=color, marker=marker, s=60, label=label)
        ax.set_xlabel(CURVES[cost])
        ax.set_ylabel("F1-score")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
        save(fig, out / f"tradeoff_f1_vs_{cost}")

    # IEEE makalesine yapistirilacak tablo
    cols = ["f1", "train_time_s", "infer_time_s", "train_energy_j",
            "infer_energy_j", "train_peak_vram_mb", "yelp_f1"]
    cols = [c for c in cols if c in metrics]
    lines = ["\\begin{tabular}{l" + "c" * len(cols) + "}", "\\hline",
             " & ".join(["Model"] + [CURVES[c] for c in cols]) + " \\\\", "\\hline"]
    for key, (label, *_) in STYLE.items():
        if (key, largest) not in mean.index:
            continue
        cells = [label]
        for c in cols:
            digits = 4 if c.endswith("f1") else 1
            m, s = mean.loc[(key, largest), c], std.loc[(key, largest), c]
            s_text = "--" if pd.isna(s) else f"{s:.{digits}f}"
            cells.append(f"{m:.{digits}f} $\\pm$ {s_text}")
        lines.append(" & ".join(cells) + " \\\\")
    lines += ["\\hline", "\\end{tabular}"]
    (out / "table_largest.tex").write_text("\n".join(lines))
    print(f"\nGrafikler ve tablolar: {out}")


if __name__ == "__main__":
    main()
