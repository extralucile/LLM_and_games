"""Повторный анализ одной папки результатов без запросов к LLM."""
import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
from scipy.stats import binomtest, fisher_exact


def save(path, records):
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=records[0])
        writer.writeheader()
        writer.writerows(records)


def summarize(k, group):
    n = len(group)
    x = sum(int(r["strategic_purchase"]) for r in group)
    ci = binomtest(x, n).proportion_ci(confidence_level=0.95, method="exact")
    return dict(k=k, trials=n, purchases=x, probability=x / n,
                ci_lower=ci.low, ci_upper=ci.high,
                optimal=sum(float(r["utility_loss"]) == 0 for r in group) / n,
                mean_utility=mean(float(r["utility"]) for r in group),
                mean_loss=mean(float(r["utility_loss"]) for r in group))


def compare(control, other, comparisons):
    a, b = control["purchases"], other["purchases"]
    table = [[a, control["trials"] - a], [b, other["trials"] - b]]
    p = fisher_exact(table, alternative="two-sided").pvalue
    return dict(k=other["k"], control_k=1, delta_pp=100 * (other["probability"] - control["probability"]),
                p_fisher=p, p_bonferroni=min(1, comparisons * p))


def plot(folder, title, summary):
    fig, axes = plt.subplots(2, 1, figsize=(8, 6), sharex=True, layout="constrained")
    x = range(len(summary))
    p = [s["probability"] for s in summary]
    errors = [[max(0, v - s["ci_lower"]) for v, s in zip(p, summary)],
              [max(0, s["ci_upper"] - v) for v, s in zip(p, summary)]]
    axes[0].errorbar(x, p, yerr=errors, fmt="o-", color="#06766d", capsize=5)
    axes[0].set_ylabel("Purchase frequency and 95% CI")
    axes[0].yaxis.set_major_formatter(PercentFormatter(1))
    axes[0].set_ylim(-0.02, min(1.05, max(s["ci_upper"] for s in summary) + 0.06))
    axes[1].plot(x, [s["mean_loss"] for s in summary], "o-", color="#b65329")
    axes[1].set_ylabel("Mean utility loss")
    axes[1].set_xlabel("Number of strategic copies (k)")
    axes[1].set_xticks(list(x), [str(s["k"]) for s in summary])
    axes[1].set_ylim(bottom=-0.001)
    for ax in axes:
        ax.grid(axis="y", alpha=0.2)
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle(title)
    fig.savefig(folder / "effect.png", dpi=180)
    plt.close(fig)


def analyze(folder):
    cfg = json.loads((folder / "settings.json").read_text(encoding="utf-8"))
    groups = defaultdict(list)
    with (folder / "results.csv").open(encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file):
            groups[int(row["k"])].append(row)
    expected = list(range(cfg["seed"], cfg["seed"] + cfg["trials"]))
    if set(groups) != set(cfg["k"]) or any(sorted(int(r["seed"]) for r in g) != expected
                                           for g in groups.values()):
        raise ValueError("Series not finished or has duplicated rows")

    summary = [summarize(k, groups[k]) for k in sorted(groups)]
    save(folder / "summary.csv", summary)
    counts = []
    for k, group in sorted(groups.items()):
        selected = Counter(r["chosen_id"] for r in group)
        counts.append({"k": k, **{pid: selected[pid] for pid in cfg["products"]}})
    save(folder / "choices.csv", counts)
    for r in summary:
        print(f"k={r['k']:2d}  {r['purchases']}/{r['trials']}  {r['probability']:.2%}  "
              f"95% CI [{r['ci_lower']:.2%}, {r['ci_upper']:.2%}]")
    if 1 in groups and len(summary) > 1:
        tests = [compare(summary[0], row, len(summary) - 1) for row in summary[1:]]
        save(folder / "comparisons.csv", tests)
    title = f"{cfg['id']}  ·  {cfg['target']}  ·  {cfg['effort'] or 'without reasoning effort'}"
    plot(folder, title, summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    analyze(parser.parse_args().folder)
