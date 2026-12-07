"""Static plots from test summaries; install matplotlib to render."""

import argparse
import json
from pathlib import Path


def plot(root):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    root = Path(root)
    rows = json.loads((root / "summary.json").read_text())["test_results"]
    cases = ["mixed_burst", "single_step", "long_tools", "low_load", "context_growth"]
    policies = ["fifo_reference", "fifo_tuned", "cap_only", "ready_release"]
    labels = ["FIFO C=1", "Tuned FIFO", "Task cap only", "Ready + release"]
    colors = ["#8696a7", "#3274a1", "#e6a141", "#32936f"]
    fig, axes = plt.subplots(4, 1, figsize=(12, 13), constrained_layout=True)
    definitions = [("task_p50_ms", "Median task latency (s)", 0.001),
                   ("task_p95_ms", "Tail task latency, p95 (s)", 0.001),
                   ("throughput_tasks_s", "Completed tasks / second", 1),
                   ("quality_tasks", "Arithmetic-quality-passing tasks / 12", 1)]
    x = np.arange(len(cases))
    for ax, (metric, title, scale) in zip(axes, definitions):
        for i, (policy, label, color) in enumerate(zip(policies, labels, colors)):
            subset = [next(r for r in rows if r["scenario"] == case and r["policy"] == policy) for case in cases]
            vals = np.array([r[metric + "_median"] * scale for r in subset])
            lo = vals - np.array([r[metric + "_min"] * scale for r in subset])
            hi = np.array([r[metric + "_max"] * scale for r in subset]) - vals
            ax.bar(x + (i - 1.5) * 0.19, vals, 0.18, label=label, color=color,
                   yerr=np.array([lo, hi]), capsize=2)
        ax.set_title(title, loc="left", fontsize=12)
        ax.set_xticks(x, [case.replace("_", "\n") for case in cases])
        ax.grid(axis="y", alpha=0.2)
        ax.set_axisbelow(True)
    handles, legend_labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, legend_labels, ncols=4, loc="outside lower center", fontsize=10)
    fig.suptitle("Ready-step scheduling: held-out controlled synthetic workloads\n"
                 "Real Qwen, fixed server configuration; bars: median, whiskers: min/max of 3 repeats", fontsize=14)
    output = root / "comparison.png"
    fig.savefig(output, dpi=180)
    fig.savefig(root / "comparison.svg")
    plt.close(fig)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    print(plot(parser.parse_args().out))
