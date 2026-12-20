"""Plot paired Push-T outcomes and timing on the native Unitree tool."""
from pathlib import Path
import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent


def rows(name):
    with (HERE / name).open() as f:
        return list(csv.DictReader(f))


def main():
    comparison = rows("native_push_comparison.csv")
    labels = ["Shooting", "Neural MPC", "MPPI", "Annealed MPPI", "Hybrid"]
    methods = ["random_mpc", "neural_mpc", "chunk_mppi", "annealed_mppi", "hybrid_mpc"]
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.4), layout="constrained")
    for i, method in enumerate(methods):
        data = [r for r in comparison if r["group"] == "new_" + method]
        final = [r for r in data if r["final"] == "1"]
        offsets = np.array([int(r["seed"]) - 104.5 for r in final]) * .026
        values = [float(r["coverage"]) for r in final]
        axes[0].scatter(i + offsets, values, c="#176f82", s=19, alpha=.8)
        axes[0].plot([i-.20, i+.20], [np.mean(values)]*2, color="#172e39")
    axes[0].axhline(.8, color="#a64d1d", linestyle="--", linewidth=1)
    axes[0].set(xticks=range(5), xticklabels=labels, ylabel="Final target coverage",
                ylim=(-.04,1.03), title="Standard goals, single RGB camera")
    axes[0].tick_params(axis="x", rotation=24)
    old = [r for r in comparison if r["group"]=="best_hard" and r["final"]=="1"]
    improved = [r for r in rows("rotation_native_hard.csv") if r["final"]=="1"]
    for a,b in zip(sorted(old,key=lambda r:r["seed"]),sorted(improved,key=lambda r:r["seed"])):
        assert a["seed"] == b["seed"]
        axes[1].plot([0,1], [float(a["yaw_deg"]),float(b["yaw_deg"])], "o-", alpha=.7,
                     color="#176f82", markersize=4)
    axes[1].set(xticks=[0,1], xticklabels=["Hybrid, 16 rollouts","Rotation MPC, 40"],
                xlim=(-.34,1.34), ylabel="Final absolute yaw error (degrees)",
                title="Large rotations, paired starts")
    for ax in axes:
        ax.spines[["top","right"]].set_visible(False)
        ax.grid(axis="y",alpha=.18)
    fig.savefig(HERE / "native_push_comparison.png", dpi=165)


if __name__ == "__main__":
    main()
