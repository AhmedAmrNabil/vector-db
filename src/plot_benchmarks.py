"""
plot_benchmarks.py -- Generates publication-quality Recall vs. Cost curves for the Design Document.

Usage:
    /home/omar/vector-db/.venv/bin/python plot_benchmarks.py

Reads:
    - results_1level_vs_2level.json (1-Level vs 2-Level IVF)
    - results_k_sweep.json          (Sweep across K=2048, 4096, 8192)

Outputs:
    - recall_vs_cost_curve.png
    - recall_vs_latency_curve.png
    - cost_breakdown.png
"""

import os
import json
import numpy as np
import matplotlib.pyplot as plt

DATA_DIR = "/home/omar/vector-db/src"
TARGET_RECALLS = [0.75, 0.80, 0.85, 0.90, 0.95, 0.98, 0.99]


def load_json(filename: str):
    path = os.path.join(DATA_DIR, filename)
    if os.path.exists(path):
        with open(path, "r") as f:
            return json.load(f)
    return None


def plot_recall_vs_cost():
    res_k = load_json("results_k_sweep.json")
    res_1v2 = load_json("results_1level_vs_2level.json")

    if not res_k and not (res_1v2 and "1level" in res_1v2):
        print("[Plot] No 1-Level benchmark result files found yet (results_k_sweep.json).")
        return

    plt.figure(figsize=(11, 6.5), dpi=300)
    plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
    ax = plt.gca()

    palette = {
        "K_1024": "#e377c2",
        "K_2048": "#1f77b4",
        "K_4096": "#2ca02c",
        "K_8192": "#ff7f0e",
        "K_16384": "#9467bd"
    }
    markers = {
        "K_1024": "v",
        "K_2048": "o",
        "K_4096": "^",
        "K_8192": "s",
        "K_16384": "D"
    }

    # If results_k_sweep.json is available
    if res_k:
        for k_key, data in res_k.items():
            k_val = k_key.replace("K_", "")
            recalls = [d["recall"] * 100 for d in data]
            costs_mb = [d["cost"] / (1024**2) for d in data]
            color = palette.get(k_key, "#333333")
            marker = markers.get(k_key, "o")

            line, = ax.plot(recalls, costs_mb, marker=marker, markersize=6, linewidth=2.2, color=color,
                            label=f"1-Level Flat IVF (K = {k_val})")

            # Annotate selected probe counts (W)
            for d in data:
                f_pct = d["params"].get("fraction", 0) * 100
                w = d["params"].get("W", 0)
                # Annotate points near 0.2%, 0.8%, 2.5%, 6%
                if round(f_pct, 1) in [0.2, 0.8, 2.5, 6.0]:
                    ax.annotate(f"W={w}", (d["recall"] * 100, d["cost"] / 1024**2),
                                textcoords="offset points", xytext=(0, 7), ha="center", fontsize=7.5, color=color, fontweight="semibold")

    # Fallback to 1level baseline from results_1level_vs_2level.json if K-sweep only has new ones
    elif res_1v2 and "1level" in res_1v2:
        data = res_1v2["1level"]
        recalls = [d["recall"] * 100 for d in data]
        costs_mb = [d["cost"] / (1024**2) for d in data]
        ax.plot(recalls, costs_mb, marker="o", markersize=6, linewidth=2.2, color="#1f77b4", label="1-Level Flat IVF (K=2048)")
        for d in data:
            w = d["params"].get("W", 0)
            if w in [2, 4, 8, 16, 32, 64, 128]:
                ax.annotate(f"W={w}", (d["recall"] * 100, d["cost"] / 1024**2),
                            textcoords="offset points", xytext=(0, 7), ha="center", fontsize=7.5, color="#1f77b4")

    # 7 Required Target Milestones
    for tr in TARGET_RECALLS:
        ax.axvline(x=tr * 100, color="gray", linestyle=":", alpha=0.55, linewidth=1.2)
        ax.text(tr * 100, ax.get_ylim()[1] * 0.94 if ax.get_ylim()[1] > 0 else 100,
                f"{int(tr*100)}%", fontsize=8, color="#555555", ha="center", fontweight="bold")

    ax.set_title("1-Level IVF: Recall@10 vs. Hardware Cost Across Cluster Counts (K) and Probe Counts (W)",
                 fontsize=12, fontweight="bold", pad=12)
    ax.set_xlabel("Recall@10 (%)", fontsize=10.5, fontweight="bold")
    ax.set_ylabel("Total Hardware Cost (MB)\n[bytes_read + 100 * dist_bytes / 256]", fontsize=10.5, fontweight="bold")
    ax.set_xlim(55, 100)
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend(frameon=True, facecolor="white", framealpha=0.95, fontsize=10, loc="upper left")

    out_path = os.path.join(DATA_DIR, "recall_vs_cost_curve.png")
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()
    print(f"[Plot] Saved Recall vs. Cost curve to: {out_path}")


def print_k_sweep_comparison_table():
    res_k = load_json("results_k_sweep.json")
    if not res_k:
        return

    print("\n" + "=" * 95)
    print(" 1-LEVEL IVF: BEST PROBE SETTING (W) AND COST FOR EACH K ACROSS THE 7 RECALL TARGETS")
    print("=" * 95)
    header = f"{'Target Recall':<15}"
    for k_key in res_k.keys():
        k_val = k_key.replace("K_", "")
        header += f" | {f'K={k_val} (W, Cost)':<24}"
    print(header)
    print("-" * 95)

    for tr in TARGET_RECALLS:
        row = f"{f'{int(tr*100)}% Recall':<15}"
        for k_key, data in res_k.items():
            candidates = [d for d in data if d["recall"] >= tr]
            if candidates:
                best = min(candidates, key=lambda x: x["cost"])
                w = best["params"]["W"]
                cost_mb = best["cost"] / 1024**2
                rec = best["recall"] * 100
                cell = f"W={w:<3} ({cost_mb:5.2f}MB, {rec:.1f}%)"
            else:
                best = data[-1]
                w = best["params"]["W"]
                cost_mb = best["cost"] / 1024**2
                rec = best["recall"] * 100
                cell = f"W>={w:<2} ({cost_mb:5.2f}MB, {rec:.1f}%)"
            row += f" | {cell:<24}"
        print(row)
    print("=" * 95 + "\n")


if __name__ == "__main__":
    plot_recall_vs_cost()
    print_k_sweep_comparison_table()
