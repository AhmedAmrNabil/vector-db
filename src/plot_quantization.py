"""
plot_quantization.py -- High-resolution comparative plots for Week 7 Design Report:
1. Figure 1: Normal (Float32) vs Quantized (SQ8 + Rerank-50) Pareto Frontiers.
2. Figure 2: Pure SQ8 vs SQ8 + Two-Stage Rerank (The Quantization Ceiling & Breakthrough).
"""

import os
import json
import matplotlib.pyplot as plt
import numpy as np

DATA_DIR = "/home/omar/vector-db/src"
SWEEP_FILE = os.path.join(DATA_DIR, "results_k_sweep.json")
QUANT_FILE = os.path.join(DATA_DIR, "results_quantization.json")

BRAIN_DIR = "/home/omar/.gemini/antigravity/brain/647a6982-c94b-4638-add4-fef5e71589ed"


def load_data():
    with open(SWEEP_FILE, "r") as f:
        sweep_data = json.load(f)
    with open(QUANT_FILE, "r") as f:
        quant_data = json.load(f)
    return sweep_data, quant_data


def plot_quantized_vs_normal(sweep_data, quant_data, output_paths):
    plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
    fig, ax = plt.subplots(figsize=(10.5, 6.8), dpi=300)

    # 1. Normal K=8192
    k8_norm = sweep_data.get("K_8192", [])
    rec_k8_norm = [x["recall"] for x in k8_norm]
    cost_k8_norm = [x["cost"] / (1024**2) for x in k8_norm]
    ax.plot(cost_k8_norm, rec_k8_norm, "o--", color="#7f8c8d", linewidth=1.8, markersize=5, alpha=0.8, label="Normal Float32 (K=8,192)")

    # 2. Normal K=16384
    k16_norm = sweep_data.get("K_16384", [])
    rec_k16_norm = [x["recall"] for x in k16_norm]
    cost_k16_norm = [x["cost"] / (1024**2) for x in k16_norm]
    ax.plot(cost_k16_norm, rec_k16_norm, "s--", color="#bdc3c7", linewidth=1.8, markersize=5, alpha=0.8, label="Normal Float32 (K=16,384)")

    # 3. SQ8 + Rerank K=8192 (float32 centroids)
    k8_sq8 = quant_data.get("SQ8_Rerank50_K8192", [])
    if k8_sq8:
        rec_k8_sq8 = [x["recall"] for x in k8_sq8]
        cost_k8_sq8 = [x["cost"] / (1024**2) for x in k8_sq8]
        ax.plot(cost_k8_sq8, rec_k8_sq8, "o-", color="#1f77b4", linewidth=2.5, markersize=7, label="SQ8 + Rerank-50 (K=8,192)")

    # 4. SQ8 + Rerank K=16384 (float32 centroids)
    k16_sq8 = quant_data.get("SQ8_Rerank50_K16384", [])
    if k16_sq8:
        rec_k16_sq8 = [x["recall"] for x in k16_sq8]
        cost_k16_sq8 = [x["cost"] / (1024**2) for x in k16_sq8]
        ax.plot(cost_k16_sq8, rec_k16_sq8, "s-", color="#d62728", linewidth=2.5, markersize=7, label="SQ8 + Rerank-50 (K=16,384)")

    # 5. SQ8 with Quantized Centroids (c8) if present
    k8_c8 = quant_data.get("SQ8_c8_Rerank50_K8192", [])
    if k8_c8:
        rec_k8_c8 = [x["recall"] for x in k8_c8]
        cost_k8_c8 = [x["cost"] / (1024**2) for x in k8_c8]
        ax.plot(cost_k8_c8, rec_k8_c8, "o-.", color="#00bcd4", linewidth=2.5, markersize=7, label="Fully Quantized SQ8+c8 (K=8,192)")

    k16_c8 = quant_data.get("SQ8_c8_Rerank50_K16384", [])
    if k16_c8:
        rec_k16_c8 = [x["recall"] for x in k16_c8]
        cost_k16_c8 = [x["cost"] / (1024**2) for x in k16_c8]
        ax.plot(cost_k16_c8, rec_k16_c8, "s-.", color="#9c27b0", linewidth=2.5, markersize=7, label="Fully Quantized SQ8+c8 (K=16,384)")

    # 6. Multi-Assignment SQ8+c8 if present
    k8_multi = quant_data.get("SQ8_Multi_Rerank50_K8192", [])
    if k8_multi:
        rec_k8_multi = [x["recall"] for x in k8_multi]
        cost_k8_multi = [x["cost"] / (1024**2) for x in k8_multi]
        ax.plot(cost_k8_multi, rec_k8_multi, "D-", color="#2ca02c", linewidth=3.0, markersize=8, label="Multi-IVF SQ8+c8+Rerank (K=8,192)")

    k16_multi = quant_data.get("SQ8_Multi_Rerank50_K16384", [])
    if k16_multi:
        rec_k16_multi = [x["recall"] for x in k16_multi]
        cost_k16_multi = [x["cost"] / (1024**2) for x in k16_multi]
        ax.plot(cost_k16_multi, rec_k16_multi, "^-", color="#ff7f0e", linewidth=3.0, markersize=8, label="Multi-IVF SQ8+c8+Rerank (K=16,384)")

    # Reference milestone lines
    milestones = [0.75, 0.85, 0.95, 0.98, 0.99]
    for m in milestones:
        ax.axhline(m, color="gray", linestyle=":", linewidth=1.0, alpha=0.6)
        ax.text(2.6, m + 0.003, f"Target {m*100:.0f}%", fontsize=8.5, color="#555555", style="italic")

    # Annotations highlighting the massive savings
    ax.annotate("Normal K=8192\n135.2 MB Cost",
                xy=(135.18, 0.9918), xytext=(85, 0.965),
                arrowprops=dict(arrowstyle="->", color="#555555", lw=1.2),
                fontsize=9, fontweight="bold", color="#444444",
                bbox=dict(boxstyle="round,pad=0.3", facecolor="#f8f9fa", edgecolor="#cccccc"))

    ax.annotate("SQ8+Rerank K=16384\n29.0 MB Cost (-78.5%!)",
                xy=(29.02, 0.9910), xytext=(12, 0.998),
                arrowprops=dict(arrowstyle="->", color="#d62728", lw=1.5),
                fontsize=9, fontweight="bold", color="#d62728",
                bbox=dict(boxstyle="round,pad=0.3", facecolor="#fff5f5", edgecolor="#e0a8a8"))

    ax.set_xscale("log")
    ax.set_xlabel("Hardware Cost per Query (MB)  [Log Scale]\nCost = bytes_read + 100 × (dist_bytes / 256)", fontsize=11, fontweight="bold")
    ax.set_ylabel("Recall@10", fontsize=11, fontweight="bold")
    ax.set_title("Hardware Cost Reduction: Unquantized (Float32) vs. SQ8 + Two-Stage Rerank", fontsize=13, fontweight="bold", pad=12)
    ax.set_ylim(0.72, 1.01)
    ax.set_xlim(2.2, 170)

    # Format ticks cleanly
    ax.set_xticks([3, 5, 10, 20, 50, 100, 150])
    ax.get_xaxis().set_major_formatter(plt.ScalarFormatter())

    ax.legend(loc="lower right", frameon=True, fontsize=9.5, framealpha=0.92)
    plt.tight_layout()

    for p in output_paths:
        fig.savefig(p, dpi=300)
        print(f"[Plot Saved] {p}")
    plt.close(fig)


def plot_pure_sq8_vs_rerank(quant_data, output_paths):
    plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
    fig, ax = plt.subplots(figsize=(10, 6.5), dpi=300)

    # 1. Pure SQ8 K=8192
    p8 = quant_data.get("SQ8_Pure_K8192", [])
    rec_p8 = [x["recall"] for x in p8]
    cost_p8 = [x["cost"] / (1024**2) for x in p8]
    ax.plot(cost_p8, rec_p8, "o--", color="#1f77b4", linewidth=2.0, markersize=7, alpha=0.7, label="Pure SQ8 (K=8,192, No Rerank)")

    # 2. SQ8 + Rerank K=8192
    r8 = quant_data.get("SQ8_Rerank50_K8192", [])
    rec_r8 = [x["recall"] for x in r8]
    cost_r8 = [x["cost"] / (1024**2) for x in r8]
    ax.plot(cost_r8, rec_r8, "o-", color="#1f77b4", linewidth=2.8, markersize=8, label="SQ8 + Rerank-50 (K=8,192)")

    # 3. Pure SQ8 K=16384
    p16 = quant_data.get("SQ8_Pure_K16384", [])
    rec_p16 = [x["recall"] for x in p16]
    cost_p16 = [x["cost"] / (1024**2) for x in p16]
    ax.plot(cost_p16, rec_p16, "s--", color="#d62728", linewidth=2.0, markersize=7, alpha=0.7, label="Pure SQ8 (K=16,384, No Rerank)")

    # 4. SQ8 + Rerank K=16384
    r16 = quant_data.get("SQ8_Rerank50_K16384", [])
    rec_r16 = [x["recall"] for x in r16]
    cost_r16 = [x["cost"] / (1024**2) for x in r16]
    ax.plot(cost_r16, rec_r16, "s-", color="#d62728", linewidth=2.8, markersize=8, label="SQ8 + Rerank-50 (K=16,384)")

    # Horizontal Quantization Ceiling line
    ax.axhline(0.9166, color="#e74c3c", linestyle="-.", linewidth=2.2, alpha=0.85)
    ax.text(3.5, 0.919, "Quantization Noise Ceiling (~91.6% Recall)", fontsize=10, fontweight="bold", color="#c0392b")

    # Annotate Breakthrough
    ax.annotate("Top-50 Float32 Rerank\n(+12.8 KB disk read)\nBreaks through to 99.3% Recall!",
                xy=(37.17, 0.9916), xytext=(12, 0.96),
                arrowprops=dict(arrowstyle="->", color="#27ae60", lw=2.0),
                fontsize=9.5, fontweight="bold", color="#1e824c",
                bbox=dict(boxstyle="round,pad=0.35", facecolor="#eafaf1", edgecolor="#a3e4d7"))

    ax.set_xlabel("Hardware Cost per Query (MB)\nCost = bytes_read + 100 × (dist_bytes / 256)", fontsize=11, fontweight="bold")
    ax.set_ylabel("Recall@10", fontsize=11, fontweight="bold")
    ax.set_title("The Quantization Ceiling Effect: Pure SQ8 vs. Two-Stage Rerank", fontsize=13, fontweight="bold", pad=12)
    ax.set_ylim(0.76, 1.01)
    ax.set_xlim(2.5, 45)

    ax.legend(loc="lower right", frameon=True, fontsize=10, framealpha=0.92)
    plt.tight_layout()

    for p in output_paths:
        fig.savefig(p, dpi=300)
        print(f"[Plot Saved] {p}")
    plt.close(fig)


def plot_single_vs_multi(quant_data, output_paths):
    plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
    fig, ax = plt.subplots(figsize=(10, 6.5), dpi=300)

    # 1. Single-Assignment K=8192 (c8 + Rerank-50)
    s8 = quant_data.get("SQ8_c8_Rerank50_K8192", [])
    if s8:
        rec_s8 = [x["recall"] for x in s8]
        cost_s8 = [x["cost"] / (1024**2) for x in s8]
        ax.plot(cost_s8, rec_s8, "o-", color="#1f77b4", linewidth=2.5, markersize=8, label="Single-Assignment SQ8+c8 (K=8,192)")
        for item in s8:
            w = item["params"]["W"]
            if w in [8, 16, 66, 205, 492]:
                ax.annotate(f"W={w}", (item["cost"] / (1024**2), item["recall"]),
                            textcoords="offset points", xytext=(-12, 8), fontsize=8.5, color="#1f77b4")

    # 2. Multi-Assignment K=8192 (c8 + Rerank-50)
    m8 = quant_data.get("SQ8_Multi_Rerank50_K8192", [])
    if m8:
        rec_m8 = [x["recall"] for x in m8]
        cost_m8 = [x["cost"] / (1024**2) for x in m8]
        ax.plot(cost_m8, rec_m8, "D-", color="#2ca02c", linewidth=2.8, markersize=8, label="Multi-Assignment SQ8+c8 (K=8,192, 12% dup)")
        for item in m8:
            w = item["params"]["W"]
            if w in [8, 16, 66, 205, 492]:
                ax.annotate(f"W={w}", (item["cost"] / (1024**2), item["recall"]),
                            textcoords="offset points", xytext=(8, -12), fontsize=8.5, color="#2ca02c", fontweight="bold")

    # Reference milestone lines
    milestones = [0.85, 0.90, 0.95, 0.98, 0.99]
    for m in milestones:
        ax.axhline(m, color="gray", linestyle=":", linewidth=1.0, alpha=0.6)
        ax.text(1.2, m + 0.002, f"Target {m*100:.0f}%", fontsize=8.5, color="#555555", style="italic")

    ax.set_xlabel("Hardware Cost per Query (MB)\nCost = bytes_read + 100 × (dist_bytes / 256)", fontsize=11, fontweight="bold")
    ax.set_ylabel("Recall@10", fontsize=11, fontweight="bold")
    ax.set_title("Single-Assignment vs. Multi-Assignment (Multi-IVF) on K=8,192", fontsize=13, fontweight="bold", pad=12)
    ax.set_ylim(0.82, 1.005)
    ax.set_xlim(1.0, 40)

    ax.legend(loc="lower right", frameon=True, fontsize=10, framealpha=0.92)
    plt.tight_layout()

    for p in output_paths:
        fig.savefig(p, dpi=300)
        print(f"[Plot Saved] {p}")
    plt.close(fig)


def main():
    sweep_data, quant_data = load_data()

    out_p1_src = os.path.join(DATA_DIR, "pareto_quantized_vs_normal.png")
    out_p1_brain = os.path.join(BRAIN_DIR, "pareto_quantized_vs_normal.png")
    plot_quantized_vs_normal(sweep_data, quant_data, [out_p1_src, out_p1_brain])

    out_p2_src = os.path.join(DATA_DIR, "pure_sq8_vs_rerank.png")
    out_p2_brain = os.path.join(BRAIN_DIR, "pure_sq8_vs_rerank.png")
    plot_pure_sq8_vs_rerank(quant_data, [out_p2_src, out_p2_brain])

    out_p3_src = os.path.join(DATA_DIR, "single_vs_multi_assignment.png")
    out_p3_brain = os.path.join(BRAIN_DIR, "single_vs_multi_assignment.png")
    plot_single_vs_multi(quant_data, [out_p3_src, out_p3_brain])


if __name__ == "__main__":
    main()
