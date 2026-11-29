import argparse
import matplotlib.pyplot as plt
import pandas as pd
from ml import config as C


def plot_comparison(datasets, labels, out_path="results/comparison_plot.png"):
    fig, axes = plt.subplots(3, 1, figsize=(12, 10), sharex=False)

    for df_path, label in zip(datasets, labels):
        df = pd.read_csv(df_path, parse_dates=["ts"])
        t = (df["ts"] - df["ts"].iloc[0]).dt.total_seconds()

        axes[0].plot(t, df["p95"] * 1000, label=f"{label} (p95)", linewidth=1.5)
        axes[1].plot(t, df["replicas"], label=f"{label} Replicas", linewidth=1.5)
        axes[2].plot(t, df["theta"] * 100, label=f"{label} Throttling %", linewidth=1.2)

    axes[0].set_ylabel("P95 Latency (ms)")
    axes[0].set_title("P95 End-to-End Request Latency Under Workload")
    axes[0].grid(True, linestyle="--", alpha=0.6)
    axes[0].legend()

    axes[1].set_ylabel("Replicas Count")
    axes[1].set_title("Pod Allocation Over Time")
    axes[1].grid(True, linestyle="--", alpha=0.6)
    axes[1].legend()

    axes[2].set_ylabel("Kernel CFS Throttled %")
    axes[2].set_title("Linux CFS Throttled Periods Percentage (Kernel Telemetry)")
    axes[2].set_xlabel("Elapsed Time (Seconds)")
    axes[2].grid(True, linestyle="--", alpha=0.6)
    axes[2].legend()

    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"Saved combined: {out_path}")

    # 2. Image 1: Standalone P95 Latency
    fig1, ax1 = plt.subplots(figsize=(10, 4.5))
    for df_path, label in zip(datasets, labels):
        df = pd.read_csv(df_path, parse_dates=["ts"])
        t = (df["ts"] - df["ts"].iloc[0]).dt.total_seconds()
        ax1.plot(t, df["p95"] * 1000, label=f"{label} (p95)", linewidth=1.5)
    ax1.set_ylabel("P95 Latency (ms)")
    ax1.set_xlabel("Elapsed Time (Seconds)")
    ax1.set_title("P95 End-to-End Request Latency Under Workload")
    ax1.grid(True, linestyle="--", alpha=0.6)
    ax1.legend()
    fig1.tight_layout()
    fig1.savefig("results/latency_p95.png", dpi=300)
    plt.close(fig1)
    print("Saved image 1: results/latency_p95.png")

    # 3. Image 2: Standalone Pod Allocation
    fig2, ax2 = plt.subplots(figsize=(10, 4.5))
    for df_path, label in zip(datasets, labels):
        df = pd.read_csv(df_path, parse_dates=["ts"])
        t = (df["ts"] - df["ts"].iloc[0]).dt.total_seconds()
        ax2.plot(t, df["replicas"], label=f"{label} Replicas", linewidth=1.5)
    ax2.set_ylabel("Replicas Count")
    ax2.set_xlabel("Elapsed Time (Seconds)")
    ax2.set_title("Pod Allocation Over Time")
    ax2.grid(True, linestyle="--", alpha=0.6)
    ax2.legend()
    fig2.tight_layout()
    fig2.savefig("results/pod_allocation.png", dpi=300)
    plt.close(fig2)
    print("Saved image 2: results/pod_allocation.png")

    # 4. Image 3: Standalone Linux CFS Throttling
    fig3, ax3 = plt.subplots(figsize=(10, 4.5))
    for df_path, label in zip(datasets, labels):
        df = pd.read_csv(df_path, parse_dates=["ts"])
        t = (df["ts"] - df["ts"].iloc[0]).dt.total_seconds()
        ax3.plot(t, df["theta"] * 100, label=f"{label} Throttling %", linewidth=1.2)
    ax3.set_ylabel("Kernel CFS Throttled %")
    ax3.set_xlabel("Elapsed Time (Seconds)")
    ax3.set_title("Linux CFS Throttled Periods Percentage (Kernel Telemetry)")
    ax3.grid(True, linestyle="--", alpha=0.6)
    ax3.legend()
    fig3.tight_layout()
    fig3.savefig("results/kernel_cfs_throttling.png", dpi=300)
    plt.close(fig3)
    print("Saved image 3: results/kernel_cfs_throttling.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--files", nargs="+", required=True, help="List of dataset CSV files to compare")
    parser.add_argument("--labels", nargs="+", required=True, help="Labels for each dataset")
    parser.add_argument("--out", default="results/comparison_plot.png")
    args = parser.parse_args()

    plot_comparison(args.files, args.labels, args.out)
