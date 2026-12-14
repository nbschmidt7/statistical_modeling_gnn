# %% [markdown]
# # L-Town PI-GNN: Training Curves & Held-Out Test Benchmark Plots
# Reads `*_history.json` and `benchmark_summary.json` from `prod_runs/ltown_2model_head_demand`
# and exports two 300-DPI figures:
# 1. `fig1_training_curves.png` — 3-seed mean ± 1 SD validation curves, mask schedule, & LR/physics events
# 2. `fig2_test_benchmark.png` — Full 5-minute test benchmark (Days 311–365, 15,840 snapshots)

# %%
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

# Paths & Config
REPO_ROOT = Path(__file__).resolve().parent.parent if "__file__" in globals() else Path.cwd().parent
RUN_DIR = REPO_ROOT / "prod_runs" / "ltown_2model_head_demand"
PLOT_DIR = RUN_DIR / "plots"
PLOT_DIR.mkdir(parents=True, exist_ok=True)

MODELS = [
    "model_0_data_only",
    "model_1_fixed_anneal",
    "model_3_curriculum_fixed_w",
]
SEEDS = [42, 43, 44]

STYLES = {
    "model_0_data_only": {
        "label": "Data-Only GNN",
        "short": "Data-Only",
        "color": "#6e7781",
        "marker": "s",
        "ls": "--",
    },
    "model_1_fixed_anneal": {
        "label": "Fixed Sparsity + Physics",
        "short": "Fixed + Physics",
        "color": "#1f77b4",
        "marker": "o",
        "ls": "-.",
    },
    "model_3_curriculum_fixed_w": {
        "label": "Curriculum + Physics",
        "short": "Curriculum + Physics",
        "color": "#d62728",
        "marker": "^",
        "ls": "-",
    },
}

plt.rcParams.update({
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
    "legend.fontsize": 8.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


# %%
# ==============================================================================
# FIGURE 1: 3-Seed Training & Validation Curves
# ==============================================================================
def load_histories():
    histories = {m: [] for m in MODELS}
    for m in MODELS:
        for s in SEEDS:
            p = RUN_DIR / f"{m}_seed{s}_history.json"
            if p.exists():
                with open(p) as f:
                    histories[m].append(json.load(f))
    return histories


histories = load_histories()

fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.5), sharex=True)
ax_mse, ax_head, ax_flow, ax_mask = axes.ravel()

print("=== Curriculum & LR Decay Event Summary (Across Seeds) ===")
for m in MODELS:
    runs = histories[m]
    if not runs:
        continue
    st = STYLES[m]
    epochs = np.array([row["epoch"] for row in runs[0]["history"]])

    val_mse = np.array([[r["val"]["total_data_mse"] for r in run["history"]] for run in runs])
    val_head = np.array([[r["val"]["head_rmse_m"] for r in run["history"]] for run in runs])
    val_flow = np.array([[r["val"]["flow_rmse_m3s"] * 1e3 for r in run["history"]] for run in runs])  # L/s
    node_mask = np.array([[r["train"]["node_mask_rate"] * 100.0 for r in run["history"]] for run in runs])

    for ax, arr in [(ax_mse, val_mse), (ax_head, val_head), (ax_flow, val_flow), (ax_mask, node_mask)]:
        mean = arr.mean(axis=0)
        std = arr.std(axis=0, ddof=1) if arr.shape[0] > 1 else np.zeros_like(mean)
        ax.plot(epochs, mean, label=st["label"], color=st["color"], linestyle=st["ls"], lw=2.0)
        ax.fill_between(epochs, mean - std, mean + std, color=st["color"], alpha=0.15)

    lr_5e4_eps, lr_25e4_eps = [], []
    for run in runs:
        for row in run["history"]:
            ev = row.get("curriculum_event") or ""
            if ev == "lr_decay:5.00e-04" or ev.startswith("physics:3"):
                lr_5e4_eps.append(row["epoch"])
            elif ev == "lr_decay:2.50e-04" or ev.startswith("physics:4"):
                lr_25e4_eps.append(row["epoch"])

    print(
        f"{m:<28} | Best Ep: {[r['best_epoch'] for r in runs]} | "
        f"LR->5e-4 Ep: {lr_5e4_eps} | LR->2.5e-4 Ep: {lr_25e4_eps}"
    )

    if lr_5e4_eps:
        ax_mse.axvline(float(np.median(lr_5e4_eps)), color=st["color"], linestyle=":", alpha=0.65, lw=1.2)
    if lr_25e4_eps:
        ax_mse.axvline(float(np.median(lr_25e4_eps)), color=st["color"], linestyle="--", alpha=0.65, lw=1.2)

ax_mse.set_yscale("log")
ax_mse.set_ylabel("Validation Masked Data MSE (log)")
ax_mse.set_title("(a) Validation Total Data MSE (dotted: 5e-4, dashed: 2.5e-4)")
ax_mse.grid(True, which="both", alpha=0.25)
ax_mse.legend(loc="upper right")

ax_head.set_ylabel("Validation Head / Pressure RMSE (m)")
ax_head.set_title("(b) Validation Junction Head & Pressure RMSE")
ax_head.grid(True, alpha=0.25)

ax_flow.set_xlabel("Training Epoch")
ax_flow.set_ylabel("Validation Pipe Flow RMSE (L/s)")
ax_flow.set_title("(c) Validation Pipe Flow RMSE (1 L/s = 10⁻³ m³/s)")
ax_flow.grid(True, alpha=0.25)

ax_mask.set_xlabel("Training Epoch")
ax_mask.set_ylabel("Masked Nodes (%)")
ax_mask.set_ylim(45, 100)
ax_mask.set_title("(d) Realized Node Sensor Sparsity Schedule")
ax_mask.grid(True, alpha=0.25)

fig.suptitle("L-Town PI-GNN Training Curves (3-Seed Mean ± 1 SD, Days 256–310 Val)", fontweight="bold", y=0.995)
fig.tight_layout()
fig1_path = PLOT_DIR / "fig1_training_curves.png"
fig.savefig(fig1_path, dpi=300)
plt.show()
print(f"Saved {fig1_path}")


# %%
# ==============================================================================
# FIGURE 2: Full 5-Minute Held-Out Test Benchmark (Days 311–365)
# ==============================================================================
summary_path = RUN_DIR / "benchmark_summary.json"
with open(summary_path) as f:
    bench = json.load(f)

fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.3))
test_specs = [
    ("head_rmse_m", 1.0, "Head / Pressure RMSE (m)", "(a) Nodal Head & Junction Pressure"),
    ("flow_rmse_m3s", 1e3, "Pipe Flow RMSE (L/s)", "(b) Forward Pipe Volumetric Flow"),
    ("demand_rmse_m3s", 1e3, "Nodal Demand RMSE (L/s)", "(c) Junction Water Demand"),
]

x = np.arange(len(MODELS))
for ax, (key, scale, ylabel, title) in zip(axes, test_specs):
    means = [bench[m]["mean"][key] * scale for m in MODELS]
    stds = [bench[m]["std"][key] * scale for m in MODELS]
    colors = [STYLES[m]["color"] for m in MODELS]

    ax.bar(
        x, means, yerr=stds, capsize=5, width=0.56,
        color=colors, alpha=0.82, edgecolor="black", linewidth=0.8,
        error_kw={"elinewidth": 1.3, "capthick": 1.3},
    )

    for idx, m in enumerate(MODELS):
        seed_vals = [r["test_metrics"][key] * scale for r in bench[m]["per_seed"]]
        jitter = np.linspace(-0.10, 0.10, len(seed_vals))
        ax.scatter(
            np.full(len(seed_vals), idx) + jitter, seed_vals,
            color="black", s=24, zorder=4, alpha=0.85,
            label="Individual Seeds" if (idx == 0 and key == "head_rmse_m") else None,
        )

    top_pad = max(means) * 0.04
    for idx, (mu, sd) in enumerate(zip(means, stds)):
        ax.text(
            idx, mu + sd + top_pad, f"{mu:.3f}\n±{sd:.3f}",
            ha="center", va="bottom", fontsize=8.5, fontweight="bold",
        )

    ax.set_ylim(0, max(mu + sd for mu, sd in zip(means, stds)) * 1.24)
    ax.set_xticks(x)
    ax.set_xticklabels([STYLES[m]["short"] for m in MODELS], rotation=12)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(axis="y", alpha=0.25)

axes[0].legend(loc="upper right", frameon=True)
fig.suptitle("Held-Out Test Benchmark at Native 5-Min Resolution (Days 311–365, 15,840 Snapshots)", fontweight="bold", y=1.01)
fig.tight_layout()
fig2_path = PLOT_DIR / "fig2_test_benchmark.png"
fig.savefig(fig2_path, dpi=300, bbox_inches="tight")
plt.show()
print(f"Saved {fig2_path}")