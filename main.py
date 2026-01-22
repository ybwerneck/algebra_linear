import os
from datetime import datetime

import numpy as np
import scipy.sparse as sp
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import math

from laplacian_functions import laplacian_1d, global_reaction_operator
from eigen_pipeline import run_eigen_pipeline


# ============================================================
# Output directory (timestamped)
# ============================================================

timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
output_dir = f"results_{timestamp}"
os.makedirs(output_dir, exist_ok=True)


# ============================================================
# Problem setup
# ============================================================

nspecies = 3
D = np.ones(nspecies)
h = 1.0

R_sym = np.array([
    [-1.0,  0.5,  0.2],
    [ 0.5, -1.0,  0.3],
    [ 0.2,  0.3, -0.8]
])

R_nonsym = np.array([
    [-0.5,  1.0,  0.0],
    [-1.0, -0.5,  1.0],
    [ 0.0, -1.0, -0.5]
])

cases = {
    "s1": 10,
    "s2": 25,
    "s3": 50,
    "s4": 100,
}


# ============================================================
# Run experiments
# ============================================================

all_results = []

for tag, n in cases.items():

    print("\n==============================")
    print(f"Case: {tag}, n = {n}")
    print("==============================")

    A_diff = laplacian_1d(n, h=h, nspecies=nspecies, D=D)
    res = run_eigen_pipeline(A_diff, label=f"Diffusion only (3 species), n={n}")
    all_results.append({"case": tag, "n": n, "model": "diffusion", "results": res})

    A_sym = A_diff + global_reaction_operator(R_sym, A_diff)
    res = run_eigen_pipeline(A_sym, label=f"Diffusion + reaction (symmetric), n={n}")
    all_results.append({"case": tag, "n": n, "model": "reaction_sym", "results": res})

    A_nonsym = A_diff + global_reaction_operator(R_nonsym, A_diff)
    res = run_eigen_pipeline(A_nonsym, label=f"Diffusion + reaction (non-symmetric), n={n}")
    all_results.append({"case": tag, "n": n, "model": "reaction_nonsym", "results": res})


# ============================================================
# Post-processing
# ============================================================

rows = []

for entry in all_results:

    base = {
        "case": entry["case"],
        "n": entry["n"],
        "model": entry["model"]
    }

    for method, data in entry["results"].items():

        if "lambda" in data:
            lam = data["lambda"]
            rows.append({
                **base,
                "method": method,
                "spectrum": "scalar",
                "Re(lambda)": np.real(lam),
                "Im(lambda)": np.imag(lam),
                "|lambda|": np.abs(lam),
                "residual": data.get("residual", None),
                "iterations": data["iterations"],
                "time": data["time"],
                "convergence": data.get("convergence", None)
            })
        else:
            rows.append({
                **base,
                "method": method,
                "spectrum": "pair",
                "Re(lambda_pos)": np.real(data["lambda_pos"]).tolist(),
                "Im(lambda_pos)": np.imag(data["lambda_pos"]).tolist(),
                "Re(lambda_neg)": np.real(data["lambda_neg"]).tolist(),
                "Im(lambda_neg)": np.imag(data["lambda_neg"]).tolist(),
                "residual_pos": data["residual_pos"].tolist(),
                "residual_neg": data["residual_neg"].tolist(),
                "Re(lambda_imag_dom)": np.real(data["lambda_imag_dom"]),
                "Im(lambda_imag_dom)": np.imag(data["lambda_imag_dom"]),
                "|lambda_imag_dom|": np.abs(data["lambda_imag_dom"]),
                "iterations": data["iterations"],
                "time": data["time"],
                "convergence": data.get("convergence", None)
            })

df = pd.DataFrame(rows)
df.to_csv(os.path.join(output_dir, "eigen_pipeline_results.csv"), index=False)


# ============================================================
# Iterative methods only
# ============================================================

df_iter = df[
    (df["method"].isin(["power", "inverse_power"])) &
    (df["spectrum"] == "scalar")
]


# ============================================================
# Dominant eigenvalue (real) vs problem size
# ============================================================

plt.figure(figsize=(7, 5))
for model in df_iter["model"].unique():
    for method in ["power", "inverse_power"]:
        subset = df_iter[(df_iter["model"] == model) & (df_iter["method"] == method)]
        plt.plot(subset["n"], subset["Re(lambda)"], marker="o", label=f"{model} ({method})")

plt.xlabel("Problem size n")
plt.ylabel("Re(lambda)")
plt.title("Dominant eigenvalue vs problem size")
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(output_dir, "dominant_eigenvalue_real_part.png"))
plt.close()


# ============================================================
# Dominant complex eigenvalue (non-symmetric case)
# ============================================================

df_nonsym = df[df["model"] == "reaction_nonsym"]

plt.figure(figsize=(7, 5))
plt.plot(df_nonsym["n"], df_nonsym["Re(lambda_imag_dom)"], marker="o", label="Re(lambda)")
plt.plot(df_nonsym["n"], df_nonsym["Im(lambda_imag_dom)"], marker="s", label="Im(lambda)")
plt.xlabel("Problem size n")
plt.ylabel("Eigenvalue")
plt.title("Dominant complex eigenvalue (non-symmetric)")
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(output_dir, "dominant_complex_eigenvalue_nonsym.png"))
plt.close()


# ============================================================
# Execution time vs problem size
# ============================================================

models = df["model"].unique()
methods = df["method"].unique()

fig, axes = plt.subplots(1, len(models), figsize=(6 * len(models), 5), sharey=True)
if len(models) == 1:
    axes = [axes]

for ax, model in zip(axes, models):
    for method in methods:
        subset = df[(df["model"] == model) & (df["method"] == method)]
        if not subset.empty:
            ax.plot(subset["n"], subset["time"], marker="o", label=method)
    ax.set_xlabel("Problem size n")
    ax.set_title(model)
    ax.set_yscale("log")

axes[0].set_ylabel("Time (s)")
axes[-1].legend(bbox_to_anchor=(1.05, 1), loc="upper left")
plt.tight_layout()
plt.savefig(os.path.join(output_dir, "execution_time_subplots.png"))
plt.close()


# ============================================================
# Iterations vs problem size
# ============================================================

fig, axes = plt.subplots(1, len(models), figsize=(6 * len(models), 5), sharey=True)
if len(models) == 1:
    axes = [axes]

for ax, model in zip(axes, models):
    for method in methods:
        subset = df[(df["model"] == model) & (df["method"] == method)]
        if not subset.empty:
            ax.plot(subset["n"], subset["iterations"], marker="o", label=method)
    ax.set_xlabel("Problem size n")
    ax.set_title(model)
    ax.set_yscale("log")

axes[0].set_ylabel("Iterations")
axes[-1].legend(bbox_to_anchor=(1.05, 1), loc="upper left")
plt.tight_layout()
plt.savefig(os.path.join(output_dir, "iterations_subplots.png"))
plt.close()


# ============================================================
# Residuals vs problem size
# ============================================================

fig, axes = plt.subplots(1, len(models), figsize=(6 * len(models), 5), sharey=True)
if len(models) == 1:
    axes = [axes]

for ax, model in zip(axes, models):
    for method in methods:
        subset = df[(df["model"] == model) & (df["method"] == method)]
        if not subset.empty:
            residual = subset.get("residual")
            if residual is not None:
                ax.plot(subset["n"], residual.fillna(np.nan), marker="o", label=method)
    ax.set_xlabel("Problem size n")
    ax.set_title(model)
    ax.set_yscale("log")

axes[0].set_ylabel("Residual")
axes[-1].legend(bbox_to_anchor=(1.05, 1), loc="upper left")
plt.tight_layout()
plt.savefig(os.path.join(output_dir, "residuals_subplots.png"))
plt.close()


# ============================================================
# Convergence histories
# ============================================================

iter_methods = df["method"].unique()
all_models = df["model"].unique()

cmap = cm.get_cmap("tab10", len(all_models))
model_colors = {model: cmap(i) for i, model in enumerate(all_models)}

ncols = min(3, len(iter_methods))
nrows = math.ceil(len(iter_methods) / ncols)

fig, axes = plt.subplots(nrows, ncols, figsize=(6 * ncols, 5 * nrows), sharey=True)
axes = axes.flatten()

for ax, method in zip(axes, iter_methods):
    subset_method = df[df["method"] == method]
    for model in all_models:
        subset_model = subset_method[subset_method["model"] == model]
        for _, row in subset_model.iterrows():
            conv = row.get("convergence")
            if conv is not None:
                ax.plot(
                    range(1, len(conv) + 1),
                    conv,
                    color=model_colors[model],
                    label=model
                )
    ax.set_yscale("log")
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Residual")
    ax.set_title(f"Convergence ({method})")
    ax.grid(True)

for ax in axes[len(iter_methods):]:
    ax.axis("off")

handles = [plt.Line2D([0], [0], color=model_colors[m], lw=2) for m in all_models]
fig.legend(handles, all_models, loc="lower center", ncol=len(all_models))

plt.tight_layout()
plt.savefig(os.path.join(output_dir, "convergence_histories_all_methods.png"), dpi=300)
plt.close()
