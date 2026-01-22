import time
import numpy as np
from eig_methods import power_method, inverse_power_method, qr_iteration, arnoldi_method, lanczos_method

def dominant_imag_part(eigvals):
    idx = np.argmax(np.abs(eigvals))
    return np.imag(eigvals[idx])

import scipy.sparse as sp
import numpy as np

def is_symmetric(A, tol=1e-10):
    if sp.issparse(A):
        diff = A - A.T
        return sp.linalg.norm(diff, ord='fro') < tol
    else:
        return np.linalg.norm(A - A.T) < tol


import numpy as np

from numpy.linalg import norm


# ============================================================
# Utilities
# ============================================================

def _ensure_vector(v):
    return np.asarray(v, dtype=float).reshape(-1)




import time
import numpy as np

def run_eigen_pipeline(A, label, *, arnoldi_m=100, lanczos_m=100, sigma=0.0, k_extreme=2, n_repeat=100):

    print(f"\n=== {label} ===")
    print("Shape:", A.shape)

    results = {}

    # --------------------------------------------------------
    # Utility
    # --------------------------------------------------------
    def compute_residuals(A, eigvals, eigvecs):
        r = np.zeros(len(eigvals))
        for i in range(len(eigvals)):
            v = eigvecs[:, i]
            lam = eigvals[i]
            r[i] = np.linalg.norm(A @ v - lam * v)
        return r

    def time_average(func, *args, repeat=100, **kwargs):
        times = []
        out = None
        for _ in range(repeat):
            t0 = time.perf_counter()
            out = func(*args, **kwargs)
            t1 = time.perf_counter()
            times.append(t1 - t0)
        avg_time = np.mean(times)
        return out, avg_time

    # ========================================================
    # Power method
    # ========================================================
    out, avg_time = time_average(power_method, A)
    results["power"] = {
        "lambda": out["lambda"],
        "residual": np.linalg.norm(A @ out["vector"] - out["lambda"] * out["vector"]),
        "iterations": out["iterations"],
        "time": avg_time,
        "convergence": out["convergence"]
    }

    # ========================================================
    # Inverse power method
    # ========================================================
    out, avg_time = time_average(inverse_power_method, A, sigma=sigma)
    results["inverse_power"] = {
        "lambda": out["lambda"],
        "residual": np.linalg.norm(A @ out["vector"] - out["lambda"] * out["vector"]),
        "iterations": out["iterations"],
        "time": avg_time,
        "convergence": out["convergence"]
    }

    

    # ========================================================
    # QR iteration (full spectrum)
    # ========================================================
    A_dense = A
    for shift_tag, rayleigh_shift in [("qr_rayleigh", True), ("qr", False)]:
        out, avg_time = time_average(qr_iteration, A_dense, rayleigh_shift=rayleigh_shift)
        eigvals = out["eigvals"]
        eigvecs = out["eigvecs"]
        idx_imag = np.argmax(np.abs(np.imag(eigvals)))
        lambda_imag_dom = eigvals[idx_imag]
        idx = np.argsort(eigvals)
        eigvals = eigvals[idx]
        eigvecs = eigvecs[:, idx]
        lambda_neg = eigvals[:k_extreme]
        lambda_pos = eigvals[-k_extreme:]
        v_neg = eigvecs[:, :k_extreme]
        v_pos = eigvecs[:, -k_extreme:]
        results[shift_tag] = {
            "lambda_neg": lambda_neg,
            "lambda_pos": lambda_pos,
            "lambda_imag_dom": lambda_imag_dom,
            "residual_neg": compute_residuals(A_dense, lambda_neg, v_neg),
            "residual_pos": compute_residuals(A_dense, lambda_pos, v_pos),
            "iterations": out["iterations"],
            "time": avg_time,
            "convergence": out["convergence"]
        }

    # ========================================================
    # Krylov methods
    # ========================================================
    print(is_symmetric(A))
    if is_symmetric(A):
        out, avg_time = time_average(lanczos_method, A, m=lanczos_m)
        eigvals = out["eigvals"]
        eigvecs = out["eigvecs"]
        idx_imag = np.argmax(np.abs(np.imag(eigvals)))
        lambda_imag_dom = eigvals[idx_imag]
        idx = np.argsort(eigvals)
        eigvals = eigvals[idx]
        eigvecs = eigvecs[:, idx]
        lambda_neg = eigvals[:k_extreme]
        lambda_pos = eigvals[-k_extreme:]
        v_neg = eigvecs[:, :k_extreme]
        v_pos = eigvecs[:, -k_extreme:]
        results["Krylov"] = {
            "lambda_neg": lambda_neg,
            "lambda_pos": lambda_pos,
            "lambda_imag_dom": lambda_imag_dom,
            "residual_neg": compute_residuals(A, lambda_neg, v_neg),
            "residual_pos": compute_residuals(A, lambda_pos, v_pos),
            "iterations": out["iterations"],
            "time": avg_time,
            "convergence":out["convergence"]
        }
    else:
        out, avg_time = time_average(arnoldi_method, A, m=arnoldi_m)
        eigvals = out["eigvals"]
        eigvecs = out["eigvecs"]
        idx_imag = np.argmax(np.abs(np.imag(eigvals)))
        lambda_imag_dom = eigvals[idx_imag]
        idx = np.argsort(eigvals.real)
        eigvals = eigvals[idx]
        eigvecs = eigvecs[:, idx]
        lambda_neg = eigvals[:k_extreme]
        lambda_pos = eigvals[-k_extreme:]
        v_neg = eigvecs[:, :k_extreme]
        v_pos = eigvecs[:, -k_extreme:]
        results["Krylov"] = {
            "lambda_neg": lambda_neg,
            "lambda_pos": lambda_pos,
            "lambda_imag_dom": lambda_imag_dom,
            "residual_neg": compute_residuals(A, lambda_neg, v_neg),
            "residual_pos": compute_residuals(A, lambda_pos, v_pos),
            "iterations": out["iterations"],
            "time": avg_time,
            "convergence": out["convergence"]
        }

    return results
