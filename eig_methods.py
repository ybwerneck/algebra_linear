import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from numpy.linalg import norm

def _residual(A, v, lam):
    """Compute the residual ||A v - lam v||"""
    return norm(A @ v - lam * v)
def _ensure_vector(v):
    return np.asarray(v, dtype=float).reshape(-1)

def _real_if_close(vals, tol=1e-12):
    return vals
# ============================================================
# Power method
# ============================================================
def power_method(A, tol=1e-5, maxiter=1000):
    n = A.shape[0]
    v = np.random.randn(n)
    v /= norm(v)

    conv_hist = []

    for k in range(1, maxiter + 1):
        w = A @ v
        v = w / norm(w)
        lam = np.dot(v, A @ v)
        r = _residual(A, v, lam)
        conv_hist.append(r)

        if r < tol:
            break

    return {
        "lambda": lam,
        "vector": v,
        "iterations": k,
        "convergence": conv_hist
    }

# ============================================================
# Inverse power method
# ============================================================

def inverse_power_method(A, sigma=0.0, tol=1e-5, maxiter=1000):
    n = A.shape[0]
    I = sp.eye(n, format='csr')
    B = A - sigma * I

    v = np.random.randn(n)
    v /= norm(v)
    conv_hist = []

    for k in range(1, maxiter + 1):
        w = spla.spsolve(B, v)
        v = w / norm(w)
        lam = np.dot(v, A @ v)
        r = _residual(A, v, lam)
        conv_hist.append(r)

        if r < tol:
            break

    return {
        "lambda": lam,
        "vector": v,
        "iterations": k,
        "convergence": conv_hist
    }

# ============================================================
# QR iteration
# ============================================================

def qr_iteration(A, tol=1e-5, maxiter=1000, rayleigh_shift=False):
    Ak = A.toarray() if sp.issparse(A) else np.array(A, dtype=float)
    n = Ak.shape[0]
    Q_total = np.eye(n)
    conv_hist = []

    for k in range(1, maxiter + 1):
        mu = Ak[-1, -1] if rayleigh_shift else 0.0
        Q, R = np.linalg.qr(Ak - mu * np.eye(n))
        Ak = R @ Q + mu * np.eye(n)
        Q_total = Q_total @ Q
        r = norm(np.tril(Ak, -1))   # residual: strictly lower-triangular part
        conv_hist.append(r)

        if r < tol:
            break

    return {
        "eigvals": np.diag(Ak),
        "eigvecs": Q_total,
        "iterations": k,
        "convergence": conv_hist
    }

# ============================================================
# Arnoldi method
# ============================================================

def arnoldi_method(A, m, v0=None):
    n = A.shape[0]
    v = np.random.randn(n) if v0 is None else v0.copy()
    v /= norm(v)

    V = np.zeros((n, m + 1))
    H = np.zeros((m + 1, m))
    V[:, 0] = v
    conv_hist = []

    for j in range(m):
        w = A @ V[:, j]
        for i in range(j + 1):
            H[i, j] = np.dot(V[:, i], w)
            w -= H[i, j] * V[:, i]

        H[j + 1, j] = norm(w)
        if H[j + 1, j] == 0.0:
            break
        V[:, j + 1] = w / H[j + 1, j]

        Hk = H[:j+1, :j+1]
        eigvals, Z = np.linalg.eig(Hk)
        eigvecs_approx = V[:, :j+1] @ Z
        residuals = [norm(A @ eigvecs_approx[:, i] - eigvals[i] * eigvecs_approx[:, i]) 
                     for i in range(len(eigvals))]
        conv_hist.append(np.mean(residuals))

    k = j + 1
    Hk = H[:k, :k]
    eigvals, Z = np.linalg.eig(Hk)
    eigvecs = V[:, :k] @ Z
    for i in range(k):
        eigvecs[:, i] /= norm(eigvecs[:, i])

    return {
        "eigvals": eigvals,
        "eigvecs": eigvecs,
        "iterations": k,
        "convergence": conv_hist
    }

# ============================================================
# Lanczos method
# ============================================================

def lanczos_method(A, m, v0=None):
    n = A.shape[0]
    q = np.random.randn(n) if v0 is None else v0.copy()
    q /= norm(q)

    Q = np.zeros((n, m))
    alpha = np.zeros(m)
    beta = np.zeros(m - 1)
    q_prev = np.zeros(n)
    Q[:, 0] = q
    conv_hist = []

    for j in range(m):
        z = A @ q
        alpha[j] = np.dot(q, z)
        z -= alpha[j] * q
        if j > 0:
            z -= beta[j - 1] * q_prev

        if j < m - 1:
            beta_j = norm(z)
            if beta_j == 0.0:
                break
            beta[j] = beta_j
            q_prev = q
            q = z / beta_j
            Q[:, j + 1] = q

        k = j + 1
        T = np.diag(alpha[:k])
        if k > 1:
            T += np.diag(beta[:k - 1], 1) + np.diag(beta[:k - 1], -1)
        eigvals, Z = np.linalg.eig(T)
        eigvecs_approx = Q[:, :k] @ Z
        residuals = [norm(A @ eigvecs_approx[:, i] - eigvals[i] * eigvecs_approx[:, i]) 
                     for i in range(k)]
        conv_hist.append(np.mean(residuals))

    T = np.diag(alpha[:k])
    if k > 1:
        T += np.diag(beta[:k - 1], 1) + np.diag(beta[:k - 1], -1)
    eigvals, Z = np.linalg.eig(T)
    eigvecs = Q[:, :k] @ Z
    for i in range(k):
        eigvecs[:, i] /= norm(eigvecs[:, i])

    return {
        "eigvals": eigvals,
        "eigvecs": eigvecs,
        "iterations": k,
        "convergence": conv_hist
    }