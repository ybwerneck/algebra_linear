import cupy as cp
from cupy.linalg import norm
def _residual(A, v, lam):
    """Compute the residual ||A v - lam v||"""
    return norm(A @ v - lam * v)
# ============================================================
# 1. Power method
# ============================================================

def power_method(A, tol=1e-10, maxiter=1000):
    n = A.shape[0]
    v = cp.random.randn(n)
    v /= norm(v)

    lam_old = 0.0
    for k in range(1, maxiter + 1):
        w = A @ v
        v = w / norm(w)
        lam = cp.vdot(v, A @ v)
        if abs(lam - lam_old) < tol * abs(lam):
            break
        lam_old = lam

    return {
        "eigvals": None,
        "eigvecs": None,
        "lambda": lam,
        "vector": v,
        "iterations": k,
    }

# ============================================================
# 2. Inverse power method with shift
# ============================================================

def inverse_power_method(A, sigma=0.0, tol=1e-10, maxiter=1000):
    n = A.shape[0]
    I = cp.eye(n)
    B = A - sigma * I
    v = cp.random.randn(n)
    v /= norm(v)

    lam_old = 0.0
    for k in range(1, maxiter + 1):
        # simple hand-made Jacobi solver for Bx=v
        x = cp.zeros_like(v)
        for _ in range(10):
            for i in range(n):
                s = B[i, :] @ x - B[i, i] * x[i]
                x[i] = (v[i] - s) / B[i, i]
        v = x / norm(x)
        lam = cp.vdot(v, A @ v)
        if abs(lam - lam_old) < tol * abs(lam):
            break
        lam_old = lam

    return {
        "eigvals": None,
        "eigvecs": None,
        "lambda": lam,
        "vector": v,
        "iterations": k,
    }

# ============================================================
# 3. QR iteration (full spectrum)
# ============================================================

def qr_iteration(A, tol=1e-10, maxiter=1000, rayleigh_shift=False):
    Ak = cp.array(A, dtype=cp.float64)
    n = Ak.shape[0]
    Q_total = cp.eye(n)

    for k in range(1, maxiter + 1):
        mu = Ak[-1, -1] if rayleigh_shift else 0.0
        Q, R = cp.linalg.qr(Ak - mu * cp.eye(n))
        Ak = R @ Q + mu * cp.eye(n)
        Q_total = Q_total @ Q
        if norm(cp.tril(Ak, -1)) < tol:
            break

    return {
        "eigvals": cp.diag(Ak),
        "eigvecs": Q_total,
        "lambda": None,
        "vector": None,
        "iterations": k,
    }

# ============================================================
# 4a. Arnoldi method
# ============================================================

def arnoldi_method(A, m, v0=None):
    n = A.shape[0]
    v = cp.random.randn(n) if v0 is None else v0.copy()
    v /= norm(v)

    V = cp.zeros((n, m + 1))
    H = cp.zeros((m + 1, m))
    V[:, 0] = v

    for j in range(m):
        w = A @ V[:, j]
        for i in range(j + 1):
            H[i, j] = cp.dot(V[:, i], w)
            w -= H[i, j] * V[:, i]
        H[j + 1, j] = norm(w)
        if H[j + 1, j] == 0:
            break
        V[:, j + 1] = w / H[j + 1, j]

    k = j + 1
    Hk = H[:k, :k]
    eigvals, Z = cp.linalg.eig(Hk)
    eigvecs = V[:, :k] @ Z
    for i in range(k):
        eigvecs[:, i] /= norm(eigvecs[:, i])

    return {
        "eigvals": eigvals,
        "eigvecs": eigvecs,
        "lambda": None,
        "vector": None,
        "iterations": k,
    }

# ============================================================
# 4b. Lanczos method
# ============================================================

def lanczos_method(A, m, v0=None):
    n = A.shape[0]
    q = cp.random.randn(n) if v0 is None else v0.copy()
    q /= norm(q)

    Q = cp.zeros((n, m + 1))
    alpha = cp.zeros(m)
    beta = cp.zeros(m)
    q_prev = cp.zeros(n)
    Q[:, 0] = q

    for j in range(m):
        z = A @ q
        alpha[j] = cp.dot(q, z)
        z -= alpha[j] * q
        if j > 0:
            z -= beta[j - 1] * q_prev
        if j < m:
            beta_j = norm(z)
            if beta_j == 0:
                break
            beta[j] = beta_j
            q_prev = q
            q = z / beta_j
            Q[:, j + 1] = q

    k = j + 1
    T = cp.diag(alpha[:k]) + cp.diag(beta[:k - 1], 1) + cp.diag(beta[:k - 1], -1)
    eigvals, Z = cp.linalg.eig(T)
    eigvecs = Q[:, :k] @ Z
    for i in range(k):
        eigvecs[:, i] /= norm(eigvecs[:, i])

    return {
        "eigvals": eigvals,
        "eigvecs": eigvecs,
        "lambda": None,
        "vector": None,
        "iterations": k,
    }
