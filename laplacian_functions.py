import numpy as np
import scipy.sparse as sp

def laplacian_1d(N, h=1.0, nspecies=1, D=None):
    L = sp.diags(
        diagonals=[np.ones(N - 1), -2.0 * np.ones(N), np.ones(N - 1)],
        offsets=[-1, 0, 1],
        format="csr"
    ) / h**2

    if nspecies == 1:
        return L

    if D is None:
        D = np.ones(nspecies)
    D = np.asarray(D)

    blocks = [D[i] * L for i in range(nspecies)]
    return sp.block_diag(blocks, format="csr")


def laplacian_nd(grid_shape, h=1.0, nspecies=1, D=None):
    dims = len(grid_shape)
    L = 0

    for k in range(dims):
        Lk = laplacian_1d(grid_shape[k], h)
        kron_terms = []

        for j in range(dims):
            if j == k:
                kron_terms.append(Lk)
            else:
                kron_terms.append(sp.eye(grid_shape[j], format="csr"))

        term = kron_terms[0]
        for A in kron_terms[1:]:
            term = sp.kron(term, A, format="csr")

        L += term

    if nspecies == 1:
        return L

    if D is None:
        D = np.ones(nspecies)
    D = np.asarray(D)

    blocks = [D[i] * L for i in range(nspecies)]
    return sp.block_diag(blocks, format="csr")


def laplacian_2d_dirichlet(nx, ny, h, nspecies=1, D=None):
    main = -4.0 * np.ones(nx * ny)
    offx = np.ones(nx * ny - 1)
    offy = np.ones(nx * ny - nx)

    for j in range(1, ny):
        offx[j * nx - 1] = 0.0

    L = sp.diags(
        [main, offx, offx, offy, offy],
        [0, -1, 1, -nx, nx],
        format="csr"
    ) / h**2

    if nspecies == 1:
        return L

    if D is None:
        D = np.ones(nspecies)
    D = np.asarray(D)

    blocks = [D[i] * L for i in range(nspecies)]
    return sp.block_diag(blocks, format="csr")


def laplacian_2d_neumann(nx, ny, h, nspecies=1, D=None):
    L = laplacian_2d_dirichlet(nx, ny, h).tolil()

    for i in range(nx):
        L[i, i] += 1.0 / h**2
        k = (ny - 1) * nx + i
        L[k, k] += 1.0 / h**2

    for j in range(ny):
        k = j * nx
        L[k, k] += 1.0 / h**2
        k = j * nx + (nx - 1)
        L[k, k] += 1.0 / h**2

    L = L.tocsr()

    if nspecies == 1:
        return L

    if D is None:
        D = np.ones(nspecies)
    D = np.asarray(D)

    blocks = [D[i] * L for i in range(nspecies)]
    return sp.block_diag(blocks, format="csr")


def global_reaction_operator(R_local, A):
    R_local = np.asarray(R_local)
    m = R_local.shape[0]
    N = A.shape[0] // m

    return sp.kron(R_local, sp.eye(N, format="csr"), format="csr")
