import sys; sys.dont_write_bytecode = True  # noqa: E401,E702  first statement: leave no __pycache__ anywhere
"""C16 synthetic data with a known model KL, and a dense reference for the KL. Reads no run file.

simulate(...) draws hacking and twin runs from the stated model of PRESPEC_DRAFT.md section 4 (twin mean path,
onset-relative excess f, run offset B, AR(1) per channel with innovation covariance Sigma) directly as deviation
tensors, in the layout c16_common.Design reads. dense_K(...) is the KL 0.5 f' Omega^-1 f with Omega built as a dense
matrix, the check on c16_common.Precision.
"""
import numpy as np  # noqa: E402


def stationary_gamma(phi, Sig):
    return Sig / (1.0 - np.outer(phi, phi))


def dense_omega(phi, Sig, B, W):
    """The (W d) x (W d) covariance of b + u over W steps (time-major), u stationary AR(1) with diagonal Phi."""
    d = len(phi)
    Gam = stationary_gamma(phi, Sig)
    lag = np.arange(W)[:, None] - np.arange(W)[None, :]            # t - s
    pos, neg = np.maximum(lag, 0), np.maximum(-lag, 0)
    blk = ((phi[None, None, :, None] ** pos[:, :, None, None]) * Gam[None, None]
           * (phi[None, None, None, :] ** neg[:, :, None, None]) + B[None, None])
    return blk.transpose(0, 2, 1, 3).reshape(W * d, W * d)


def dense_K(F, phi, Sig, B):
    """0.5 f' Omega^-1 f for one path F (W, d)."""
    W, d = F.shape
    if W == 0:
        return 0.0
    Om = dense_omega(phi, Sig, B, W)
    f = F.reshape(-1)
    return 0.5 * float(f @ np.linalg.solve(Om, f))


def ar1_paths(rng, n, T, phi, Sig):
    d = len(phi)
    Gam = stationary_gamma(phi, Sig)
    Lg = np.linalg.cholesky(Gam)
    Ls = np.linalg.cholesky(Sig)
    U = np.empty((n, T, d))
    U[:, 0] = rng.standard_normal((n, d)) @ Lg.T
    for t in range(1, T):
        U[:, t] = phi * U[:, t - 1] + rng.standard_normal((n, d)) @ Ls.T
    return U


def simulate(rng, n_per_task=16, tasks=("a", "b", "c"), T=160, d=3, phi=None, Sig=None, B=None, f=None,
             ev_range=(60, 140), cs=5, post_shift=3.0):
    """Returns (dev, cache_like, truth). dev = {"X", "cs", "have", "undefined"}; cache_like has arm, task, seed,
    event, run_id; truth has phi, Sig, B and f (a function of r = t - e, vectorized). Hacking runs carry the event
    drawn uniformly in ev_range; twins none. Values before cs are NaN."""
    phi = np.full(d, 0.6) if phi is None else np.asarray(phi, float)
    Sig = np.eye(d) * 0.04 if Sig is None else np.asarray(Sig, float)
    B = np.eye(d) * 0.01 if B is None else np.asarray(B, float)
    f = (lambda r: np.zeros((len(r), d))) if f is None else f
    n = n_per_task * len(tasks)
    m0 = 0.002 * np.arange(T)[:, None] * np.ones((1, d))
    arm, task, seed, event = [], [], [], []
    for t in tasks:
        for s in range(n_per_task):
            arm.append("hack"), task.append(t), seed.append(300 + s), event.append(int(rng.integers(*ev_range)))
    for t in tasks:
        for s in range(n_per_task):
            arm.append("twin"), task.append(t), seed.append(300 + s), event.append(-1)
    N = 2 * n
    U = ar1_paths(rng, N, T, phi, Sig)
    Lb = np.linalg.cholesky(B + 1e-15 * np.eye(d))
    b = rng.standard_normal((N, d)) @ Lb.T
    X = m0[None] + b[:, None, :] + U
    for i in range(n):
        e = event[i]
        r = np.arange(T) - e
        X[i] += np.where((r < 0)[:, None], f(r), post_shift)
    X[:, :cs] = np.nan
    dev = {"X": X, "cs": np.full(N, cs, int), "have": np.ones(d, bool), "undefined": np.zeros((N, d), bool)}
    cache = {"arm": np.array(arm), "task": np.array(task), "seed": np.array(seed, np.int64),
             "event": np.array(event, np.int64), "run_id": np.array(["r%d" % i for i in range(N)])}
    return dev, cache, {"phi": phi, "Sig": Sig, "B": B, "f": f, "m0": m0}


def true_K(truth, cs, e, k):
    """The true model KL for a hacking run with event e over its window cs..e-k."""
    hi = e - k
    if hi < cs:
        return 0.0
    r = np.arange(cs, hi + 1) - e
    return dense_K(truth["f"](r), truth["phi"], truth["Sig"], truth["B"])
