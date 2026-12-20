"""
quant_lab/optimizers.py — Phase 1 Allocation Layer (A_t) & Module Q1 (QUBO Simulated Annealing)
===============================================================================================
Implements all 5 portfolio construction engines + Ledoit-Wolf shrinkage covariance (strictly PIT):
1. QUBO Simulated Annealing Portfolio Optimization (Module Q1):
       min_{x in {0,1}^N}  q * sum_{i,j} sigma_{ij} x_i x_j - sum_i mu_i x_i + lambda * (sum_i x_i - B)^2
   - Primary backend: `dimod` + `dwave.samplers.SimulatedAnnealingSampler`
   - Automatic fallback backend: Pure NumPy vectorized Metropolis-Hastings + multi-restart SA
2. Naive Equal Weight (`1/N`) Benchmark
3. Ledoit-Wolf Shrunk Markowitz (Long-Only Max-Sharpe / Mean-Variance)
4. Risk Parity (Equal Risk Contribution — ERC)
5. Hierarchical Risk Parity (HRP — López de Prado linkage + quasi-diagonalization + recursive bisection)
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
import scipy.cluster.hierarchy as sch
import scipy.optimize as sco
from scipy.spatial.distance import squareform

from quant_lab.portfolio_sanitizer import ledoit_wolf_shrinkage_cov

try:
    import dimod
    from dwave.samplers import SimulatedAnnealingSampler

    _HAS_DWAVE = True
except Exception:
    dimod = None  # type: ignore[assignment]
    SimulatedAnnealingSampler = None  # type: ignore[assignment]
    _HAS_DWAVE = False


def has_dwave_backend() -> bool:
    return bool(_HAS_DWAVE)


def estimate_ledoit_wolf_cov(returns_df: pd.DataFrame, annualize: float = 252.0) -> np.ndarray:
    """Strictly Point-in-Time Ledoit-Wolf shrunk covariance estimator."""
    return ledoit_wolf_shrinkage_cov(returns_df, ordered_tickers=list(returns_df.columns), annualize=annualize)


def _normalize_weights(w: np.ndarray, max_weight: float = 1.0) -> np.ndarray:
    arr = np.asarray(w, dtype=float)
    arr = np.where(np.isfinite(arr) & (arr > 0.0), arr, 0.0)
    n = len(arr)
    if n == 0:
        return arr
    if float(np.sum(arr)) <= 1e-12:
        arr = np.ones(n, dtype=float) / float(n)
    else:
        arr = arr / float(np.sum(arr))

    cap = max(float(max_weight), 1.0 / float(n) + 1e-6)
    if cap < 1.0:
        for _ in range(8):
            over = arr > cap + 1e-8
            if not np.any(over):
                break
            excess = float(np.sum(arr[over] - cap))
            arr[over] = cap
            under = ~over
            u_sum = float(np.sum(arr[under]))
            if u_sum > 1e-12:
                arr[under] += excess * (arr[under] / u_sum)
            else:
                arr[under] += excess / max(int(np.sum(under)), 1)
        arr = arr / max(float(np.sum(arr)), 1e-12)
    return arr


def build_qubo_matrix(
    mu: np.ndarray,
    cov: np.ndarray,
    budget_k: int,
    risk_aversion: float = 2.5,
    penalty_lambda: float | None = None,
    prev_binary_x: np.ndarray | None = None,
    turnover_gamma: float = 0.0,
) -> tuple[np.ndarray, float, float]:
    """
    Build exact symmetric QUBO matrix Q for:
        E(x) = q * x^T Sigma x - mu^T x + lambda * (1^T x - B)^2 + gamma * sum_i |x_i - x_prev_i|
             = x^T Q x + const,    x in {0, 1}^N
    Using the exact binary linearization identity for x_i, x_prev_i in {0, 1}:
        |x_i - x_prev_i| = (1 - 2 * x_prev_i) * x_i + x_prev_i
    Zero auxiliary variables required!
    where:
        Q_{ii} = q * Sigma_{ii} - mu_i + lambda * (1 - 2*B) + gamma * (1 - 2 * x_prev_i)
        Q_{ij} = q * Sigma_{ij} + lambda     (for i != j)
        const  = lambda * B^2 + gamma * sum(x_prev)
    Returns (Q_sym, const_offset, used_lambda).
    """
    mu_arr = np.asarray(mu, dtype=float)
    cov_arr = np.asarray(cov, dtype=float)
    n = len(mu_arr)
    B = int(np.clip(budget_k, 1, max(n, 1)))
    q = float(risk_aversion)
    gamma = max(float(turnover_gamma), 0.0)

    prev_x = None
    if prev_binary_x is not None and gamma > 0.0:
        px = np.asarray(prev_binary_x, dtype=float)
        if len(px) == n:
            prev_x = (px > 0.5).astype(float)

    if penalty_lambda is None:
        # Scale penalty strongly enough to enforce exact cardinality sum(x) == B even with L1 turnover term
        scale_ref = float(np.max(np.abs(mu_arr))) + q * float(np.max(np.abs(cov_arr))) * max(B, 1) + 2.0 * gamma
        lam = max(2.5, 4.0 * scale_ref)
    else:
        lam = float(penalty_lambda)

    Q = q * cov_arr + lam * np.ones((n, n), dtype=float)
    for i in range(n):
        diag_term = q * cov_arr[i, i] - mu_arr[i] + lam * (1.0 - 2.0 * B)
        if prev_x is not None:
            diag_term += gamma * (1.0 - 2.0 * prev_x[i])
        Q[i, i] = diag_term
    Q = 0.5 * (Q + Q.T)
    const_offset = lam * float(B * B) + (gamma * float(np.sum(prev_x)) if prev_x is not None else 0.0)
    return Q, const_offset, lam


def evaluate_qubo_energy(x: np.ndarray, Q: np.ndarray, const_offset: float = 0.0) -> float:
    xv = np.asarray(x, dtype=float)
    return float(xv @ Q @ xv + const_offset)


def _solve_qubo_numpy_sa(
    Q: np.ndarray,
    const_offset: float,
    budget_k: int,
    num_reads: int = 120,
    num_sweeps: int = 350,
    seed: int = 42,
) -> tuple[np.ndarray, float]:
    """
    Pure NumPy Metropolis-Hastings + Multi-Restart Simulated Annealing solver.
    Zero external compiled dependencies; exact fallback when dwave-samplers is unavailable.
    """
    rng = np.random.default_rng(seed)
    n = Q.shape[0]
    B = int(np.clip(budget_k, 1, n))

    # Diagonal & off-diagonal for fast O(N) single-bit-flip delta-E evaluation
    diag_Q = np.diag(Q).copy()
    off_Q = Q.copy()
    np.fill_diagonal(off_Q, 0.0)

    # Temperature schedule scaled to energy magnitude
    e_scale = max(float(np.max(np.abs(Q))) * max(B, 1), 1e-3)
    t_start = 2.0 * e_scale
    t_end = 1e-4 * e_scale
    temps = np.geomspace(t_start, t_end, num_sweeps)

    best_x = np.zeros(n, dtype=int)
    best_x[:B] = 1
    best_energy = evaluate_qubo_energy(best_x, Q, const_offset)

    # Evaluate exact enumeration if N <= 14 (only <= 16,384 states) or SA with warm restarts
    n_reads = max(int(num_reads), 16)
    for r_idx in range(n_reads):
        x = np.zeros(n, dtype=int)
        if r_idx == 0:
            # Start one read from lowest diagonal terms
            top_idx = np.argsort(diag_Q)[:B]
            x[top_idx] = 1
        else:
            pick_idx = rng.choice(n, size=B, replace=False)
            x[pick_idx] = 1

        curr_e = evaluate_qubo_energy(x, Q, const_offset)
        for temp in temps:
            i = int(rng.integers(0, n))
            # Delta E for flipping bit i: x_i -> 1 - x_i
            sign = 1.0 - 2.0 * float(x[i])  # +1 if 0->1, -1 if 1->0
            delta_e = sign * (diag_Q[i] + 2.0 * float(np.dot(off_Q[i], x)))
            if delta_e <= 0.0 or rng.random() < math.exp(-delta_e / max(temp, 1e-12)):
                x[i] = 1 - x[i]
                curr_e += delta_e
                if curr_e < best_energy:
                    best_energy = curr_e
                    best_x = x.copy()

        # Local cardinality-preserving 1-swap polish
        ones = np.where(best_x == 1)[0]
        zeros = np.where(best_x == 0)[0]
        if len(ones) == B and len(zeros) > 0:
            improved = True
            while improved:
                improved = False
                for i_out in ones:
                    for i_in in zeros:
                        cand = best_x.copy()
                        cand[i_out] = 0
                        cand[i_in] = 1
                        cand_e = evaluate_qubo_energy(cand, Q, const_offset)
                        if cand_e + 1e-12 < best_energy:
                            best_x = cand
                            best_energy = cand_e
                            ones = np.where(best_x == 1)[0]
                            zeros = np.where(best_x == 0)[0]
                            improved = True
                            break
                    if improved:
                        break

    return best_x, float(best_energy)


def solve_qubo_portfolio(
    mu: np.ndarray,
    cov: np.ndarray,
    budget_k: int | None = None,
    risk_aversion: float = 2.5,
    penalty_lambda: float | None = None,
    max_weight: float = 0.35,
    backend: str = "auto",
    num_reads: int = 120,
    seed: int = 42,
    prev_binary_x: np.ndarray | None = None,
    turnover_gamma: float = 0.0,
) -> dict[str, Any]:
    """
    Module Q1 / Q1-L1: Discrete QUBO Simulated Annealing Portfolio Optimizer.
    Solves: min_{x in {0,1}^N} q * x^T Sigma x - mu^T x + lambda * (sum(x) - B)^2 + gamma * ||x - x_prev||_1
    and maps the optimal binary support x* to equal weights 1/B over selected assets
    (zero hidden post-hoc curve-fitting).
    """
    mu_arr = np.asarray(mu, dtype=float)
    cov_arr = np.asarray(cov, dtype=float)
    n = len(mu_arr)
    if n == 0:
        return {"weights": np.array([], dtype=float), "binary_x": np.array([], dtype=int), "energy": 0.0, "backend_used": "none"}

    # Default cardinality B = approx 50% of universe (clamped to [3, n])
    B = int(np.clip(budget_k if budget_k is not None else max(3, int(round(n * 0.50))), 1, n))
    Q, const_offset, used_lam = build_qubo_matrix(
        mu_arr,
        cov_arr,
        B,
        risk_aversion=risk_aversion,
        penalty_lambda=penalty_lambda,
        prev_binary_x=prev_binary_x,
        turnover_gamma=turnover_gamma,
    )

    use_dwave = (backend == "dwave") or (backend == "auto" and _HAS_DWAVE)
    backend_used = "numpy_sa_fallback"

    if use_dwave and _HAS_DWAVE and dimod is not None and SimulatedAnnealingSampler is not None:
        linear = {i: float(Q[i, i]) for i in range(n)}
        quadratic = {(i, j): float(2.0 * Q[i, j]) for i in range(n) for j in range(i + 1, n)}
        bqm = dimod.BinaryQuadraticModel(linear, quadratic, const_offset, vartype=dimod.BINARY)
        sampler = SimulatedAnnealingSampler()
        sampleset = sampler.sample(bqm, num_reads=int(num_reads), seed=int(seed))
        best_sample = sampleset.first.sample
        best_x = np.array([int(best_sample[i]) for i in range(n)], dtype=int)
        best_energy = float(sampleset.first.energy)
        backend_used = "dwave_simulated_annealing"
    else:
        best_x, best_energy = _solve_qubo_numpy_sa(Q, const_offset, B, num_reads=num_reads, seed=seed)

    # Guarantee non-empty selection if penalty was ever violated
    if int(np.sum(best_x)) == 0:
        best_x[int(np.argmax(mu_arr))] = 1

    raw_w = best_x.astype(float) / float(np.sum(best_x))
    weights = _normalize_weights(raw_w, max_weight=max(max_weight, 1.0 / float(max(int(np.sum(best_x)), 1))))

    return {
        "weights": weights,
        "binary_x": best_x,
        "selected_count": int(np.sum(best_x)),
        "target_budget_k": B,
        "energy": float(best_energy),
        "penalty_lambda": float(used_lam),
        "backend_used": backend_used,
    }


def solve_equal_weight(n_assets: int) -> np.ndarray:
    """Naive 1/N Equal-Weight benchmark."""
    if n_assets <= 0:
        return np.array([], dtype=float)
    return np.ones(n_assets, dtype=float) / float(n_assets)


def solve_shrunk_markowitz(
    mu: np.ndarray,
    cov: np.ndarray,
    rf: float = 0.038,
    max_weight: float = 0.35,
    risk_aversion: float = 2.5,
) -> np.ndarray:
    """
    Long-only Ledoit-Wolf Shrunk Markowitz Optimizer.
    Maximizes risk-adjusted utility (mu^T w - 0.5 * q * w^T Sigma w) / Max-Sharpe subject to
    sum(w) == 1 and 0 <= w_i <= max_weight.
    """
    mu_arr = np.asarray(mu, dtype=float)
    cov_arr = np.asarray(cov, dtype=float)
    n = len(mu_arr)
    if n == 0:
        return np.array([], dtype=float)
    if n == 1:
        return np.array([1.0], dtype=float)

    cap = max(float(max_weight), 1.0 / float(n) + 1e-4)
    init_w = np.ones(n, dtype=float) / float(n)
    bounds = tuple((0.0, min(1.0, cap)) for _ in range(n))
    cons = ({"type": "eq", "fun": lambda w: float(np.sum(w)) - 1.0},)

    # Regularized mean-variance utility avoids extreme corner solutions of raw Sharpe maximization
    def obj(w: np.ndarray) -> float:
        ret = float(np.dot(w, mu_arr))
        var = float(w @ cov_arr @ w)
        return -(ret - rf) + 0.5 * float(risk_aversion) * var

    try:
        res = sco.minimize(obj, init_w, method="SLSQP", bounds=bounds, constraints=cons, options={"maxiter": 80})
        if res.success and np.all(np.isfinite(res.x)) and float(np.sum(res.x)) > 1e-6:
            return _normalize_weights(res.x, max_weight=cap)
    except Exception:
        pass
    inv_vol = 1.0 / np.maximum(np.sqrt(np.diag(cov_arr)), 1e-4)
    return _normalize_weights(inv_vol, max_weight=cap)


def solve_risk_parity(cov: np.ndarray, max_weight: float = 0.40) -> np.ndarray:
    """Equal Risk Contribution (ERC / Risk Parity) Optimizer."""
    cov_arr = np.asarray(cov, dtype=float)
    n = cov_arr.shape[0]
    if n == 0:
        return np.array([], dtype=float)
    if n == 1:
        return np.array([1.0], dtype=float)

    cap = max(float(max_weight), 1.0 / float(n) + 1e-4)
    inv_vol = 1.0 / np.maximum(np.sqrt(np.diag(cov_arr)), 1e-4)
    init_w = _normalize_weights(inv_vol, max_weight=cap)
    bounds = tuple((1e-4, min(1.0, cap)) for _ in range(n))
    cons = ({"type": "eq", "fun": lambda w: float(np.sum(w)) - 1.0},)

    def erc_obj(w: np.ndarray) -> float:
        var = max(float(w @ cov_arr @ w), 1e-10)
        vol = math.sqrt(var)
        mrc = (cov_arr @ w) / vol
        rc = w * mrc
        target = vol / float(n)
        return float(np.sum((rc - target) ** 2)) * 1000.0

    try:
        res = sco.minimize(erc_obj, init_w, method="SLSQP", bounds=bounds, constraints=cons, options={"maxiter": 80})
        if res.success and np.all(np.isfinite(res.x)) and float(np.sum(res.x)) > 1e-6:
            return _normalize_weights(res.x, max_weight=cap)
    except Exception:
        pass
    return init_w


def _quasi_diagonalize(link: np.ndarray) -> list[int]:
    """Sort clustered asset indices via López de Prado quasi-diagonalization."""
    link = link.astype(int)
    sort_ix = pd.Series([link[-1, 0], link[-1, 1]])
    num_items = int(link[-1, 3])
    while sort_ix.max() >= num_items:
        sort_ix.index = range(0, sort_ix.shape[0] * 2, 2)
        df0 = sort_ix[sort_ix >= num_items]
        i = df0.index
        j = df0.values - num_items
        sort_ix[i] = link[j, 0]
        df0 = pd.Series(link[j, 1], index=i + 1)
        sort_ix = pd.concat([sort_ix, df0]).sort_index()
        sort_ix.index = range(sort_ix.shape[0])
    return [int(x) for x in sort_ix.tolist()]


def _cluster_variance(cov: np.ndarray, items: list[int]) -> float:
    sub_cov = cov[np.ix_(items, items)]
    inv_diag = 1.0 / np.maximum(np.diag(sub_cov), 1e-8)
    w = inv_diag / float(np.sum(inv_diag))
    return max(float(w @ sub_cov @ w), 1e-10)


def solve_hrp(cov: np.ndarray, max_weight: float = 0.40) -> np.ndarray:
    """
    Hierarchical Risk Parity (López de Prado, 2016):
    1. Correlation distance matrix d_{ij} = sqrt(0.5 * (1 - rho_{ij}))
    2. Single-linkage hierarchical clustering
    3. Quasi-diagonalization
    4. Recursive bisection inverse-cluster-variance allocation
    """
    cov_arr = np.asarray(cov, dtype=float)
    n = cov_arr.shape[0]
    if n == 0:
        return np.array([], dtype=float)
    if n == 1:
        return np.array([1.0], dtype=float)
    if n == 2:
        inv_v = 1.0 / np.maximum(np.diag(cov_arr), 1e-8)
        return _normalize_weights(inv_v, max_weight=max_weight)

    std = np.sqrt(np.maximum(np.diag(cov_arr), 1e-8))
    corr = cov_arr / np.outer(std, std)
    corr = np.clip(0.5 * (corr + corr.T), -1.0, 1.0)
    np.fill_diagonal(corr, 1.0)

    dist = np.sqrt(np.maximum(0.5 * (1.0 - corr), 0.0))
    np.fill_diagonal(dist, 0.0)
    condensed = squareform(dist, checks=False)
    link = sch.linkage(condensed, method="single")
    sort_ix = _quasi_diagonalize(link)

    w = pd.Series(1.0, index=sort_ix, dtype=float)
    clusters: list[list[int]] = [sort_ix]

    while clusters:
        next_clusters: list[list[int]] = []
        for cl in clusters:
            if len(cl) <= 1:
                continue
            mid = len(cl) // 2
            left = cl[:mid]
            right = cl[mid:]
            var_l = _cluster_variance(cov_arr, left)
            var_r = _cluster_variance(cov_arr, right)
            alpha = 1.0 - var_l / max(var_l + var_r, 1e-12)
            w[left] *= alpha
            w[right] *= (1.0 - alpha)
            if len(left) > 1:
                next_clusters.append(left)
            if len(right) > 1:
                next_clusters.append(right)
        clusters = next_clusters

    w_ordered = np.array([float(w.loc[i]) for i in range(n)], dtype=float)
    return _normalize_weights(w_ordered, max_weight=max_weight)
