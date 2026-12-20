"""
quant_lab/phase4_lab/quantum_lab.py — Phase 4 Task 4C: Zero-Dependency Q5 / QAOA / QAE Quantum Research Lab
===========================================================================================================
Pure NumPy/SciPy exact statevector quantum research simulator (N <= 10 qubits; ZERO `PennyLane` or
heavy quantum SDK bloat, with an optional `has_pennylane_runtime()` detection hook).
Strictly labeled as a Frontier Quantum Research Demonstration — production pricing & risk engines
continue running vectorized classical kernels.

Implements:
1. Module Q5 — Discrete Multi-Step Quantum Binomial Pricing & Keith Meyer Quantum Volatility:
       C_0^N = exp(-rT) * tr[ (otimes_{j=1}^N rho_j) * (S_N - K)_+ ]
       sigma = ln(1 + x_0 + sqrt(x_1^2 + x_2^2 + x_3^2))^(1/t)
   Side-by-side convergence verification against exact classical Black-Scholes pricing.
2. Small-Qubit QAOA Portfolio Optimization Demo (N <= 8 assets):
       |psi(gamma, beta)> = prod_{k=1}^p exp(-i*beta_k*H_M) * exp(-i*gamma_k*H_C) |+>^{otimes N}
   Exact 2^N statevector evolution compared against Exact Exhaustive Ground State & Classical SA.
3. Quantum Amplitude Estimation (QAE) Convergence Scaling Experiment:
   Empirical log-log error scaling comparison of Classical Monte Carlo O(1/sqrt(M)) vs.
   Ideal Canonical QAE O(1/M) across oracle query budgets M in [16 .. 1024].
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import scipy.optimize as sco
from scipy.stats import norm

from quant_lab.optimizers import build_qubo_matrix, evaluate_qubo_energy, solve_qubo_portfolio


def has_pennylane_runtime() -> bool:
    """Optional runtime detection hook for local `pennylane` (never required)."""
    try:
        import pennylane  # type: ignore[import-not-found]  # noqa: F401
        return True
    except Exception:
        return False


# ==============================================================================
# 1. MODULE Q5: Quantum Binomial Option Pricing & Keith Meyer Quantum Volatility
# ==============================================================================
def classical_bs_price(
    spot: float,
    strike: float,
    t_years: float,
    rf: float,
    sigma: float,
    is_call: bool = True,
    q_yield: float = 0.0,
) -> float:
    S, K = float(spot), float(strike)
    T = max(float(t_years), 1e-8)
    sig = max(float(sigma), 1e-6)
    d1 = (math.log(S / K) + (float(rf) - float(q_yield) + 0.5 * sig * sig) * T) / (sig * math.sqrt(T))
    d2 = d1 - sig * math.sqrt(T)
    if is_call:
        return float(S * math.exp(-q_yield * T) * norm.cdf(d1) - K * math.exp(-rf * T) * norm.cdf(d2))
    return float(K * math.exp(-rf * T) * norm.cdf(-d2) - S * math.exp(-q_yield * T) * norm.cdf(-d1))


def keith_meyer_quantum_volatility(
    x0: float,
    x1: float,
    x2: float,
    x3: float,
    t_years: float = 1.0,
) -> float:
    """
    Keith Meyer Quantum Volatility Formula:
        sigma = ln( (1 + x_0 + sqrt(x_1^2 + x_2^2 + x_3^2))^(1/t) )
              = (1 / t) * ln(1 + x_0 + sqrt(x_1^2 + x_2^2 + x_3^2))
    """
    t = float(t_years)
    if t <= 0.0:
        raise ValueError("Time horizon t_years must be strictly positive.")
    radius = math.sqrt(float(x1) ** 2 + float(x2) ** 2 + float(x3) ** 2)
    arg = 1.0 + float(x0) + radius
    if arg <= 1e-12:
        raise ValueError("Argument (1 + x0 + sqrt(x1^2 + x2^2 + x3^2)) must be > 0.")
    return float(math.log(arg) / t)


def quantum_binomial_option_price(
    spot: float,
    strike: float,
    t_years: float,
    rf: float,
    sigma: float,
    steps: int = 8,
    is_call: bool = True,
    q_yield: float = 0.0,
    coherence_alpha: float = 0.0,
) -> dict[str, Any]:
    """
    Exact discrete N-step Quantum Binomial Option Pricer:
        C_0^N = exp(-r*T) * tr[ (otimes_{j=1}^N rho_j) * Payoff(S_N, K) ]
    For N <= 10 qubits, explicitly forms the 2^N diagonal tensor density trace over single-step
    density matrices rho_j = [[p_u, alpha], [alpha*, 1 - p_u]] (enforcing physical PSD constraint
    |alpha|^2 <= p_u*(1 - p_u)). For N > 10, uses the exact analytical binomial trace reduction.
    """
    S, K = float(spot), float(strike)
    T = max(float(t_years), 1e-6)
    sig = max(float(sigma), 1e-4)
    N = int(max(steps, 1))
    dt = T / float(N)

    u = math.exp(sig * math.sqrt(dt))
    d = 1.0 / u
    disc_step = math.exp((float(rf) - float(q_yield)) * dt)
    p_u = (disc_step - d) / (u - d)
    if not (0.0 < p_u < 1.0):
        raise ValueError(f"Arbitrage-free CRR risk-neutral probability violated: p_u={p_u:.4f}")

    max_alpha = math.sqrt(p_u * (1.0 - p_u))
    alpha = float(np.clip(coherence_alpha, -max_alpha * 0.99, max_alpha * 0.99))
    rho_step = np.array([[p_u, alpha], [alpha, 1.0 - p_u]], dtype=np.complex128)
    trace_rho = float(np.real(np.trace(rho_step)))
    purity_rho = float(np.real(np.trace(rho_step @ rho_step)))

    if N <= 10:
        # Explicit 2^N tensor product trace over all computational basis paths |b_1 ... b_N>
        idx = np.arange(1 << N, dtype=np.int64)
        # Count number of up-moves (bit == 1) in each basis state
        bits = ((idx[:, None] >> np.arange(N, dtype=np.int64)) & 1).astype(np.int64)
        k_ups = np.sum(bits, axis=1)
        # Diagonal of otimes_{j=1}^N rho_j in computational basis
        rho_diag = (p_u ** k_ups) * ((1.0 - p_u) ** (N - k_ups))
        s_term = S * (u ** k_ups) * (d ** (N - k_ups))
        payoffs = np.maximum(s_term - K, 0.0) if is_call else np.maximum(K - s_term, 0.0)
        # tr(rho_total * diag(payoffs))
        q_price = float(math.exp(-float(rf) * T) * np.sum(rho_diag * payoffs))
        method_used = f"explicit_tensor_trace_2^{N}"
    else:
        # Exact binomial trace collapse for large N convergence curve
        ks = np.arange(N + 1, dtype=float)
        log_comb = np.array([math.lgamma(N + 1) - math.lgamma(int(k) + 1) - math.lgamma(N - int(k) + 1) for k in ks])
        probs = np.exp(log_comb + ks * math.log(p_u) + (N - ks) * math.log(1.0 - p_u))
        s_term = S * (u ** ks) * (d ** (N - ks))
        payoffs = np.maximum(s_term - K, 0.0) if is_call else np.maximum(K - s_term, 0.0)
        q_price = float(math.exp(-float(rf) * T) * np.sum(probs * payoffs))
        method_used = f"collapsed_binomial_trace_N={N}"

    bs_ref = classical_bs_price(S, K, T, rf, sig, is_call=is_call, q_yield=q_yield)
    return {
        "quantum_price": q_price,
        "bs_price": bs_ref,
        "abs_diff": abs(q_price - bs_ref),
        "rel_diff_pct": (abs(q_price - bs_ref) / max(bs_ref, 1e-6)) * 100.0,
        "steps": N,
        "p_up": float(p_u),
        "trace_rho_step": trace_rho,
        "purity_rho_step": purity_rho,
        "method": method_used,
    }


# ==============================================================================
# 2. SMALL-QUBIT QAOA PORTFOLIO OPTIMIZATION DEMO (N <= 8 ASSETS)
# ==============================================================================
def _apply_mixer_layer(state: np.ndarray, beta: float, n_qubits: int) -> np.ndarray:
    """
    Exact unitary mixer layer exp(-i * beta * sum_j X_j) = otimes_j (cos(beta)*I - i*sin(beta)*X)
    applied in O(N * 2^N) without ever constructing a dense 2^N x 2^N matrix!
    """
    c = math.cos(float(beta))
    s = -1j * math.sin(float(beta))
    psi = state.reshape((2,) * n_qubits)
    for q in range(n_qubits):
        # Swap qubit q between 0 and 1
        psi_0 = np.take(psi, 0, axis=q)
        psi_1 = np.take(psi, 1, axis=q)
        new_0 = c * psi_0 + s * psi_1
        new_1 = s * psi_0 + c * psi_1
        psi = np.stack([new_0, new_1], axis=q)
    return psi.reshape(-1)


def _qaoa_statevector(energies: np.ndarray, gammas: np.ndarray, betas: np.ndarray, n_qubits: int) -> np.ndarray:
    """Prepare exact QAOA state |psi(gamma, beta)> = prod_k exp(-i*beta_k*H_M) exp(-i*gamma_k*H_C) |+>^N."""
    dim = 1 << n_qubits
    psi = np.full(dim, 1.0 / math.sqrt(float(dim)), dtype=np.complex128)
    for g, b in zip(gammas, betas):
        psi = psi * np.exp(-1j * float(g) * energies)
        psi = _apply_mixer_layer(psi, float(b), n_qubits)
    return psi


def run_qaoa_portfolio_demo(
    mu: np.ndarray,
    cov: np.ndarray,
    budget_k: int,
    p_layers: int = 2,
    risk_aversion: float = 2.5,
    seed: int = 42,
) -> dict[str, Any]:
    """
    Exact statevector QAOA portfolio optimization research demo (N <= 8 qubits):
    Compares QAOA (depth p) directly against Exact Exhaustive Ground State and Classical SA.
    """
    mu_arr = np.asarray(mu, dtype=float)
    cov_arr = np.asarray(cov, dtype=float)
    n = len(mu_arr)
    if n < 2 or n > 8:
        raise ValueError(f"QAOA exact statevector demo requires 2 <= N <= 8 qubits, got N={n}.")

    Q, const_off, used_lam = build_qubo_matrix(mu_arr, cov_arr, budget_k=budget_k, risk_aversion=risk_aversion)

    # Exact diagonal cost Hamiltonian H_C over all 2^N basis states
    dim = 1 << n
    idx = np.arange(dim, dtype=np.int64)
    bits_mat = ((idx[:, None] >> np.arange(n - 1, -1, -1, dtype=np.int64)) & 1).astype(np.float64)
    energies = np.einsum("bi,ij,bj->b", bits_mat, Q, bits_mat) + const_off

    # Normalize energies inside phase gate for smooth optimizer landscape (preserves exact ground state!)
    e_min = float(np.min(energies))
    e_max = float(np.max(energies))
    e_span = max(e_max - e_min, 1e-8)
    energies_scaled = (energies - e_min) / e_span * math.pi

    exact_best_idx = int(np.argmin(energies))
    exact_best_x = bits_mat[exact_best_idx].astype(int)

    # Multi-start variational parameter optimization over (gammas, betas)
    rng = np.random.default_rng(seed)
    p = int(max(p_layers, 1))

    def _objective(params: np.ndarray) -> float:
        gammas = params[:p]
        betas = params[p:]
        psi = _qaoa_statevector(energies_scaled, gammas, betas, n)
        probs = np.real(np.abs(psi) ** 2)
        return float(np.dot(probs, energies))

    best_params = None
    best_exp_e = float("inf")
    init_grid = [
        np.concatenate([np.linspace(0.3, 1.1, p), np.linspace(0.7, 0.2, p)]),
        np.concatenate([np.linspace(0.6, 1.6, p), np.linspace(0.5, 0.15, p)]),
        rng.uniform(0.1, 2.0, size=2 * p),
        rng.uniform(0.1, 1.5, size=2 * p),
    ]
    for init_p in init_grid:
        opt = sco.minimize(_objective, init_p, method="COBYLA", options={"maxiter": 140})
        if float(opt.fun) < best_exp_e:
            best_exp_e = float(opt.fun)
            best_params = opt.x.copy()

    assert best_params is not None
    final_psi = _qaoa_statevector(energies_scaled, best_params[:p], best_params[p:], n)
    state_norm = float(np.real(np.vdot(final_psi, final_psi)))
    probs = np.real(np.abs(final_psi) ** 2)

    # Top measured feasible bitstring (and overall top measured bitstring)
    feasible_mask = np.sum(bits_mat, axis=1).astype(int) == int(budget_k)
    feas_indices = np.where(feasible_mask)[0]
    best_feas_qaoa_idx = int(feas_indices[int(np.argmax(probs[feas_indices]))]) if len(feas_indices) else int(np.argmax(probs))
    qaoa_best_e = float(energies[best_feas_qaoa_idx])
    qaoa_best_x = bits_mat[best_feas_qaoa_idx].astype(int)
    p_ground = float(probs[exact_best_idx])
    p_feasible_total = float(np.sum(probs[feasible_mask]))

    # Approximation ratio over feasible subspace [0, 1] (1.0 == exact ground state!)
    feas_energies = energies[feasible_mask]
    f_min = float(np.min(feas_energies))
    f_max = float(np.max(feas_energies))
    f_span = max(f_max - f_min, 1e-9)
    approx_ratio_measured = float(np.clip((f_max - qaoa_best_e) / f_span, 0.0, 1.0))
    # Expected energy approximation ratio across full Hilbert space
    approx_ratio_expected = float(np.clip((e_max - best_exp_e) / e_span, 0.0, 1.0))

    # Classical SA reference
    sa_res = solve_qubo_portfolio(mu_arr, cov_arr, budget_k=budget_k, risk_aversion=risk_aversion, penalty_lambda=used_lam, seed=seed)
    sa_energy = float(sa_res["energy"])

    top5_idx = np.argsort(probs)[::-1][:5]
    top5_states = [
        {
            "Bitstring": "".join(str(int(b)) for b in bits_mat[i]),
            "Probability (%)": round(float(probs[i]) * 100.0, 2),
            "Energy": round(float(energies[i]), 4),
            "Feasible": bool(int(np.sum(bits_mat[i])) == int(budget_k)),
        }
        for i in top5_idx
    ]

    return {
        "n_qubits": n,
        "p_layers": p,
        "state_norm": state_norm,
        "exact_ground_energy": round(e_min, 6),
        "exact_ground_bitstring": "".join(str(int(b)) for b in exact_best_x),
        "qaoa_expected_energy": round(best_exp_e, 6),
        "qaoa_best_feasible_energy": round(qaoa_best_e, 6),
        "qaoa_best_feasible_bitstring": "".join(str(int(b)) for b in qaoa_best_x),
        "classical_sa_energy": round(sa_energy, 6),
        "classical_sa_backend": sa_res["backend_used"],
        "ground_state_prob_pct": round(p_ground * 100.0, 2),
        "feasible_prob_pct": round(p_feasible_total * 100.0, 2),
        "approx_ratio_measured": round(approx_ratio_measured, 4),
        "approx_ratio_expected": round(approx_ratio_expected, 4),
        "top5_states": top5_states,
        "pennylane_installed": has_pennylane_runtime(),
    }


# ==============================================================================
# 3. QUANTUM AMPLITUDE ESTIMATION (QAE) VS CLASSICAL MONTE CARLO SCALING DEMO
# ==============================================================================
def run_qae_vs_mc_convergence_demo(
    spot: float = 100.0,
    strike: float = 105.0,
    t_years: float = 0.5,
    rf: float = 0.04,
    sigma: float = 0.25,
    query_budgets: tuple[int, ...] = (16, 32, 64, 128, 256, 512, 1024),
    n_trials: int = 80,
    seed: int = 42,
) -> dict[str, Any]:
    """
    Compare empirical European Call pricing convergence error vs. oracle query budget M:
    - Classical Monte Carlo: RMSE scales as O(1 / sqrt(M)) -> log-log slope ~ -0.50
    - Ideal Canonical QAE (Brassard et al.): |a_hat - a| <= 2*pi*sqrt(a(1-a))/M + pi^2/M^2
      Simulated via exact phase-estimation measurement distribution over Grover rotation theta_a = arcsin(sqrt(a)),
      giving quadratic speedup O(1 / M) -> log-log slope ~ -1.00.
    """
    S, K, T, r, sig = float(spot), float(strike), float(t_years), float(rf), float(sigma)
    exact_bs = classical_bs_price(S, K, T, r, sig, is_call=True)
    # Normalize payoff onto [0, 1] using 4-sigma upper payoff cap
    s_cap = S * math.exp((r - 0.5 * sig * sig) * T + 4.0 * sig * math.sqrt(T))
    payoff_cap = max(s_cap - K, exact_bs * 4.0, 1.0)
    a_true = float(np.clip(exact_bs / payoff_cap, 1e-4, 1.0 - 1e-4))
    theta_a = math.asin(math.sqrt(a_true))

    rng = np.random.default_rng(seed)
    rows: list[dict[str, Any]] = []
    mc_errs: list[float] = []
    qae_errs: list[float] = []

    drift = (r - 0.5 * sig * sig) * T
    vol_t = sig * math.sqrt(T)
    disc = math.exp(-r * T)

    for M in query_budgets:
        m_int = int(M)
        # 1. Classical Monte Carlo empirical RMSE over `n_trials` independent runs of M samples
        z = rng.normal(0.0, 1.0, size=(n_trials, m_int))
        s_t = S * np.exp(drift + vol_t * z)
        payoffs = disc * np.maximum(s_t - K, 0.0)
        mc_ests = np.mean(payoffs, axis=1)
        mc_rmse = float(np.sqrt(np.mean((mc_ests - exact_bs) ** 2)))

        # 2. Exact Canonical QAE phase-estimation distribution over M grid points y in {0..M-1}
        # QPE probability of measuring integer y given true phase phi = theta_a / pi:
        phi = theta_a / math.pi
        ys = np.arange(m_int, dtype=float)
        # Exact QPE interference amplitude |sin(pi * M * delta) / (M * sin(pi * delta))|^2
        delta1 = (ys / float(m_int)) - phi
        delta2 = (ys / float(m_int)) - (1.0 - phi)

        def _qpe_prob(delta: np.ndarray) -> np.ndarray:
            num = np.sin(math.pi * m_int * delta)
            den = m_int * np.sin(math.pi * delta)
            return np.where(np.abs(den) < 1e-12, 1.0, (num / den) ** 2)

        p_y = 0.5 * (_qpe_prob(delta1) + _qpe_prob(delta2))
        p_y = p_y / max(float(np.sum(p_y)), 1e-12)
        a_hats = np.sin(math.pi * ys / float(m_int)) ** 2
        qae_prices = a_hats * payoff_cap
        # Median / high-probability QAE error (expected absolute error around peak modes)
        # Brassard canonical QAE achieves >= 8/pi^2 (~81%) probability on nearest two grid modes:
        top2 = np.argsort(p_y)[::-1][:2]
        p_top2 = p_y[top2] / max(float(np.sum(p_y[top2])), 1e-12)
        qae_modal_err = float(np.sum(p_top2 * np.abs(qae_prices[top2] - exact_bs)))
        # Also compute exact theoretical Brassard worst-case upper bound for reference
        qae_bound = payoff_cap * (2.0 * math.pi * math.sqrt(a_true * (1.0 - a_true)) / float(m_int) + (math.pi ** 2) / float(m_int ** 2))

        mc_errs.append(max(mc_rmse, 1e-9))
        qae_errs.append(max(qae_modal_err, 1e-9))
        rows.append({
            "Oracle_Queries_M": m_int,
            "Classical_MC_RMSE ($)": round(mc_rmse, 5),
            "QAE_Modal_Error ($)": round(qae_modal_err, 5),
            "QAE_Theoretical_Bound ($)": round(qae_bound, 5),
            "Empirical_Error_Ratio (MC/QAE)": round(mc_rmse / max(qae_modal_err, 1e-9), 2),
        })

    log_m = np.log(np.asarray(query_budgets, dtype=float))
    mc_slope = float(np.polyfit(log_m, np.log(np.asarray(mc_errs)), 1)[0])
    qae_slope = float(np.polyfit(log_m, np.log(np.asarray(qae_errs)), 1)[0])

    return {
        "exact_bs_price": round(exact_bs, 6),
        "normalized_amplitude_a": round(a_true, 6),
        "mc_loglog_slope": round(mc_slope, 3),
        "qae_loglog_slope": round(qae_slope, 3),
        "convergence_rows": rows,
        "disclaimer": "Frontier Quantum Research Demo Only (Pure NumPy Exact Statevector). Production risk & pricing engines run vectorized classical kernels.",
    }
