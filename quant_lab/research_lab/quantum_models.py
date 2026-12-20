"""
quant_lab/research_lab/quantum_models.py — Phase 3 Modules Q2 (QHO), Q3 (DTQW), Q4 (QPL / SEQF)
===============================================================================================
Pure NumPy/SciPy (ZERO PennyLane / heavy quantum framework dependencies) strictly causal implementations:
1. Module Q2 — Quantum Harmonic Oscillator (QHO Fat-Tail Excitation -> R_t):
   Projects empirical return amplitude psi(z) = sqrt(p(z)) onto normalized Hermite eigenstates
   phi_n(z; alpha=1/sqrt(2)) so a pure Gaussian sits 100% in ground state P_0 = 1.0 and fat tails /
   skewness / multimodality excite higher states n >= 1 (E_exc = 1 - P_0).
2. Module Q3 — Discrete-Time Quantum Walk with Decoherence (DTQW -> T_t / R_t):
   Exact unitary coin operator U_{theta,zeta} (U^dagger U = I), decoherence walk variance simulator,
   and strictly causal rolling anomalous-diffusion decoherence estimator p_hat_t in [0, 1].
3. Module Q4 — Quantum Price Levels (QPL / SEQF -> S_t / T_t):
   0-indexed (n = 0, 1, 2, ...) Dasgupta cubic anharmonic oscillator equation cross-validated against
   direct harmonic-oscillator basis truncation matrix `np.linalg.eigvalsh`, mapped to dynamic support
   and resistance levels benchmarked head-to-head against ATR & Bollinger Bands.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
import scipy.optimize as sco
from scipy.special import eval_hermite, gammaln


# ==============================================================================
# MODULE Q2: Quantum Harmonic Oscillator (QHO Fat-Tail Excitation)
# ==============================================================================
def qho_hermite_eigenstate(n: int, x: np.ndarray, alpha: float = 1.0 / math.sqrt(2.0)) -> np.ndarray:
    """
    Normalized 1D Quantum Harmonic Oscillator eigenstate:
        phi_n(x) = (alpha / (sqrt(pi) * 2^n * n!))^(1/2) * H_n(alpha * x) * exp(-0.5 * alpha^2 * x^2)
    With alpha = 1/sqrt(2), phi_0(z) = (2*pi)^(-1/4) * exp(-z^2 / 4) == sqrt(Normal(0, 1)).
    """
    x_arr = np.asarray(x, dtype=float)
    log_norm = 0.5 * (math.log(alpha) - 0.5 * math.log(math.pi) - n * math.log(2.0) - float(gammaln(n + 1.0)))
    norm_const = math.exp(log_norm)
    ax = alpha * x_arr
    return norm_const * eval_hermite(n, ax) * np.exp(-0.5 * (ax ** 2))


def compute_qho_excitation_from_window(returns_window: np.ndarray, n_max: int = 6) -> dict[str, Any]:
    """
    Project a strictly causal window of standardized log returns onto QHO Hermite eigenstates n=0..n_max.
    Returns normalized state probabilities P_n (sum(P_n) == 1.0), excited-state energy ratio (1 - P_0),
    and mean quantum excitation number <n> = sum(n * P_n).
    """
    arr = np.asarray(returns_window, dtype=float)
    arr = arr[np.isfinite(arr)]
    if len(arr) < 25:
        probs = np.zeros(n_max + 1, dtype=float)
        probs[0] = 1.0
        return {"probs": probs, "ground_prob": 1.0, "excited_ratio": 0.0, "mean_energy": 0.0}

    mu = float(np.mean(arr))
    sd = float(np.std(arr, ddof=1))
    if sd <= 1e-10:
        probs = np.zeros(n_max + 1, dtype=float)
        probs[0] = 1.0
        return {"probs": probs, "ground_prob": 1.0, "excited_ratio": 0.0, "mean_energy": 0.0}

    z = np.clip((arr - mu) / sd, -6.0, 6.0)
    grid = np.linspace(-6.5, 6.5, 261)
    dx = float(grid[1] - grid[0])

    # Silverman Gaussian KDE for smooth empirical density p(z)
    bw = max(1.06 * (len(z) ** (-0.2)), 0.18)
    diff = (grid[:, None] - z[None, :]) / bw
    density = np.mean(np.exp(-0.5 * (diff ** 2)), axis=1) / (bw * math.sqrt(2.0 * math.pi))
    density = np.maximum(density, 0.0)
    area = float(np.trapezoid(density, grid)) if hasattr(np, "trapezoid") else float(np.trapz(density, grid))
    if area <= 1e-12:
        probs = np.zeros(n_max + 1, dtype=float)
        probs[0] = 1.0
        return {"probs": probs, "ground_prob": 1.0, "excited_ratio": 0.0, "mean_energy": 0.0}
    density /= area

    psi = np.sqrt(density)
    psi_norm = math.sqrt(max(float(np.sum(psi ** 2) * dx), 1e-12))
    psi /= psi_norm

    coeffs = np.zeros(n_max + 1, dtype=float)
    for n in range(n_max + 1):
        phi_n = qho_hermite_eigenstate(n, grid)
        coeffs[n] = float(np.sum(phi_n * psi) * dx)

    raw_p = coeffs ** 2
    tot_p = float(np.sum(raw_p))
    if tot_p <= 1e-12:
        probs = np.zeros(n_max + 1, dtype=float)
        probs[0] = 1.0
    else:
        probs = raw_p / tot_p

    ground_p = float(probs[0])
    excited_ratio = float(np.clip(1.0 - ground_p, 0.0, 1.0))
    mean_energy = float(np.sum(np.arange(n_max + 1, dtype=float) * probs))
    return {
        "probs": probs,
        "ground_prob": ground_p,
        "excited_ratio": excited_ratio,
        "mean_energy": mean_energy,
    }


def compute_rolling_qho_series(
    price_series: pd.Series,
    window: int = 126,
    n_max: int = 6,
    step: int = 1,
) -> pd.DataFrame:
    """
    Strictly causal rolling QHO fat-tail excitation series (row `t` uses ONLY returns <= `t`).
    For performance over multi-year daily series, `step=5` computes weekly snapshots and causally ffills.
    """
    p = pd.to_numeric(price_series, errors="coerce").sort_index().ffill()
    log_rets = np.log(p / p.shift(1)).replace([np.inf, -np.inf], np.nan).values
    n = len(p)

    exc = np.full(n, np.nan, dtype=float)
    energy = np.full(n, np.nan, dtype=float)
    gprob = np.full(n, np.nan, dtype=float)

    for i in range(window, n, max(step, 1)):
        win = log_rets[i - window + 1 : i + 1]
        res = compute_qho_excitation_from_window(win, n_max=n_max)
        exc[i] = res["excited_ratio"]
        energy[i] = res["mean_energy"]
        gprob[i] = res["ground_prob"]

    df = pd.DataFrame(
        {"qho_ground_prob": gprob, "qho_excited_ratio": exc, "qho_mean_energy": energy},
        index=p.index,
    ).ffill()

    # Causal rolling 252D percentile of QHO excitation -> R_t exposure cap
    exc_vals = df["qho_excited_ratio"].values
    exc_pct = np.full(n, np.nan, dtype=float)
    for i in range(n):
        if not math.isfinite(exc_vals[i]):
            continue
        lo = max(0, i - 251)
        w = exc_vals[lo : i + 1]
        w = w[np.isfinite(w)]
        if len(w) >= 20:
            exc_pct[i] = float(np.mean(w <= exc_vals[i]))
    df["qho_excited_pct"] = exc_pct
    df["q2_exposure_cap"] = np.where(
        df["qho_excited_pct"].fillna(0.5) >= 0.85,
        0.55,
        np.where(df["qho_excited_pct"].fillna(0.5) >= 0.70, 0.80, 1.00),
    )
    return df


# ==============================================================================
# MODULE Q3: Discrete-Time Quantum Walk with Decoherence (DTQW)
# ==============================================================================
def dtqw_coin_operator(theta: float = math.pi / 4.0, zeta: float = 0.0) -> np.ndarray:
    """
    Exact 2x2 unitary DTQW coin operator (SU(2)-conjugate phase form):
        U_{theta, zeta} = [[cos(theta),           exp(+i*zeta)*sin(theta)],
                           [exp(-i*zeta)*sin(theta), -cos(theta)         ]]
    Satisfies U^dagger @ U == I_2 to machine precision for all real (theta, zeta)
    and reduces identically to the Hadamard/rotation coin at zeta = 0.
    """
    c = math.cos(float(theta))
    s = math.sin(float(theta))
    ph_pos = complex(math.cos(float(zeta)), math.sin(float(zeta)))
    ph_neg = complex(math.cos(float(zeta)), -math.sin(float(zeta)))
    return np.array([[c, ph_pos * s], [ph_neg * s, -c]], dtype=np.complex128)


def simulate_dtqw_distribution(
    steps: int = 20,
    theta: float = math.pi / 4.0,
    zeta: float = 0.0,
    decoherence_p: float = 0.0,
    n_trajectories: int = 400,
    seed: int = 42,
) -> dict[str, Any]:
    """
    Simulate 1D Discrete-Time Quantum Walk with coin-phase decoherence rate `decoherence_p` in [0, 1]:
    - `decoherence_p = 0.0`: coherent quantum interference -> ballistic variance ~ O(t^2)
    - `decoherence_p = 1.0`: full phase decoherence -> classical diffusive random walk variance ~ O(t)
    """
    T = int(max(steps, 1))
    p_dec = float(np.clip(decoherence_p, 0.0, 1.0))
    U = dtqw_coin_operator(theta=theta, zeta=zeta)
    n_pos = 2 * T + 1
    center = T
    positions = np.arange(-T, T + 1, dtype=float)

    def _run_one_coherent(rng: np.random.Generator | None) -> np.ndarray:
        # State vector shape: (n_pos, 2) for (|L>, |R>) coin basis; symmetric initial state (|0> + i|1>)/sqrt(2)
        psi = np.zeros((n_pos, 2), dtype=np.complex128)
        psi[center, 0] = 1.0 / math.sqrt(2.0)
        psi[center, 1] = 1j / math.sqrt(2.0)

        for _ in range(T):
            # Apply unitary coin operator at every lattice site
            psi = psi @ U.T
            # Optional coin-phase decoherence: random relative phase flip collapses interference
            if rng is not None and p_dec > 0.0:
                if p_dec >= 1.0 - 1e-12:
                    # Exact classical random-phase dephasing at every occupied site
                    phases = np.exp(1j * rng.uniform(0.0, 2.0 * math.pi, size=(n_pos, 2)))
                    psi = psi * phases
                else:
                    mask = rng.random(n_pos) < p_dec
                    if np.any(mask):
                        phases = np.exp(1j * rng.uniform(0.0, 2.0 * math.pi, size=(int(np.sum(mask)), 2)))
                        psi[mask] *= phases
            # Conditional shift: coin 0 shifts left (-1), coin 1 shifts right (+1)
            nxt = np.zeros_like(psi)
            nxt[:-1, 0] = psi[1:, 0]
            nxt[1:, 1] = psi[:-1, 1]
            psi = nxt

        probs = np.real(np.abs(psi[:, 0]) ** 2 + np.abs(psi[:, 1]) ** 2)
        probs = probs / max(float(np.sum(probs)), 1e-12)
        return probs

    if p_dec <= 1e-12:
        prob_dist = _run_one_coherent(None)
    else:
        rng = np.random.default_rng(seed)
        acc = np.zeros(n_pos, dtype=float)
        trials = int(max(n_trajectories, 50))
        for _ in range(trials):
            acc += _run_one_coherent(rng)
        prob_dist = acc / float(trials)

    mean_x = float(np.sum(positions * prob_dist))
    var_x = float(np.sum(((positions - mean_x) ** 2) * prob_dist))
    return {
        "positions": positions,
        "probabilities": prob_dist,
        "mean": mean_x,
        "variance": var_x,
        "std": math.sqrt(max(var_x, 0.0)),
        "decoherence_p": p_dec,
    }


def compute_rolling_dtqw_decoherence(
    price_series: pd.Series,
    window: int = 126,
) -> pd.DataFrame:
    """
    Strictly causal rolling DTQW effective decoherence estimator `p_hat_t` in [0, 1]:
    Fits multi-lag log-variance scaling `log Var(r_tau) = alpha_D * log(tau) + c` over lags tau in
    {1, 2, 4, 8, 16} using ONLY prices <= t:
    - alpha_D -> 2.0 (ballistic single-direction trend) => p_hat_t -> 0.0 (coherent trend)
    - alpha_D -> 1.0 (classical diffusive random walk / chop) => p_hat_t -> 1.0 (decohered chop)
    """
    p = pd.to_numeric(price_series, errors="coerce").sort_index().ffill()
    log_p = np.log(p.replace(0.0, np.nan)).values
    n = len(p)

    lags = np.array([1, 2, 4, 8, 16], dtype=int)
    log_lags = np.log(lags.astype(float))
    x_centered = log_lags - np.mean(log_lags)
    x_denom = float(np.sum(x_centered ** 2))

    alpha_arr = np.full(n, np.nan, dtype=float)
    phat_arr = np.full(n, np.nan, dtype=float)

    for i in range(window, n):
        seg = log_p[i - window : i + 1]
        if not np.all(np.isfinite(seg)):
            continue
        log_vars = np.zeros(len(lags), dtype=float)
        ok = True
        for k, tau in enumerate(lags):
            diffs = seg[tau:] - seg[:-tau]
            v = float(np.var(diffs, ddof=1))
            if v <= 1e-14:
                ok = False
                break
            log_vars[k] = math.log(v)
        if not ok:
            continue
        slope = float(np.sum(x_centered * (log_vars - np.mean(log_vars))) / x_denom)
        alpha_d = float(np.clip(slope, 0.4, 2.0))
        alpha_arr[i] = alpha_d
        phat_arr[i] = float(np.clip(2.0 - alpha_d, 0.0, 1.0))

    df = pd.DataFrame(
        {"dtqw_diffusion_exp": alpha_arr, "dtqw_decoherence_p": phat_arr},
        index=p.index,
    )
    # Causal timing/regime scalar: coherent trend (low p_hat) + positive drift -> 1.0; choppy high p_hat -> trim
    ret_63 = p.pct_change(63)
    df["q3_regime_mult"] = np.where(
        (df["dtqw_decoherence_p"].fillna(0.95) < 0.75) & (ret_63.fillna(0.0) < 0.0),
        0.55,  # Coherent ballistic DOWNTREND -> strong defensive cut
        np.where(df["dtqw_decoherence_p"].fillna(0.95) >= 0.98, 0.80, 1.00),
    )
    return df


# ==============================================================================
# MODULE Q4: Quantum Price Levels (QPL / SEQF, 0-Indexed n = 0, 1, 2, ...)
# ==============================================================================
def dasgupta_k0(n: int) -> float:
    """0-indexed (n = 0, 1, 2, ...) Dasgupta coefficient K_0(n) for the quartic anharmonic oscillator."""
    nf = float(int(n))
    if nf < 0:
        raise ValueError("Quantum number n must be >= 0 (0-indexed).")
    num = 1.1924 + 33.232383 * nf + 56.22169 * (nf ** 2)
    den = 1.0 + 43.6106 * nf
    return float((num / den) ** (1.0 / 3.0))


def solve_qpl_energy_dasgupta(n: int, lam: float) -> float:
    """
    Solve the 0-indexed Dasgupta cubic equation for E_n of -psi''(r) + (r^2 + lam*r^4)*psi(r) = E*psi(r):
        (E_n / (2n + 1))^3 - (E_n / (2n + 1)) = K_0(n)^3 * lam
    """
    ni = int(n)
    lf = max(float(lam), 0.0)
    if lf == 0.0:
        return float(2 * ni + 1)

    c = (dasgupta_k0(ni) ** 3) * lf
    # Unique real root y >= 1 of f(y) = y^3 - y - c = 0
    hi = max(2.0, (c ** (1.0 / 3.0)) + 2.0)
    while (hi ** 3 - hi - c) < 0.0:
        hi *= 2.0
    y = float(sco.brentq(lambda t: (t ** 3) - t - c, 1.0, hi, xtol=1e-12, rtol=1e-12))
    return float((2 * ni + 1) * y)


def solve_qpl_energies_eigvalsh(lam: float, n_levels: int = 5, basis_dim: int = 80) -> np.ndarray:
    """
    Exact numerical cross-validation of -psi''(r) + (r^2 + lam*r^4)*psi(r) = E*psi(r)
    in the truncated 1D harmonic oscillator eigenbasis {|m>}, m = 0..M-1:
        <m|H_0|m> = 2m + 1,    <m|r|m+1> = sqrt((m + 1) / 2)
    Computes R^4 in an extended buffer (basis_dim + 20) to eliminate edge truncation artifacts,
    then diagonalizes via `np.linalg.eigvalsh`.
    """
    lf = max(float(lam), 0.0)
    m_work = max(int(basis_dim) + 20, int(n_levels) * 8)
    idx = np.arange(1, m_work, dtype=float)
    off = np.sqrt(idx / 2.0)
    R = np.diag(off, k=1) + np.diag(off, k=-1)
    R2 = R @ R
    R4 = (R2 @ R2)[:basis_dim, :basis_dim]
    H0 = np.diag(2.0 * np.arange(basis_dim, dtype=float) + 1.0)
    H = H0 + lf * R4
    H = 0.5 * (H + H.T)
    eigs = np.linalg.eigvalsh(H)
    return eigs[: int(n_levels)]


def compute_qpl_vs_traditional_signals(
    ohlcv: pd.DataFrame,
    window: int = 252,
    anchor_window: int = 63,
) -> pd.DataFrame:
    """
    Strictly causal (Point-in-Time) Quantum Price Levels (QPL) normalized position signal
    alongside traditional ATR Channel and Bollinger Bands baselines for head-to-head Rank IC testing.
    """
    df = ohlcv.sort_index().copy()
    close = pd.to_numeric(df["Close"], errors="coerce").ffill()
    high = pd.to_numeric(df["High"], errors="coerce").ffill() if "High" in df.columns else close
    low = pd.to_numeric(df["Low"], errors="coerce").ffill() if "Low" in df.columns else close

    rets = close.pct_change().replace([np.inf, -np.inf], np.nan)
    n = len(close)

    anchor = close.rolling(anchor_window, min_periods=anchor_window).mean()
    std_252 = rets.rolling(window, min_periods=window).std(ddof=1)
    kurt_252 = rets.rolling(window, min_periods=window).kurt()  # excess kurtosis (0 for Gaussian)

    qpl_score = np.full(n, np.nan, dtype=float)
    qpl_sup1 = np.full(n, np.nan, dtype=float)
    qpl_res1 = np.full(n, np.nan, dtype=float)

    c_vals = close.values.astype(float)
    a_vals = anchor.values.astype(float)
    s_vals = std_252.values.astype(float)
    k_vals = kurt_252.values.astype(float)

    for i in range(window, n):
        if not (math.isfinite(c_vals[i]) and math.isfinite(a_vals[i]) and math.isfinite(s_vals[i]) and s_vals[i] > 1e-8):
            continue
        # Map rolling excess kurtosis causally into anharmonicity lambda >= 0
        ex_k = max(float(k_vals[i]) if math.isfinite(k_vals[i]) else 0.0, 0.0)
        lam_t = float(np.clip(ex_k / 10.0, 0.0, 2.0))
        e0 = solve_qpl_energy_dasgupta(0, lam_t)
        e1 = solve_qpl_energy_dasgupta(1, lam_t)
        ratio_10 = e1 / max(e0, 1e-6)  # >= 3.0, expands nonlinearly with fat tails

        # Scale daily vol by sqrt(21) monthly horizon and energy ratio
        band_half = a_vals[i] * s_vals[i] * math.sqrt(21.0) * (ratio_10 / 3.0) * 1.5
        if band_half <= 1e-8:
            continue
        qpl_sup1[i] = a_vals[i] - band_half
        qpl_res1[i] = a_vals[i] + band_half
        # Normalized position inside QPL energy corridor: positive when holding support / breaking out cleanly
        qpl_score[i] = float(np.clip((c_vals[i] - a_vals[i]) / band_half, -3.0, 3.0))

    # Traditional Baseline 1: ATR(14) Channel around 63D SMA
    prev_c = close.shift(1)
    tr = pd.concat([(high - low).abs(), (high - prev_c).abs(), (low - prev_c).abs()], axis=1).max(axis=1)
    atr14 = tr.ewm(alpha=1.0 / 14.0, adjust=False, min_periods=14).mean()
    atr_channel_score = ((close - anchor) / (atr14 * 3.0).replace(0.0, np.nan)).clip(-3.0, 3.0)

    # Traditional Baseline 2: Bollinger Band(20, 2) Z-Score
    sma20 = close.rolling(20, min_periods=20).mean()
    sd20 = close.rolling(20, min_periods=20).std(ddof=1)
    bb_z_score = ((close - sma20) / (2.0 * sd20).replace(0.0, np.nan)).clip(-3.0, 3.0)

    return pd.DataFrame(
        {
            "qpl_support_1": qpl_sup1,
            "qpl_resistance_1": qpl_res1,
            "qpl_score": qpl_score,
            "atr_channel_score": atr_channel_score.values,
            "bb_z_score": bb_z_score.values,
        },
        index=df.index,
    )
