"""
quant_lab/phase4_lab — Phase 4 Hotpath Acceleration, Live V1 Vol Surface & Quantum Research Lab
===============================================================================================
- Task 4A (`profiler_and_accel.py` + `rust_hotpath_template/`): cProfile hotspot audit, lossless
  vectorized kernels, blind holdout validation, `FAST_ANYTHING_DISABLE=1` fallback, Rust/PyO3 scaffold.
- Task 4B (`live_vol_surface.py`): Moomoo BYOK -> yfinance live option chains, dirty-quote filter,
  25D Put / ATM / 25D Call surface factors, Forward Vol guardrail, credential-free daily snapshots.
- Task 4C (`quantum_lab.py`): Pure NumPy exact statevector Q5 Quantum Binomial & Keith Meyer Vol,
  N<=8 QAOA portfolio demo, and QAE O(1/M) vs Classical MC O(1/sqrt(M)) scaling comparison.
- UI (`ui_options_upgrade.py`): Mounted cleanly inside existing Tab 7 (zero 12th top-level Tab).
"""

from quant_lab.phase4_lab.live_vol_surface import (
    compute_bs_delta,
    extract_surface_slice_from_chain,
    fetch_live_vol_surface,
    filter_dirty_option_quotes,
    load_vol_surface_snapshots,
    save_vol_surface_snapshot,
)
from quant_lab.phase4_lab.profiler_and_accel import (
    dcf_grid_accelerated,
    dcf_grid_baseline,
    has_rust_hotpath_ext,
    has_rust_toolchain,
    is_acceleration_disabled,
    mc_var_accelerated,
    mc_var_baseline,
    qubo_sa_accelerated,
    qubo_sa_baseline,
    run_hotpath_profile_and_blind_audit,
)
from quant_lab.phase4_lab.quantum_lab import (
    classical_bs_price,
    has_pennylane_runtime,
    keith_meyer_quantum_volatility,
    quantum_binomial_option_price,
    run_qae_vs_mc_convergence_demo,
    run_qaoa_portfolio_demo,
)
from quant_lab.phase4_lab.ui_options_upgrade import render_phase4_options_and_quantum_section

__all__ = [
    "classical_bs_price",
    "compute_bs_delta",
    "dcf_grid_accelerated",
    "dcf_grid_baseline",
    "extract_surface_slice_from_chain",
    "fetch_live_vol_surface",
    "filter_dirty_option_quotes",
    "has_pennylane_runtime",
    "has_rust_hotpath_ext",
    "has_rust_toolchain",
    "is_acceleration_disabled",
    "keith_meyer_quantum_volatility",
    "load_vol_surface_snapshots",
    "mc_var_accelerated",
    "mc_var_baseline",
    "quantum_binomial_option_price",
    "qubo_sa_accelerated",
    "qubo_sa_baseline",
    "render_phase4_options_and_quantum_section",
    "run_hotpath_profile_and_blind_audit",
    "run_qae_vs_mc_convergence_demo",
    "run_qaoa_portfolio_demo",
    "save_vol_surface_snapshot",
]
