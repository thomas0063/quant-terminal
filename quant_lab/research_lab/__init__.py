"""
quant_lab/research_lab — Phase 3 Offline Features, Alpha-GPT 3-Gate Miner & 5-Model Falsification Sandbox
=========================================================================================================
Strictly Point-in-Time, zero-look-ahead, honest PROMOTE / KILL research laboratory covering:
- Pine-compatible 22-feature causal library (`feature_library.py`)
- Alpha-GPT 3-Gate cross-sectional factor miner (`alpha_gpt_miner.py`)
- Module V1 Volatility Surface Formula Library & CBOE Historical Proxy Track (`vol_surface.py`)
- Modules Q2 (QHO), Q3 (DTQW), Q4 (QPL / SEQF vs. ATR & BB) (`quantum_models.py`)
- Strictly causal Chanlun right-side filter (`chanlun.py`)
- Master 3-cutoff zero-look-ahead & IS/OOS falsification harness (`sandbox_runner.py`)
"""

from quant_lab.research_lab.alpha_gpt_miner import (
    AlphaCandidate,
    AlphaNode,
    GateCheckResult,
    build_default_alpha_candidates,
    compute_rank_ic_stats,
    evaluate_alpha_tree,
    run_alpha_gpt_three_gate_mining,
    validate_candidate_three_gates,
)
from quant_lab.research_lab.chanlun import compute_causal_chanlun_signals
from quant_lab.research_lab.feature_library import (
    FEATURE_CATALOG,
    build_feature_panel,
    compute_single_asset_features,
    has_pynecore_runtime,
)
from quant_lab.research_lab.quantum_models import (
    compute_qho_excitation_from_window,
    compute_qpl_vs_traditional_signals,
    compute_rolling_dtqw_decoherence,
    compute_rolling_qho_series,
    dasgupta_k0,
    dtqw_coin_operator,
    qho_hermite_eigenstate,
    simulate_dtqw_distribution,
    solve_qpl_energies_eigvalsh,
    solve_qpl_energy_dasgupta,
)
from quant_lab.research_lab.sandbox_runner import (
    load_cached_phase3_results,
    run_full_phase3_falsification_suite,
    run_phase3_zero_lookahead_audit,
)
from quant_lab.research_lab.vol_surface import (
    compute_cboe_proxy_signals,
    compute_forward_volatility,
    compute_surface_three_factors,
    decompose_surface_exposures,
)

__all__ = [
    "AlphaCandidate",
    "AlphaNode",
    "FEATURE_CATALOG",
    "GateCheckResult",
    "build_default_alpha_candidates",
    "build_feature_panel",
    "compute_causal_chanlun_signals",
    "compute_cboe_proxy_signals",
    "compute_forward_volatility",
    "compute_qho_excitation_from_window",
    "compute_qpl_vs_traditional_signals",
    "compute_rank_ic_stats",
    "compute_rolling_dtqw_decoherence",
    "compute_rolling_qho_series",
    "compute_single_asset_features",
    "compute_surface_three_factors",
    "dasgupta_k0",
    "decompose_surface_exposures",
    "dtqw_coin_operator",
    "evaluate_alpha_tree",
    "has_pynecore_runtime",
    "load_cached_phase3_results",
    "qho_hermite_eigenstate",
    "run_alpha_gpt_three_gate_mining",
    "run_full_phase3_falsification_suite",
    "run_phase3_zero_lookahead_audit",
    "simulate_dtqw_distribution",
    "solve_qpl_energies_eigvalsh",
    "solve_qpl_energy_dasgupta",
    "validate_candidate_three_gates",
]
