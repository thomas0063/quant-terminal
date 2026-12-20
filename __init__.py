"""
quant_lab — Modular Quantitative Research, BYOK Data Layer & Portfolio Lab Package
===================================================================================
Created for:
- Module B0: Safe numeric parsing, Bursa/US ticker normalization, cross-market alignment & Ledoit-Wolf shrinkage
- Module D1: Open-source safe BYOK Moomoo OpenAPI read-only (quote:read) dual-source data layer
- Phase 1: FinRL-Trading 4-layer weight pipeline, QUBO simulated annealing arena, Macro Regime & Beta/Alpha attribution
"""

__all__ = [
    "portfolio_sanitizer",
    "moomoo_client",
    "data_provider",
    "optimizers",
    "macro_regime",
    "pipeline",
    "ui_tabs",
]
