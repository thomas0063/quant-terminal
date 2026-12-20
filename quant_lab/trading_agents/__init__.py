"""
quant_lab/trading_agents — Phase 2: 4-Agent Anti-Hallucination Grounded Research Brain
======================================================================================
Lightweight, zero-framework-bloat institutional research committee modeled on
`TauricResearch/TradingAgents`, with strict deterministic fact-pack grounding,
mandatory `[SRC-x]` citation verification, multi-backend session-isolated BYOK,
and seamless zero-key offline deterministic fallback.
"""

from quant_lab.trading_agents.citation_validator import (
    CitationAuditReport,
    CitationViolation,
    validate_report_citations,
)
from quant_lab.trading_agents.fact_pack import (
    FactRecord,
    GroundedFactPack,
    build_grounded_fact_pack,
)
from quant_lab.trading_agents.llm_client import (
    ALLOWED_LLM_PROVIDERS,
    LightweightRESTLLMClient,
    LLMAuthError,
    LLMClientError,
    LLMConfig,
    LLMRateLimitError,
    LLMTransportError,
    load_llm_session_config,
    sanitize_llm_error,
    save_llm_session_config,
    wipe_llm_session_credentials,
)
from quant_lab.trading_agents.orchestrator import (
    AGENT_ROLES,
    AgentMemo,
    CommitteeResult,
    list_available_skills,
    load_skill_markdown,
    parse_verdict_block,
    run_grounded_4agent_committee,
)
from quant_lab.trading_agents.ui_panel import render_phase2_grounded_committee_panel

__all__ = [
    "AGENT_ROLES",
    "ALLOWED_LLM_PROVIDERS",
    "AgentMemo",
    "CitationAuditReport",
    "CitationViolation",
    "CommitteeResult",
    "FactRecord",
    "GroundedFactPack",
    "LLMAuthError",
    "LLMClientError",
    "LLMConfig",
    "LLMRateLimitError",
    "LLMTransportError",
    "LightweightRESTLLMClient",
    "build_grounded_fact_pack",
    "list_available_skills",
    "load_llm_session_config",
    "load_skill_markdown",
    "parse_verdict_block",
    "render_phase2_grounded_committee_panel",
    "run_grounded_4agent_committee",
    "sanitize_llm_error",
    "save_llm_session_config",
    "validate_report_citations",
    "wipe_llm_session_credentials",
]
