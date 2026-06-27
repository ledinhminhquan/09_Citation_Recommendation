"""Agentic layer: a deterministic finite-state machine
(parse-context → detect-mode → prefetch → rerank → filter → present) with
≥4 decision points and an optional, advisory LLM brain that falls back to rules."""
