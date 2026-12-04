"""Constrained feature-search loop, unified early-stopped ruler, and finalizer."""

from .agent import (
    DEFAULT_MODEL,
    MODEL_ENV_VAR,
    build_agent,
    format_progress_event,
    gateway_model,
    load_api_key,
    resolve_model,
    run,
)
from .finalize import finalize_run, run_inventory
from .session import RunSession
from .stop import StopPolicy

__all__ = [
    "DEFAULT_MODEL",
    "MODEL_ENV_VAR",
    "RunSession",
    "StopPolicy",
    "build_agent",
    "finalize_run",
    "format_progress_event",
    "gateway_model",
    "load_api_key",
    "resolve_model",
    "run",
    "run_inventory",
]
