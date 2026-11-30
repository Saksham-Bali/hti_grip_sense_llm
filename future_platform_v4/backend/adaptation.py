"""Adapted mode: extra system-prompt text after a repair line (spec 6.4)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import pylsl

from config import adaptation_config


@dataclass
class AdaptationState:
    active: bool = False
    failure_type: str | None = None
    trigger_source: str | None = None
    injected_text: str = ""
    activated_at: float | None = None


def build_text(failure_type: str) -> str:
    cfg = adaptation_config()
    base = (cfg.get("adaptive_system_prompt") or "").strip()
    extra = ((cfg.get("strategies") or {}).get(failure_type) or {}).get("extra_instruction") or ""
    return f"{base}\n\nSpecific guidance for this situation ({failure_type}):\n{extra.strip()}"


def activate(state: AdaptationState, failure_type: str, trigger_source: str, marker_fn: Callable) -> None:
    text = build_text(failure_type)
    state.active = True
    state.failure_type = failure_type
    state.trigger_source = trigger_source
    state.injected_text = text
    state.activated_at = pylsl.local_clock()
    marker_fn("adaptation_injected", failure_type=failure_type, trigger_source=trigger_source, injected_text=text)


def deactivate(state: AdaptationState, marker_fn: Callable) -> None:
    if not state.active:
        return
    state.active = False
    state.failure_type = None
    state.trigger_source = None
    state.injected_text = ""
    state.activated_at = None
    marker_fn("adaptation_ended")


def get_system_prompt_addition(state: AdaptationState) -> str:
    if state.active:
        return "\n\n## Adaptation (active)\n" + state.injected_text
    return ""
