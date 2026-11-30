"""Small helpers around pylsl (spec 6.8)."""
from __future__ import annotations

import pylsl


def resolve(type_: str, name: str | None = None, timeout: float = 2.0):
    """First stream on the network with this type (and name, if given), or None."""
    try:
        if name:
            pred = f"type='{type_}' and name='{name}'"
            found = pylsl.resolve_bypred(pred, 1, timeout)
        else:
            found = pylsl.resolve_byprop("type", type_, 1, timeout)
    except Exception:
        return None
    return found[0] if found else None


def resolve_all(timeout: float = 2.0) -> list:
    try:
        return pylsl.resolve_streams(timeout)
    except Exception:
        return []


def open_inlet(info, max_buflen: int = 60, recover: bool = True):
    flags = pylsl.proc_clocksync   # FIX2-A1: no proc_dejitter (it breaks when a device slows down)
    inlet = pylsl.StreamInlet(info, max_buflen=max_buflen, recover=recover, processing_flags=flags)
    inlet.open_stream(timeout=5.0)
    return inlet


def _full_info(info):
    """The resolve result has no <desc>; ask the stream for its full description."""
    try:
        inlet = pylsl.StreamInlet(info, max_buflen=1)
        full = inlet.info(timeout=2.0)
        inlet.close_stream()
        return full
    except Exception:
        return info


def channel_labels(info) -> list[str]:
    full = info
    if info.desc().child("channels").empty():
        full = _full_info(info)
    labels = []
    ch = full.desc().child("channels").child("channel")
    while not ch.empty():
        labels.append(ch.child_value("label") or f"ch{len(labels)}")
        ch = ch.next_sibling("channel")
    n = info.channel_count()
    if len(labels) != n:
        labels = [f"ch{i}" for i in range(n)]
    return labels


def stream_source(info, default: str | None = "device") -> str:
    """'simulated' if the stream says <source>simulated</source> in its description, else 'device'."""
    full = info
    if not info.desc().child_value("source"):
        full = _full_info(info)
    src = full.desc().child_value("source")
    if src == "simulated":
        return "simulated"
    if src == "backend":
        return "backend"
    if default == "backend":
        return "backend"
    return "device"
