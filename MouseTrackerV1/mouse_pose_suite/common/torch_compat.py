"""Small compatibility shim applied before importing ultralytics.

The suite does not change model behavior here.  We only register common
Ultralytics classes as safe globals when a recent PyTorch exposes that API.
"""
from __future__ import annotations

def apply() -> None:
    try:
        import torch
    except Exception:
        return
    try:
        add_safe_globals = getattr(getattr(torch, "serialization", None), "add_safe_globals", None)
        if add_safe_globals is None:
            return
        safe = []
        try:
            from ultralytics.nn.tasks import DetectionModel, PoseModel
            safe.extend([DetectionModel, PoseModel])
        except Exception:
            pass
        if safe:
            add_safe_globals(safe)
    except Exception:
        # Compatibility help must never prevent the application from starting.
        pass
