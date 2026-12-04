"""Application boundary; legacy tasks belong to cold, never implicitly to hot."""

from typing import Literal

FlowDomain = Literal["cold", "hot"]


def require_domain(actual: str, expected: str) -> None:
    if actual != expected:
        raise ValueError(f"FLOW_DOMAIN_MISMATCH: expected {expected}, received {actual}")


def service_domain(service) -> str:
    from functools import partial

    while isinstance(service, partial):
        service = service.func
    owner = getattr(service, "__self__", service)
    explicit = getattr(owner, "flow_domain", None)
    if explicit is not None:
        return explicit
    module = getattr(owner, "__module__", "")
    return "hot" if any(p in module for p in (".hot_design.", ".simulation.hot.")) else "cold"


def state_domain(state) -> str:
    declared = state.user_goal.get("flow_domain", "cold")
    if declared not in {"cold", "hot"}:
        raise ValueError("UNKNOWN_FLOW_DOMAIN")
    if state.task_type.startswith("hot_"):
        require_domain(declared, "hot")
    return declared
