"""Freeze a declared native service recipe separately from physical user inputs."""

import json

from ..flow_domain import require_domain, service_domain


def execution_context(provider):
    require_domain(service_domain(provider), "hot")
    method = getattr(provider, "execution_context", None)
    if method is None:
        # Explicit test/extension providers can omit native configuration.
        return None
    value = method()
    if not isinstance(value, dict):
        raise ValueError("HOT_SERVICE_CONTEXT_MUST_BE_OBJECT")
    require_domain(value.get("flow_domain"), "hot")
    # Copy rather than retaining a mutable provider-owned object; reject non-finite values.
    return json.loads(json.dumps(value, allow_nan=False))


def require_execution_context(state, provider):
    if state.user_goal.get("service_context") != execution_context(provider):
        raise ValueError("HOT_RESUME_REQUIRES_ORIGINAL_SERVICE_CONTEXT")


def missing_inputs(req, provider):
    missing = list(req.missing_inputs())
    method = getattr(provider, "missing_inputs", None)
    if method is not None:
        extra = method(req)
        if not isinstance(extra, list) or any(not isinstance(v, str) or not v for v in extra):
            raise ValueError("HOT_SERVICE_MISSING_INPUTS_MUST_BE_NAMES")
        missing.extend(extra)
    return list(dict.fromkeys(missing))
