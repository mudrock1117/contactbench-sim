"""Model-agnostic policy interfaces with lazy imports."""

from importlib import import_module

_ENV_EXPORTS = {
    "ClosedLoopPolicyEnv",
    "PolicyEnvConfig",
}

_EVALUATION_EXPORTS = {
    "AllenKeyPolicyEvaluator",
    "CardRetrievalPolicyEvaluator",
    "allen_key_state_evaluation",
}

__all__ = sorted(_ENV_EXPORTS | _EVALUATION_EXPORTS)


def __getattr__(name):
    if name in _ENV_EXPORTS:
        module = import_module(".env", __name__)
        return getattr(module, name)

    if name in _EVALUATION_EXPORTS:
        module = import_module(".evaluation", __name__)
        return getattr(module, name)

    raise AttributeError(
        f"module {__name__!r} has no attribute {name!r}"
    )
