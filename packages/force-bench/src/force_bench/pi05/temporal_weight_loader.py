"""Strict R3-A3 -> R4-A1 partial parameter loader."""
from __future__ import annotations

import dataclasses
import logging
from flax import traverse_util
import numpy as np

from openpi.models import model as _model

_R4_PREFIXES = (
    "temporal_input_projection/",
    "temporal_hidden_projection/",
    "history_output_projection/",
)


def _is_r4_parameter(path):
    return str(path).startswith(_R4_PREFIXES)


@dataclasses.dataclass(frozen=True)
class R4A1WarmStartWeightLoader:
    """Load every A3 parameter; initialize only explicitly named R4 parameters."""

    params_path: str

    def load(self, params):
        loaded = _model.restore_params(self.params_path, restore_type=np.ndarray)
        reference = traverse_util.flatten_dict(params, sep="/")
        source = traverse_util.flatten_dict(loaded, sep="/")
        unexpected = sorted(set(source) - set(reference))
        if unexpected:
            raise ValueError(f"A3 warm-start contains unexpected parameters: {unexpected}")
        mismatched = {
            key: {"saved": tuple(np.shape(source[key])), "requested": tuple(np.shape(reference[key]))}
            for key in set(source) & set(reference)
            if np.shape(source[key]) != np.shape(reference[key])
        }
        if mismatched:
            raise ValueError(f"A3 warm-start parameter shape mismatch: {mismatched}")
        missing = sorted(set(reference) - set(source))
        unexpected_missing = [key for key in missing if not _is_r4_parameter(key)]
        if unexpected_missing:
            raise ValueError(
                "A3 warm-start is missing non-R4 parameters: "
                f"{unexpected_missing}")
        result = {}
        for key, value in reference.items():
            if key in source:
                loaded_value = source[key]
                result[key] = loaded_value.astype(value.dtype) if loaded_value.dtype != value.dtype else loaded_value
            else:
                result[key] = value
        logging.info(
            "R4-A1 warm start: loaded_old_params=%d new_temporal_params=%d "
            "unexpected_missing=0 shape_mismatch=0",
            len(source), len(missing))
        return traverse_util.unflatten_dict(result, sep="/")

