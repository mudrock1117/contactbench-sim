"""Strict R3-A3/R4-A1 -> R4-A1 partial parameter loader."""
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


def _is_numeric_leaf(value):
    return (
        value is not None
        and hasattr(value, "shape")
        and hasattr(value, "dtype")
    )


@dataclasses.dataclass(frozen=True)
class R4A1WarmStartWeightLoader:
    """Strictly load A3 or R4 params; initialize only missing R4 leaves."""

    params_path: str

    def load(self, params):
        loaded = _model.restore_params(
            self.params_path, restore_type=np.ndarray)
        reference = traverse_util.flatten_dict(params, sep="/")
        source = traverse_util.flatten_dict(loaded, sep="/")
        unexpected = sorted(set(source) - set(reference))
        if unexpected:
            raise ValueError(
                f"R4-A1 warm-start contains unexpected parameters: {unexpected}")

        shared = set(source) & set(reference)
        structural_mismatches = {
            key: {
                "saved": "None" if source[key] is None else "numeric",
                "requested": (
                    "None" if reference[key] is None else "numeric"),
            }
            for key in shared
            if (source[key] is None) != (reference[key] is None)
        }
        if structural_mismatches:
            raise ValueError(
                "R4-A1 warm-start parameter structure mismatch: "
                f"{structural_mismatches}")

        invalid_numeric = {
            key: {
                "saved_type": type(source[key]).__name__,
                "requested_type": type(reference[key]).__name__,
            }
            for key in shared
            if source[key] is not None
            and (not _is_numeric_leaf(source[key])
                 or not _is_numeric_leaf(reference[key]))
        }
        if invalid_numeric:
            raise ValueError(
                "R4-A1 warm-start contains non-numeric parameter leaves: "
                f"{invalid_numeric}")

        mismatched = {
            key: {
                "saved": tuple(np.shape(source[key])),
                "requested": tuple(np.shape(reference[key])),
            }
            for key in shared
            if source[key] is not None
            and np.shape(source[key]) != np.shape(reference[key])
        }
        if mismatched:
            raise ValueError(
                f"R4-A1 warm-start parameter shape mismatch: {mismatched}")

        missing = sorted(set(reference) - set(source))
        unexpected_missing = [
            key for key in missing if not _is_r4_parameter(key)]
        if unexpected_missing:
            raise ValueError(
                "R4-A1 warm-start is missing non-R4 parameters: "
                f"{unexpected_missing}")

        result = {}
        for key, value in reference.items():
            if key not in source:
                # A3 -> R4: only explicitly named temporal leaves reach here.
                result[key] = value
                continue
            loaded_value = source[key]
            if value is None:
                # Structural slots such as use_bias=False remain exact None.
                result[key] = None
                continue
            result[key] = (
                loaded_value.astype(value.dtype)
                if loaded_value.dtype != value.dtype else loaded_value
            )

        new_numeric = sum(
            _is_numeric_leaf(reference[key]) for key in missing)
        new_structural_none = sum(
            reference[key] is None for key in missing)
        restored_numeric = sum(
            _is_numeric_leaf(source[key]) for key in shared)
        restored_structural_none = sum(
            source[key] is None for key in shared)
        logging.info(
            "R4-A1 warm start: restored_numeric_leaves=%d "
            "restored_structural_none_slots=%d "
            "new_temporal_numeric_leaves=%d "
            "new_temporal_structural_none_slots=%d "
            "unexpected_missing=0 structure_mismatch=0 shape_mismatch=0",
            restored_numeric,
            restored_structural_none,
            new_numeric,
            new_structural_none,
        )
        return traverse_util.unflatten_dict(result, sep="/")
