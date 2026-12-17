from types import SimpleNamespace
import inspect

import numpy as np
import pytest

from force_bench.data.compare_wrist_mounts import load_full_states
from force_bench.data.full_state import FullStateRecorder


class _Array:
    def __init__(self, value):
        self.value = np.asarray(value)

    def numpy(self):
        return self.value


def _state(body_count, offset=0.0):
    q = np.zeros((body_count, 7), dtype=np.float32)
    q[:, 6] = 1.0
    q[:, 0] = offset
    qd = np.full((body_count, 6), offset, dtype=np.float32)
    return SimpleNamespace(body_q=_Array(q), body_qd=_Array(qd))


def test_full_state_recording_is_opt_in():
    from force_bench.pi05 import run_closed_loop

    source = inspect.getsource(run_closed_loop.main)
    assert '"--record-full-state", action="store_true"' in source
    assert "if a.record_full_state else None" in source


def test_full_state_artifact_matches_offline_loader(tmp_path):
    output = tmp_path / "rollout_states.npz"
    recorder = FullStateRecorder(
        SimpleNamespace(body_count=3), output)
    recorder.capture(_state(3, 0.0), 0.0)
    recorder.capture(_state(3, 0.1), 1.0 / 60.0)
    recorder.save()

    path, times, body_q, body_qd = load_full_states(
        tmp_path, states_path=output)
    assert path == output
    assert body_q.shape == (2, 3, 7)
    assert body_qd.shape == (2, 3, 6)
    assert np.isfinite(times).all()
    assert np.isfinite(body_q).all()
    assert np.isfinite(body_qd).all()
    assert np.all(np.diff(times) > 0)


def test_full_state_recorder_rejects_nonmonotonic_or_invalid_state(tmp_path):
    recorder = FullStateRecorder(
        SimpleNamespace(body_count=2), tmp_path / "rollout_states.npz")
    recorder.capture(_state(2), 0.0)
    with pytest.raises(ValueError, match="strictly increasing"):
        recorder.capture(_state(2), 0.0)
    with pytest.raises(ValueError, match="body_q must"):
        recorder.capture(_state(3), 1.0 / 60.0)


def test_full_state_copy_is_not_aliased(tmp_path):
    state = _state(2)
    recorder = FullStateRecorder(
        SimpleNamespace(body_count=2), tmp_path / "rollout_states.npz")
    recorder.capture(state, 0.0)
    state.body_q.value[0, 0] = 99.0
    assert recorder.arrays()["body_q"][0, 0, 0] == 0.0
