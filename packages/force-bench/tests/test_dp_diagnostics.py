import json

import numpy as np
import pytest

from force_bench.dp.diagnostics import (
    action_error, official_executable_slice, physical_snapshot, require_finite)
from force_bench.dp.run_official_closed_loop import (
    _close_resources, _diagnostic_writer)


def _rotation6(angle):
    c,s=np.cos(angle),np.sin(angle)
    return np.array([c,s,0,-s,c,0],dtype=np.float32)


def test_rotation_geodesic_and_component_action_errors():
    expert=np.zeros((2,10),np.float32)
    predicted=np.zeros((2,10),np.float32)
    expert[:,3:9]=_rotation6(0)
    predicted[:,3:9]=np.stack([_rotation6(0),_rotation6(np.pi/2)])
    predicted[1,0]=0.002
    predicted[1,9]=0.003
    error=action_error(predicted,expert)
    np.testing.assert_allclose(error["translation_mm"],[0,2],atol=1e-5)
    np.testing.assert_allclose(error["rotation_deg"],[0,90],atol=1e-4)
    np.testing.assert_allclose(error["gripper_mm"],[0,3],atol=1e-5)


def test_nonfinite_diagnostic_input_fails_with_path():
    with pytest.raises(ValueError,match=r"actions\[1\]\[3\]"):
        require_finite("actions",np.array([[0,0,0,0],[0,0,0,np.inf]]))


def test_diagnostics_default_off_and_recording_preserves_arrays(tmp_path):
    assert _diagnostic_writer(None) is None
    writer=_diagnostic_writer(tmp_path)
    rgb=np.zeros((2,3,240,320),np.uint8)
    agent=np.zeros((2,10),np.float32)
    actions=np.zeros((8,10),np.float32)
    before=actions.copy()
    writer.replan(0,timestamp=0,rgb=rgb,agent_pos=agent,
                  anchor=np.eye(4),gripper_width=0.04,
                  actions=actions,request_elapsed_s=0.1)
    writer.action({"raw_action_10d":actions[0],
                   "physical":{"available":False}})
    np.testing.assert_array_equal(actions,before)
    with np.load(tmp_path/"replan_0000.npz",allow_pickle=False) as data:
        assert data["rgb"].shape==(2,3,240,320)
        assert data["rgb"].dtype==np.uint8
        assert data["agent_pos"].shape==(2,10)
        assert data["agent_pos"].dtype==np.float32
        assert data["actions"].shape==(8,10)
    payload=json.loads((tmp_path/"actions.jsonl").read_text())
    assert payload["physical"]=={"available":False}


def test_unavailable_physical_metrics_are_explicit():
    class Env:
        task_physics=None
    assert physical_snapshot(Env())=={"available":False}


def test_client_failure_cleanup_still_closes_environment():
    events=[]
    class Client:
        def close(self):
            events.append("client")
            raise RuntimeError("socket close failed")
    class Env:
        def close(self):
            events.append("env")
    with pytest.raises(RuntimeError,match="socket close failed"):
        _close_resources(Client(),Env())
    assert events==["client","env"]


def test_official_action_slice_starts_at_current_observation_offset():
    prediction=np.arange(16*10,dtype=np.float32).reshape(16,10)
    executable=official_executable_slice(prediction,2,8)
    assert executable.shape==(8,10)
    np.testing.assert_array_equal(executable,prediction[1:9])
