from __future__ import annotations
import argparse, json, socket
import numpy as np
import torch
from .official import validate_checkpoint_contract, workspace_from_yaml
from .transport import receive_arrays, send_arrays
from .diagnostics import model_state_fingerprint, predict_with_seed
from .official_contract import (
    action_representation_from_contract,
    observation_representation_from_contract)

def main(argv=None):
    p=argparse.ArgumentParser(description="Pinned official DP inference server")
    p.add_argument("--config",required=True); p.add_argument("--checkpoint",required=True)
    p.add_argument("--host",default="127.0.0.1"); p.add_argument("--port",type=int,default=8765)
    p.add_argument("--device",default="cuda:0"); a=p.parse_args(argv)
    ws=workspace_from_yaml(a.config)
    payload=ws.load_checkpoint(path=a.checkpoint,map_location=a.device)
    checkpoint_state=validate_checkpoint_contract(ws.cfg,payload,workspace=ws)
    policy=(getattr(ws,"ema_model",None) or ws.model).to(a.device).eval()
    obs_steps=int(ws.cfg.n_obs_steps); action_steps=int(ws.cfg.n_action_steps)
    image_shape=tuple(ws.cfg.shape_meta.obs.wrist_rgb.shape)
    agent_shape=tuple(ws.cfg.shape_meta.obs.agent_pos.shape)
    action_dim=int(ws.cfg.shape_meta.action.shape[0])
    fingerprint=model_state_fingerprint(policy)
    action_representation=action_representation_from_contract(
        checkpoint_state["contract"])
    observation_representation=observation_representation_from_contract(
        checkpoint_state["contract"])
    print(json.dumps({"event":"ready","implementation":"real-stanford/diffusion_policy@5ba07ac",
                      "host":a.host,"port":a.port,"n_action_steps":action_steps,
                      "inference_model":checkpoint_state["inference_model"],
                      "legacy_contract":checkpoint_state["legacy_contract"],
                      "action_representation":action_representation,
                      "observation_representation":
                          observation_representation}),flush=True)
    with socket.socket() as listener:
        listener.setsockopt(socket.SOL_SOCKET,socket.SO_REUSEADDR,1)
        listener.bind((a.host,a.port)); listener.listen(1)
        while True:
            conn,_=listener.accept()
            with conn:
                while True:
                    try: request=receive_arrays(conn)
                    except ConnectionError: break
                    try:
                        if "expected_task" in request:
                            expected=bytes(request["expected_task"]).decode()
                            actual=checkpoint_state["contract"].get("task_name")
                            if expected!=actual:
                                raise ValueError(
                                    f"checkpoint task {actual!r} cannot serve {expected!r}")
                        requested_representation = (
                            bytes(request["expected_action_representation"]).decode()
                            if "expected_action_representation" in request
                            else None)
                        if requested_representation is None:
                            if action_representation.endswith(
                                    "world_absolute_eef_xyz_rot6d_absolute_gripper_width_m"):
                                raise ValueError(
                                    "absolute-action checkpoint requires an explicit "
                                    "client action representation")
                        elif requested_representation != action_representation:
                            raise ValueError(
                                f"checkpoint action representation "
                                f"{action_representation!r} cannot serve "
                                f"{requested_representation!r}")
                        requested_observation = (
                            bytes(request[
                                "expected_observation_representation"]).decode()
                            if "expected_observation_representation" in request
                            else None)
                        if requested_observation is None:
                            raise ValueError(
                                "client must declare observation representation")
                        if requested_observation != observation_representation:
                            raise ValueError(
                                f"checkpoint observation representation "
                                f"{observation_representation!r} cannot serve "
                                f"{requested_observation!r}")
                        requested_horizon=(
                            int(request["expected_observation_horizon"].item())
                            if "expected_observation_horizon" in request
                            else None)
                        if (requested_horizon is not None
                                and requested_horizon!=obs_steps):
                            raise ValueError(
                                f"checkpoint observation horizon {obs_steps} "
                                f"cannot serve {requested_horizon}")
                        raw_image=np.asarray(request["rgb_wrist"])
                        raw_agent=np.asarray(request["proprio"])
                        if raw_image.shape!=(obs_steps,*image_shape):
                            raise ValueError(f"wrist RGB {raw_image.shape} != {(obs_steps,*image_shape)}")
                        if raw_agent.shape!=(obs_steps,*agent_shape):
                            raise ValueError(f"agent_pos {raw_agent.shape} != {(obs_steps,*agent_shape)}")
                        image=torch.as_tensor(raw_image,device=a.device).float().unsqueeze(0)/255.0
                        agent=torch.as_tensor(raw_agent,device=a.device).float().unsqueeze(0)
                        observation={"wrist_rgb":image,"agent_pos":agent}
                        if "diagnostic_seed" in request:
                            result=predict_with_seed(
                                policy,observation,int(request["diagnostic_seed"].item()))
                        else:
                            with torch.inference_mode():
                                result=policy.predict_action(observation)
                        action=result["action"][0].cpu().numpy()
                        if action.shape!=(action_steps,action_dim) or not np.isfinite(action).all():
                            raise RuntimeError(f"invalid official action output {action.shape}")
                        response={
                            "actions":action,
                            "action_representation":np.frombuffer(
                                action_representation.encode(),dtype=np.uint8),
                            "observation_representation":np.frombuffer(
                                observation_representation.encode(),
                                dtype=np.uint8),
                            "observation_horizon":np.asarray(
                                obs_steps,dtype=np.int64)}
                        if bool(request.get("return_details",np.asarray(False)).item()):
                            response["action_pred"]=result["action_pred"][0].cpu().numpy()
                            response["model_sha256"]=np.frombuffer(
                                fingerprint["sha256"].encode(),dtype=np.uint8)
                            response["normalizer_keys"]=np.frombuffer(
                                json.dumps(fingerprint["normalizer_keys"]).encode(),
                                dtype=np.uint8)
                        send_arrays(conn,response)
                    except Exception as error:
                        send_arrays(conn,{"error":np.frombuffer(
                            f"{type(error).__name__}: {error}".encode(),dtype=np.uint8)})
if __name__=="__main__": raise SystemExit(main())
