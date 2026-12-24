"""Compare one official DP validation window locally and through the server."""
from __future__ import annotations

import argparse
import json

import numpy as np
from .diagnostics import (
    action_error, model_state_fingerprint, predict_with_seed, tensor_summary)
from .official import validate_checkpoint_contract, workspace_from_yaml
from .official_dataset import instantiate_evaluation_dataset
from .official_contract import (
    action_representation_from_contract, observation_representation_from_contract)
from .transport import InferenceClient


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config",required=True)
    parser.add_argument("--checkpoint",required=True)
    parser.add_argument("--split",default="validation",
                        choices=("train","validation","test"))
    parser.add_argument("--index",type=int,default=0)
    parser.add_argument("--host",default="127.0.0.1")
    parser.add_argument("--port",type=int,default=8765)
    parser.add_argument("--device",default="cuda:0")
    parser.add_argument("--seed",type=int,default=0)
    parser.add_argument("--samples",type=int,default=1)
    parser.add_argument("--output")
    args=parser.parse_args(argv)
    if args.samples<1:
        parser.error("--samples must be positive")

    workspace=workspace_from_yaml(args.config)
    payload=workspace.load_checkpoint(path=args.checkpoint,map_location=args.device)
    checkpoint_state=validate_checkpoint_contract(
        workspace.cfg,payload,workspace=workspace)
    policy=(getattr(workspace,"ema_model",None) or workspace.model).to(args.device).eval()
    contract=workspace.cfg.get("contactbench_contract",{})
    action_representation=action_representation_from_contract(contract)
    observation_representation=observation_representation_from_contract(contract)
    dataset=instantiate_evaluation_dataset(
        workspace.cfg.task.dataset,args.split)
    item=dataset[args.index]
    image_float=item["obs"]["wrist_rgb"]
    agent=item["obs"]["agent_pos"]
    image_uint8=np.rint(image_float.numpy()*255.0).clip(0,255).astype(np.uint8)
    agent_np=agent.numpy().astype(np.float32)
    observation={
        key:value.unsqueeze(0).to(args.device)
        for key,value in item["obs"].items()}
    client=InferenceClient(args.host,args.port)
    comparisons=[]
    try:
        for offset in range(args.samples):
            seed=args.seed+offset
            local=predict_with_seed(policy,observation,seed)
            local_action=local["action"][0].cpu().numpy()
            remote=client.predict(
                agent_np,{"wrist":image_uint8},seed=seed,return_details=True,
                task_name=str(workspace.cfg.task_name),
                action_representation=action_representation,
                observation_representation=observation_representation)
            remote_action=remote["actions"]
            comparisons.append({
                "seed":seed,
                "action":action_error(local_action,remote_action)["summary"],
                "action_pred_max_abs":float(np.max(np.abs(
                    local["action_pred"][0].cpu().numpy()-remote["action_pred"]))),
                "remote_model_sha256":bytes(remote["model_sha256"]).decode(),
                "remote_normalizer_keys":json.loads(
                    bytes(remote["normalizer_keys"]).decode())})
    finally:
        client.close()

    report={
        "mode":"same-input local-vs-server stochastic consistency",
        "split":args.split,"index":args.index,
        "inputs":{"wrist_rgb_uint8":tensor_summary(image_uint8),
                  "wrist_rgb_model_float":tensor_summary(image_float.numpy()),
                  "agent_pos":tensor_summary(agent_np),
                  **({"tactile":tensor_summary(
                          item["obs"]["tactile"].numpy()),
                      "tactile_valid":tensor_summary(
                          item["obs"]["tactile_valid"].numpy())}
                     if "tactile" in item["obs"] else {})},
        "local_model":model_state_fingerprint(policy),
        "checkpoint_state":checkpoint_state,
        "action_representation":action_representation,
        "observation_representation":observation_representation,
        "training_episode_id":workspace.cfg.get(
            "contactbench_contract",{}).get("train_episode_id"),
        "evaluation_dataset_identity":dataset.dataset_identity,
        "comparisons":comparisons}
    text=json.dumps(report,indent=2,allow_nan=False)
    if args.output:
        from pathlib import Path
        Path(args.output).write_text(text)
    print(text)
    return 0


if __name__=="__main__":
    raise SystemExit(main())
