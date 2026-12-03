from __future__ import annotations

import argparse
import json
from pathlib import Path

from .official import workspace_from_yaml


def _save_final_checkpoint(workspace):
    """Use the upstream serializer after the final optimizer update."""
    step=int(getattr(workspace,"global_step",-1))
    epoch=int(getattr(workspace,"epoch",-1))
    tag=f"final-step-{step:08d}"
    path=workspace.save_checkpoint(tag=tag,use_thread=False)
    # Keep the upstream resume pointer synchronized with the actual final step.
    workspace.save_checkpoint(tag="latest",use_thread=False)
    path=Path(path)
    state={
        "kind":"final","global_step":step,"epoch":epoch,
        "checkpoint":str(path),
        "workspace_state":{
            name:hasattr(workspace,name) for name in (
                "model","ema_model","optimizer","lr_scheduler","global_step","epoch")},
        "note":"serialized by pinned upstream BaseWorkspace after workspace.run returned"}
    path.with_suffix(path.suffix+".contactbench.json").write_text(
        json.dumps(state,indent=2))
    return state


def main(argv=None):
    parser=argparse.ArgumentParser(
        description="Run pinned official DP workspace and save final state")
    parser.add_argument("--config",required=True)
    parser.add_argument("--max-train-steps",type=int)
    parser.add_argument("--checkpoint-every",type=int)
    parser.add_argument("--run-dir")
    parser.add_argument("--resume",action="store_true")
    args=parser.parse_args(argv)
    overrides={}
    if args.run_dir is not None:
        overrides["multi_run.run_dir"]=args.run_dir
    if args.resume:
        overrides["training.resume"]=True
    if args.max_train_steps is not None:
        if args.max_train_steps<1:
            parser.error("--max-train-steps must be positive")
        overrides["training.max_train_steps"]=args.max_train_steps
    if args.checkpoint_every is not None:
        if args.checkpoint_every<1:
            parser.error("--checkpoint-every must be positive")
        overrides["training.checkpoint_every"]=args.checkpoint_every
    workspace=workspace_from_yaml(args.config,overrides=overrides)
    workspace.run()
    print(json.dumps(_save_final_checkpoint(workspace)))
    return 0


if __name__=="__main__":
    raise SystemExit(main())
