from __future__ import annotations

import argparse
import json
from pathlib import Path

from .official import workspace_from_yaml


def _epochs_for_exact_target(*, target_global_step, batches_per_epoch):
    """Return epochs only when the pinned workspace can hit the target exactly."""
    target=int(target_global_step)
    batches=int(batches_per_epoch)
    if target < 1:
        raise ValueError("target_global_step must be positive")
    if batches < 1:
        raise ValueError("training dataloader must contain at least one batch")
    if target % batches:
        lower=(target//batches)*batches
        upper=lower+batches
        raise ValueError(
            f"target_global_step={target} is not divisible by the pinned "
            f"workspace's {batches} batches/epoch; use {lower or batches} or "
            f"{upper}, or explicitly choose --num-epochs and inspect the "
            "recorded final global_step")
    return target//batches


def _configure_exact_target(workspace, target_global_step):
    """Plan complete epochs so scheduler and optimizer update counts agree."""
    import hydra
    from omegaconf import OmegaConf
    from torch.utils.data import DataLoader

    cfg=workspace.cfg
    if int(cfg.training.gradient_accumulate_every) != 1:
        raise ValueError(
            "--target-global-step requires gradient_accumulate_every=1 "
            "because the pinned workspace counts batches as global_step")
    dataset=hydra.utils.instantiate(cfg.task.dataset)
    loader_kwargs=OmegaConf.to_container(cfg.dataloader,resolve=True)
    batches_per_epoch=len(DataLoader(dataset,**loader_kwargs))
    epochs=_epochs_for_exact_target(
        target_global_step=target_global_step,
        batches_per_epoch=batches_per_epoch)
    cfg.training.num_epochs=epochs
    cfg.training.max_train_steps=None
    plan={
        "requested_global_step":int(target_global_step),
        "batches_per_epoch":batches_per_epoch,
        "num_epochs":epochs,
        "gradient_accumulate_every":1,
        "semantics":"complete_epochs_with_one_optimizer_update_per_batch",
    }
    workspace._contactbench_step_plan=plan
    return plan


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
        "step_plan":getattr(workspace,"_contactbench_step_plan",None),
        "note":"serialized by pinned upstream BaseWorkspace after workspace.run returned"}
    path.with_suffix(path.suffix+".contactbench.json").write_text(
        json.dumps(state,indent=2))
    return state


def main(argv=None):
    parser=argparse.ArgumentParser(
        description="Run pinned official DP workspace and save final state")
    parser.add_argument("--config",required=True)
    parser.add_argument(
        "--target-global-step",type=int,
        help="Fresh-run exact optimizer-update target; must be divisible by full batches/epoch")
    parser.add_argument(
        "--max-steps-per-epoch",type=int,
        help="Pinned-upstream max_train_steps semantics (not a global-step limit)")
    parser.add_argument(
        "--max-train-steps",type=int,dest="legacy_max_steps_per_epoch",
        help=argparse.SUPPRESS)
    parser.add_argument("--num-epochs",type=int)
    parser.add_argument("--checkpoint-every",type=int)
    parser.add_argument("--run-dir")
    parser.add_argument("--resume",action="store_true")
    args=parser.parse_args(argv)
    if args.target_global_step is not None and (
            args.resume or args.num_epochs is not None
            or args.max_steps_per_epoch is not None
            or args.legacy_max_steps_per_epoch is not None):
        parser.error(
            "--target-global-step is a fresh-run complete-epoch plan and cannot "
            "be combined with --resume, --num-epochs, or per-epoch step limits")
    per_epoch=args.max_steps_per_epoch
    if args.legacy_max_steps_per_epoch is not None:
        if per_epoch is not None:
            parser.error("use only one per-epoch step limit option")
        per_epoch=args.legacy_max_steps_per_epoch
    overrides={}
    if args.run_dir is not None:
        overrides["multi_run.run_dir"]=args.run_dir
    if args.resume:
        overrides["training.resume"]=True
    if args.num_epochs is not None:
        if args.num_epochs<1:
            parser.error("--num-epochs must be positive")
        overrides["training.num_epochs"]=args.num_epochs
    if per_epoch is not None:
        if per_epoch<1:
            parser.error("--max-steps-per-epoch must be positive")
        overrides["training.max_train_steps"]=per_epoch
    if args.checkpoint_every is not None:
        if args.checkpoint_every<1:
            parser.error("--checkpoint-every must be positive")
        overrides["training.checkpoint_every"]=args.checkpoint_every
    workspace=workspace_from_yaml(args.config,overrides=overrides)
    if args.target_global_step is not None:
        try:
            plan=_configure_exact_target(workspace,args.target_global_step)
        except ValueError as exc:
            parser.error(str(exc))
        print(json.dumps({"training_step_plan":plan}))
    workspace.run()
    print(json.dumps(_save_final_checkpoint(workspace)))
    return 0


if __name__=="__main__":
    raise SystemExit(main())
