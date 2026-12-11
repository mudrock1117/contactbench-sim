"""Preflight official DP splits, normalization and complete-epoch training budget."""
from __future__ import annotations

import argparse
from collections import Counter
import json
import os

import numpy as np
from hydra.utils import instantiate
from omegaconf import OmegaConf


def _summary(dataset, *, include_numeric=True):
    episode_ids=[
        str(item["episode"].metadata["episode_id"])
        for item in dataset.base.episodes]
    seeds=[
        item["episode"].metadata.get("seed")
        for item in dataset.base.episodes]
    sample_counts=Counter(
        int(episode_index)
        for episode_index,_anchor in dataset.base.samples)
    per_episode=[
        {
            "episode_index":index,
            "episode_id":episode_id,
            "seed":seeds[index],
            "window_count":int(sample_counts.get(index,0))}
        for index,episode_id in enumerate(episode_ids)]
    if sum(row["window_count"] for row in per_episode)!=len(dataset):
        raise RuntimeError("per-episode window counts do not sum to dataset length")
    result={
        "split":dataset.split,
        "episode_count":len(episode_ids),
        "episode_ids":episode_ids,
        "seeds":seeds,
        "window_count":len(dataset),
        "windows_per_episode":per_episode,
        "window_boundary_semantics":
            "every sample stores one episode_index and never spans episodes",
        "episode_id_filter":dataset.episode_id_filter,
        "dataset_identity":dataset.dataset_identity,
        "rgb_camera":dataset.camera,
        "policy_hz":dataset.timing.policy_hz,
        "observation_horizon":dataset.timing.observation_horizon,
        "history_span_s":(
            (dataset.timing.observation_horizon-1)
            /dataset.timing.policy_hz),
        "history_boundary_padding":"repeat_first_causal_observation",
        "sampling_protocol":dataset.timing.sampling_protocol,
        "action_representation":dataset.action_representation,
        "observation_representation":dataset.observation_representation,
        "numeric_labels_inspected":bool(include_numeric)}
    if len(dataset) and include_numeric:
        rows=[dataset._numeric_sample(i) for i in range(len(dataset))]
        actions=np.concatenate([row["action"] for row in rows])
        states=np.concatenate([row["agent_pos"] for row in rows])
        tactile_stats=None
        if getattr(dataset,"include_tactile",False):
            pressure_rows=[]; invalid_indices=[]
            for sample_index in range(len(dataset)):
                obs=dataset[sample_index]["obs"]
                pressure=obs["tactile"].numpy()
                valid=obs["tactile_valid"].numpy().astype(bool)
                if np.any(valid):
                    pressure_rows.append(pressure[valid].reshape(-1))
                if np.any(~valid):
                    invalid_indices.append(sample_index)
            valid_pressure=(np.concatenate(pressure_rows)
                            if pressure_rows else np.empty(0,dtype=np.float32))
            tactile_stats=dict(
                shape=[2,16,16],dtype="float32",units="Pa",
                invalid_window_count=len(invalid_indices),
                invalid_window_indices=invalid_indices,
                valid_value_count=int(valid_pressure.size),
                minimum=(None if not valid_pressure.size else float(valid_pressure.min())),
                maximum=(None if not valid_pressure.size else float(valid_pressure.max())),
                mean=(None if not valid_pressure.size else float(valid_pressure.mean())))
        first=rows[0]
        last=rows[-1]
        offset=int(dataset.timing.observation_horizon)-1
        if not np.isclose(
                first["action_query_timestamp"][offset],
                first["timestamp"][-1]):
            raise RuntimeError(
                "first executable action is not aligned to decision time")
        result.update(
            action_shape=list(rows[0]["action"].shape),
            agent_pos_shape=list(rows[0]["agent_pos"].shape),
            action_min=actions.min(axis=0).tolist(),
            action_max=actions.max(axis=0).tolist(),
            agent_pos_min=states.min(axis=0).tolist(),
            agent_pos_max=states.max(axis=0).tolist(),
            tactile=tactile_stats,
            first_history_timestamps=first["timestamp"].tolist(),
            first_history_source_indices=(
                first["state_source_indices"].tolist()),
            last_history_timestamps=last["timestamp"].tolist(),
            last_history_source_indices=(
                last["state_source_indices"].tolist()),
            first_action_query_timestamps=(
                first["action_query_timestamp"].tolist()),
            executable_action_offset=offset,
            executable_action_time_s=float(
                first["action_query_timestamp"][offset]),
            decision_time_s=float(first["timestamp"][-1]),
            finite=bool(
                np.isfinite(actions).all() and np.isfinite(states).all()),
            rgb_streams_valid=all(
                dataset.camera in item["cameras"]
                and item["cameras"][dataset.camera]["camera_dir"] is not None
                and len(item["cameras"][dataset.camera]["rgb_timestamps"])>0
                for item in dataset.base.episodes))
    return result


def _training_budget(cfg, train_dataset):
    from torch.utils.data import DataLoader

    loader_kwargs=OmegaConf.to_container(cfg.dataloader,resolve=True)
    loader=DataLoader(train_dataset,**loader_kwargs)
    batches=len(loader)
    accumulation=int(cfg.training.gradient_accumulate_every)
    if accumulation!=1:
        raise ValueError(
            "official complete-epoch preflight currently requires "
            "gradient_accumulate_every=1 to match optimizer/global_step semantics")
    epochs=int(cfg.training.num_epochs)
    if epochs<1:
        raise ValueError("training.num_epochs must be positive")
    return {
        "batch_size":int(cfg.dataloader.batch_size),
        "shuffle":bool(cfg.dataloader.shuffle),
        "dataloader_batches_per_epoch":batches,
        "gradient_accumulation":accumulation,
        "optimizer_updates_per_complete_epoch":batches,
        "configured_complete_epochs":epochs,
        "configured_target_global_step":batches*epochs,
        "target_global_step_24_complete_epochs":batches*24,
        "global_step_semantics":
            "pinned workspace increments once per batch; accumulation=1 "
            "therefore equals optimizer updates"}


def _model_summary(workspace):
    model=workspace.model
    crop_modules=[
        {
            "name":name,
            "class":type(module).__name__,
            "input_shape":list(module.input_shape),
            "crop_shape":[int(module.crop_height),int(module.crop_width)],
            "num_crops":int(module.num_crops)}
        for name,module in model.named_modules()
        if "croprandomizer" in type(module).__name__.lower()]
    if not crop_modules:
        raise RuntimeError("official model has no CropRandomizer")
    obs_feature_dim=getattr(model,"obs_feature_dim",None)
    n_obs_steps=int(workspace.cfg.n_obs_steps)
    return {
        "model_class":type(model).__name__,
        "parameter_count":int(sum(
            parameter.numel() for parameter in model.parameters())),
        "trainable_parameter_count":int(sum(
            parameter.numel() for parameter in model.parameters()
            if parameter.requires_grad)),
        "n_obs_steps":n_obs_steps,
        "single_observation_feature_dim":(
            None if obs_feature_dim is None else int(obs_feature_dim)),
        "global_condition_dim":(
            None if obs_feature_dim is None
            else int(obs_feature_dim)*n_obs_steps),
        "crop_modules":crop_modules}


def _check_expected_counts(cfg, reports):
    contract=cfg.get("contactbench_contract",{})
    expected={
        "train":contract.get("expected_train_episode_count"),
        "validation":contract.get("expected_validation_episode_count")}
    for split,count in expected.items():
        if count is not None and reports[split]["episode_count"]!=int(count):
            raise ValueError(
                f"{split} split contains {reports[split]['episode_count']} "
                f"episodes, expected {int(count)}")
    return {
        split:None if count is None else int(count)
        for split,count in expected.items()}


def main(argv=None):
    parser=argparse.ArgumentParser(
        description="Audit official DP data and exact complete-epoch budget")
    parser.add_argument("--config",required=True)
    args=parser.parse_args(argv)
    cfg=OmegaConf.load(args.config)
    OmegaConf.resolve(cfg)

    datasets={
        split:instantiate(cfg.task.dataset,split=split)
        for split in ("train","validation","test")}
    reports={
        split:_summary(dataset,include_numeric=(split!="test"))
        for split,dataset in datasets.items()}
    id_sets={
        split:set(report["episode_ids"])
        for split,report in reports.items()}
    leakage={
        "train_validation":sorted(id_sets["train"]&id_sets["validation"]),
        "train_test":sorted(id_sets["train"]&id_sets["test"]),
        "validation_test":sorted(
            id_sets["validation"]&id_sets["test"])}
    if any(leakage.values()):
        raise RuntimeError(f"episode leakage detected: {leakage}")

    train=datasets["train"]
    if train.episode_id_filter is not None and len(train.episode_paths)>1:
        raise RuntimeError(
            "multi-episode dataset unexpectedly has an episode filter")
    expected_counts=_check_expected_counts(cfg,reports)
    if (expected_counts["train"] is not None
            and expected_counts["train"]>1
            and train.episode_id_filter is not None):
        raise RuntimeError(
            "multi-episode preset must explicitly disable episode filtering")

    normalizer=train.get_normalizer()
    normalizer_state=normalizer.state_dict()
    for name,value in normalizer_state.items():
        if not np.isfinite(value.detach().cpu().numpy()).all():
            raise ValueError(f"normalizer state {name} is non-finite")

    from .official import workspace_from_yaml
    workspace=workspace_from_yaml(args.config)
    result={
        "splits":reports,
        "leakage":leakage,
        "expected_episode_counts":expected_counts,
        "normalizer":{
            "source_split":"train",
            "source_episode_ids":reports["train"]["episode_ids"],
            "source_dataset_identity":train.dataset_identity,
            "validation_or_test_used":False,
            "state_keys":sorted(normalizer_state)},
        "training":_training_budget(cfg,train),
        "model":_model_summary(workspace),
        "protocol":{
            "action_representation":train.action_representation,
            "observation_representation":train.observation_representation,
            "sampling_protocol":train.timing.sampling_protocol,
            "resume":bool(cfg.training.resume),
            "training_seed":int(cfg.training.seed)},
        "episode_filter_isolation":{
            "configured_episode_id":cfg.task.dataset.get("episode_id"),
            "environment_TB_DP_EPISODE_ID_present":
                "TB_DP_EPISODE_ID" in os.environ,
            "semantics":(
                "explicit null disables filtering; residual environment "
                "variables are not referenced by this preset")}}
    print(json.dumps(result,indent=2,allow_nan=False))
    return 0


if __name__=="__main__":
    raise SystemExit(main())
