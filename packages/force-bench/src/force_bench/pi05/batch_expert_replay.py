"""Serial, process-isolated multi-episode Allen Key expert replay."""
from __future__ import annotations
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

MODES=(
    "expert_world_target_12hz","pi05_expert_relative_12hz",
    "pi05_expert_reference_anchor_12hz","expert_world_target_24hz",
    "pi05_expert_relative_24hz","pi05_expert_reference_anchor_24hz")
VERSION="r2_d8_v2"
REQUIRED=("summary.json","actions.jsonl","allen_key_physics_60hz.npz",
          "allen_key_policy_evidence.json")


def _load_manifest(data,manifest,seeds):
    payload=json.loads(Path(manifest).read_text())
    if payload.get("version")!=1:
        raise ValueError("split manifest version must be 1")
    requested=[int(x) for x in seeds]
    if any(x==35 for x in requested):
        raise ValueError("Seed35 is sealed and must not be read")
    if any(x<26 or x>34 for x in requested):
        raise ValueError("batch replay only permits Seed26..34")
    found={}
    for split in ("train","validation"):
        for entry in payload.get("splits",{}).get(split,[]):
            seed=int(entry["seed"])
            if seed in requested:
                if seed in found:
                    raise ValueError(f"duplicate seed {seed} in manifest")
                found[seed]=(split,(Path(data)/entry["path"]).resolve(),
                             str(entry["episode_id"]))
    missing=sorted(set(requested)-set(found))
    if missing:
        raise ValueError(f"requested seeds absent from train/validation: {missing}")
    return found


def _mode_hz(mode):
    if mode.endswith("_24hz"):
        return 24
    if mode.endswith("_12hz"):
        return 12
    raise ValueError(f"mode has no frequency contract: {mode}")


def _effective(mode,args):
    if mode in ("expert_world_target_12hz","expert_world_target_24hz"):
        return dict(prediction_horizon=16,execution_horizon=1,
                    observation_horizon=args.observation_horizon)
    return dict(prediction_horizon=args.prediction_horizon,
                execution_horizon=args.execution_horizon,
                observation_horizon=args.observation_horizon)


def _contract(seed,split,episode,episode_id,mode,args):
    return dict(
        version=VERSION,seed=int(seed),split=split,episode_path=str(episode),
        episode_id=episode_id,mode=mode,policy_hz=_mode_hz(mode),physics_hz=60,
        sampling_protocol=args.sampling_protocol,strict_qa=bool(args.strict_qa),
        post_policy_probe=bool(args.post_policy_probe),
        geometry_qa=bool(args.geometry_qa),**_effective(mode,args))


def _complete(path,contract):
    cfg=path/"batch_run_config.json"
    if not cfg.exists() or any(not (path/name).exists() for name in REQUIRED):
        return False,"incomplete_output"
    saved=json.loads(cfg.read_text())
    if saved!=contract:
        return False,"incompatible_config"
    summary=json.loads((path/"summary.json").read_text())
    required=("mode","prediction_horizon","execution_horizon",
              "attempted_actions","successful_actions","failed_actions",
              "physics_steps","evaluation")
    if any(key not in summary for key in required):
        return False,"incomplete_output"
    strict=summary["evaluation"].get("strict_success")
    if strict is True:
        status="strict_pass"
    elif summary.get("terminated") or summary.get("truncated"):
        status="terminated_early"
    else:
        status="complete_strict_fail"
    return True,status


def _parse_import(value):
    seed,mode,path=value.split(":",2)
    if mode not in MODES:
        raise ValueError(f"unsupported imported mode {mode}")
    return int(seed),mode,Path(path).resolve()


def _identity(entry):
    return tuple(entry.get(key) for key in (
        "seed","mode","policy_hz","prediction_horizon","execution_horizon",
        "observation_horizon","sampling_protocol","episode_id"))


def _upsert(entries,entry):
    identity=_identity(entry)
    entries[:]=[old for old in entries if _identity(old)!=identity]
    entries.append(entry)


def _write_manifest(root,entries):
    (root/"batch_manifest.json").write_text(
        json.dumps({"version":VERSION,"entries":entries},indent=2,
                   allow_nan=False)+"\n")


def main(argv=None):
    p=argparse.ArgumentParser()
    p.add_argument("--data",required=True)
    p.add_argument("--split-manifest",required=True)
    p.add_argument("--seeds",type=int,nargs="+",required=True)
    p.add_argument("--modes",nargs="+",choices=MODES,required=True)
    p.add_argument("--output",required=True)
    p.add_argument("--prediction-horizon",type=int,default=32)
    p.add_argument("--execution-horizon",type=int,default=8)
    p.add_argument("--observation-horizon",type=int,default=1)
    p.add_argument("--sampling-protocol",
                   choices=("causal_v1_strict","causal_v2_tolerant"),
                   default="causal_v2_tolerant")
    p.add_argument("--strict-qa",action="store_true")
    p.add_argument("--post-policy-probe",action="store_true")
    p.add_argument("--geometry-qa",action="store_true")
    p.add_argument("--resume",action="store_true")
    p.add_argument("--import-result",action="append",default=[],
                   metavar="SEED:MODE:PATH")
    p.add_argument("--allow-unverified-import",action="store_true")
    a=p.parse_args(argv)
    if (a.prediction_horizon,a.execution_horizon,a.observation_horizon)!=(32,8,1):
        raise ValueError("pi0.5 relative protocols require H32/E8/O1")
    episodes=_load_manifest(a.data,a.split_manifest,a.seeds)
    parsed_imports=[_parse_import(value) for value in a.import_result]
    imports={(seed,mode):path for seed,mode,path in parsed_imports}
    if len(imports)!=len(parsed_imports):
        raise ValueError("duplicate --import-result seed/mode pair")
    root=Path(a.output)
    root.mkdir(parents=True,exist_ok=True)
    manifest_path=root/"batch_manifest.json"
    if manifest_path.exists():
        payload=json.loads(manifest_path.read_text())
        if payload.get("version") not in ("r2_d_v1",VERSION):
            raise ValueError("incompatible batch manifest version")
        entries=list(payload.get("entries",[]))
    else:
        entries=[]

    for seed in a.seeds:
        split,episode,episode_id=episodes[int(seed)]
        for mode in a.modes:
            contract=_contract(seed,split,episode,episode_id,mode,a)
            output=root/f"seed_{seed}"/mode
            imported=imports.get((int(seed),mode))
            if imported is not None:
                if not a.allow_unverified_import:
                    raise ValueError(
                        "explicit imports require --allow-unverified-import")
                missing=[name for name in REQUIRED if not (imported/name).exists()]
                if missing:
                    raise ValueError(f"import {imported} misses {missing}")
                summary=json.loads((imported/"summary.json").read_text())
                effective=_effective(mode,a)
                if (summary.get("mode")!=mode or
                    summary.get("prediction_horizon")!=effective["prediction_horizon"] or
                    summary.get("execution_horizon")!=effective["execution_horizon"] or
                    int(summary.get("policy_hz",_mode_hz(mode)))!=_mode_hz(mode)):
                    raise ValueError(f"import {imported} protocol does not match")
                _upsert(entries,{**contract,"result_path":str(imported),
                    "result_source":"imported_unverified_code_identity",
                    "run_status":"complete_unverified"})
                _write_manifest(root,entries)
                continue

            valid,status=_complete(output,contract)
            if a.resume and valid:
                _upsert(entries,{**contract,"result_path":str(output),
                                "result_source":"resumed","run_status":status})
                _write_manifest(root,entries)
                continue
            if a.resume and output.exists() and status=="incompatible_config":
                raise RuntimeError(
                    f"{output}: incompatible existing run; refusing reuse")
            if output.exists() and not valid:
                archived=output.with_name(
                    output.name+f".incomplete-{int(time.time())}")
                output.rename(archived)
            output.mkdir(parents=True,exist_ok=True)
            (output/"batch_run_config.json").write_text(
                json.dumps(contract,indent=2,allow_nan=False)+"\n")
            effective=_effective(mode,a)
            command=[
                sys.executable,"-u","-m",
                "force_bench.policy.replay_allen_key",str(episode),
                "--mode",mode,
                "--prediction-horizon",str(effective["prediction_horizon"]),
                "--execution-horizon",str(effective["execution_horizon"]),
                "--observation-horizon",str(effective["observation_horizon"]),
                "--sampling-protocol",a.sampling_protocol,
                "--diagnostics-dir",str(output)]
            for flag,enabled in (
                    ("--strict-qa",a.strict_qa),
                    ("--post-policy-probe",a.post_policy_probe),
                    ("--geometry-qa",a.geometry_qa)):
                if enabled:
                    command.append(flag)
            with (output/"replay.log").open("w",encoding="utf-8") as log:
                result=subprocess.run(
                    command,stdout=log,stderr=subprocess.STDOUT,check=False)
            valid,status=_complete(output,contract)
            run_status=(status if valid and result.returncode==0
                        else "runtime_error" if result.returncode!=0
                        else "incomplete_output")
            _upsert(entries,{**contract,"result_path":str(output),
                "result_source":"executed","run_status":run_status,
                "returncode":result.returncode})
            _write_manifest(root,entries)

    failed=[entry for entry in entries if entry.get("run_status") in (
        "runtime_error","incomplete_output","terminated_early")]
    _write_manifest(root,entries)
    (root/"failed_runs.json").write_text(
        json.dumps(failed,indent=2,allow_nan=False)+"\n")
    from force_bench.pi05.analyze_expert_replay import analyze_batch
    analyze_batch(root,entries)
    return 0 if not failed else 1


if __name__=="__main__":
    raise SystemExit(main())
