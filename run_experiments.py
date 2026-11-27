#!/usr/bin/env python3
"""Run one ReFER experiment or the complete three-dataset, three-seed recipe.

    python run_experiments.py --dataset Alameda --seed 2024 --device cuda:0
    python run_experiments.py --all --device cuda:0
"""
from __future__ import annotations

import argparse
import csv
from copy import deepcopy
from datetime import datetime
import hashlib
import json
from pathlib import Path
import shlex
import statistics
import subprocess
import sys

ROOT = Path(__file__).resolve().parent

# Complete settings for the paper's three-dataset, three-seed experiments.
PAPER_CONFIG = {'recipe_id': 'refer_main_table_rsr_v2_t005_k16',
 'datasets': {'Alameda': {'num_nodes': 521,
                          'base_hidden': 96,
                          'graph_steps': 2,
                          'memory_batch_size': 48,
                          'fusion_batch_size': 48},
              'Contra_Costa': {'num_nodes': 496,
                               'base_hidden': 128,
                               'graph_steps': 3,
                               'memory_batch_size': 48,
                               'fusion_batch_size': 48},
              'Orange': {'num_nodes': 990,
                         'base_hidden': 128,
                         'graph_steps': 3,
                         'memory_batch_size': 24,
                         'fusion_batch_size': 24}},
 'seeds': [2024, 2025, 2026],
 'common': {'incident': True,
            'use_sensor_info': True,
            'seq_len': 12,
            'horizon': 12,
            'input_dim': 3,
            'output_dim': 1,
            'num_feat': 1,
            'base_layers': 6,
            'temporal_kernel': 3,
            'dropout': 0.1,
            'event_dim': 96,
            'event_max_delta': 3.0,
            'event_init_scale': 0.05,
            'mstf_hidden': 64,
            'mstf_dropout': 0.1,
            'mstf_max_delta': 0.1,
            'mstf_init_scale': 0.005,
            'mstf_use_gate': True},
 'base': {'bs': 64,
          'max_epochs': 150,
          'patience': 30,
          'lrate': 0.0005,
          'wdecay': 1e-05,
          'cl_epoch': 3,
          'warm_epoch': 30,
          'clip_grad_value': 5.0},
 'refiner': {'bs': 64,
             'max_epochs': 40,
             'patience': 10,
             'lrate': 5e-05,
             'wdecay': 1e-05,
             'cl_epoch': 3,
             'warm_epoch': 30,
             'clip_grad_value': 5.0,
             'use_mstf': True,
             'freeze_base_for_mstf': True},
 'memory': {'use_mstf': True,
            'state_forecast_retrieval': True,
            'sr_key_weight': 0.7,
            'memory_smooth': True,
            'memory_smooth_kernel': 3,
            'memory_smooth_alpha': 0.5},
 'retriever': {'hidden_dim': 128,
               'embed_dim': 64,
               'dropout': 0.05,
               'epochs': 200,
               'batch_size': 512,
               'steps_per_epoch': 30,
               'lr': 0.0005,
               'weight_decay': 0.0001,
               'student_temp': 0.07,
               'response_temp': 0.05,
               'hard_topk': 16,
               'rank_topk': 8,
               'rank_margin': 0.1,
               'rank_weight': 0.25,
               'val_ratio': 0.1,
               'eval_every': 5,
               'patience': 8,
               'retrieval_k': 3,
               'input_clip': 8.0,
               'eval_query_chunk': 256,
               'print_every': 5,
               'refit_full': True},
 'fusion': {'max_epochs': 30,
            'patience': 8,
            'lrate': 0.0001,
            'wdecay': 1e-05,
            'cl_epoch': 3,
            'warm_epoch': 30,
            'clip_grad_value': 5.0,
            'use_mstf': True,
            'use_rag': True,
            'state_forecast_retrieval': True,
            'response_supervised_retrieval': True,
            'sr_key_weight': 0.7,
            'rag_k': 3,
            'rag_temp': 0.01,
            'memory_gate_hidden': 64,
            'memory_gate_dropout': 0.1,
            'memory_gate_init': 0.05,
            'memory_gate_max': 0.3,
            'freeze_base_for_residual_correction': True,
            'exclude_self_retrieval': False,
            'memory_self_sim_threshold': 0.9999}}


def save_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")
    temporary.replace(path)


def cli_options(values):
    result = []
    for key, value in values.items():
        if isinstance(value, bool):
            if value:
                result.append("--" + key)
            continue
        if value is not None:
            result.extend(["--" + key, str(value)])
    return result


def run_command(command, log):
    print("[COMMAND] " + shlex.join(command), flush=True)
    with log.open("w", encoding="utf-8") as handle:
        process = subprocess.Popen(
            command, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, bufsize=1,
        )
        try:
            for line in process.stdout:
                handle.write(line)
                handle.flush()
                print(line, end="", flush=True)
            code = process.wait()
        except BaseException:
            process.terminate()
            try:
                process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
            raise
    if code:
        raise RuntimeError("Command failed (exit %d). See %s" % (code, log))


def train_flags(recipe, dataset, seed, data_dir, device):
    settings = recipe["datasets"][dataset]
    architecture = {key: settings[key] for key in ("base_hidden", "graph_steps")}
    return {
        **recipe["common"], **architecture,
        "dataset": dataset, "seed": seed, "device": device,
        "data_path_override": str(data_dir),
    }


def run_job(recipe, dataset, seed, options):
    data_dir = options.data_root / dataset
    common = train_flags(recipe, dataset, seed, data_dir, options.device)
    job = options.output_root / dataset / ("seed" + str(seed))
    identity = {"recipe": recipe, "dataset": dataset, "seed": seed, "data_directory": str(data_dir)}
    fingerprint = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    state_file = job / "progress.json"
    if state_file.exists():
        state = json.loads(state_file.read_text())
        if state.get("fingerprint") != fingerprint:
            raise RuntimeError("Existing job has different settings/data. Choose another --output-root: " + str(job))
        if not options.resume and not options.dry_run:
            raise RuntimeError("Job directory already exists. Use --resume or another --output-root: " + str(job))
    else:
        state = {"fingerprint": fingerprint, "recipe_id": recipe.get("recipe_id"), "dataset": dataset,
                 "seed": seed, "stages": {}, "started_at": datetime.now().astimezone().isoformat()}
    if not options.dry_run:
        job.mkdir(parents=True, exist_ok=True)
        save_json(job / "recipe.json", identity)
    print("\n[JOB] %s seed=%d | %s" % (dataset, seed, job), flush=True)

    def component(name, entry, values, expected):
        previous = state["stages"].get(name, {})
        if options.resume and previous.get("status") == "complete":
            directory = Path(previous["directory"])
            if all((directory / name).is_file() for name in expected):
                print("[REUSE] " + str(directory), flush=True)
                return directory
            raise RuntimeError("A completed component is missing files: " + str(directory))
        previous_attempts = list((job / name).glob("attempt_*")) if (job / name).is_dir() else []
        attempt = 1 + max((int(p.name.split("_")[-1]) for p in previous_attempts), default=0)
        directory = job / name / ("attempt_%03d" % attempt)
        values = dict(values)
        if entry == "refer_pipeline.train":
            values["output_dir"] = str(directory)
        else:
            values["memory_out"] = str(directory / expected[0])
        command = [sys.executable, "-u", "-m", entry, *cli_options(values)]
        if options.dry_run:
            print("[PLAN %s] %s" % (name, shlex.join(command)), flush=True)
            return directory
        directory.mkdir(parents=True, exist_ok=False)
        state["stages"][name] = {"status": "running", "directory": str(directory), "command": command}
        save_json(state_file, state)
        try:
            run_command(command, directory / "console.log")
            for filename in expected:
                if not (directory / filename).is_file():
                    raise RuntimeError("Component did not create " + str(directory / filename))
        except BaseException as error:
            state["stages"][name]["status"] = "interrupted" if isinstance(error, KeyboardInterrupt) else "failed"
            state["stages"][name]["error"] = str(error)
            save_json(state_file, state)
            raise
        state["stages"][name]["status"] = "complete"
        save_json(state_file, state)
        return directory

    checkpoint = "final_model_s%d.pt" % seed
    metrics_name = "metrics_s%d.json" % seed
    settings = recipe["datasets"][dataset]
    base = component("base", "refer_pipeline.train",
                     {**common, **recipe["base"], "model_name": "refer_base"},
                     [checkpoint, metrics_name])
    refiner = component("refiner", "refer_pipeline.train",
                        {**common, **recipe["refiner"], "model_name": "refer_base",
                         "init_ckpt_path": str(base / checkpoint)}, [checkpoint, metrics_name])
    memory = component("memory", "refer_pipeline.build_event_memory",
                       {**common, **recipe["memory"], "bs": settings["memory_batch_size"],
                        "ckpt_path": str(refiner / checkpoint)}, ["event_memory.npz"])
    retriever = component("retriever", "refer_pipeline.train_response_retriever",
                          {**recipe["retriever"], "device": options.device, "seed": seed,
                           "memory_in": str(memory / "event_memory.npz")}, ["event_memory_rsr.npz"])
    fusion = component("fusion", "refer_pipeline.train",
                       {**common, **recipe["fusion"], "model_name": "refer",
                        "bs": settings["fusion_batch_size"], "init_ckpt_path": str(refiner / checkpoint),
                        "memory_path": str(retriever / "event_memory_rsr.npz")}, [checkpoint, metrics_name])
    if options.dry_run:
        return None
    metrics = json.loads((fusion / metrics_name).read_text())
    result = {"dataset": dataset, "seed": seed, "metrics": metrics,
              "checkpoint": str(fusion / checkpoint), "memory": str(retriever / "event_memory_rsr.npz"),
              "recipe_id": recipe.get("recipe_id")}
    save_json(job / "result.json", result)
    print("[COMPLETE] %s seed=%d MAE=%.6f RMSE=%.6f MAPE=%.4f%%" %
          (dataset, seed, metrics["mae"], metrics["rmse"], 100 * metrics["mape"]), flush=True)
    return result


def summarize(results, output_root):
    records = []
    for result in results:
        m = result["metrics"]
        values = {"dataset": result["dataset"], "seed": result["seed"], "mae": m["mae"],
                  "rmse": m["rmse"], "mape_percent": 100 * m["mape"]}
        for horizon in (3, 6, 12):
            for metric in ("mae", "rmse", "mape"):
                series = m["horizon_" + metric]
                if len(series) >= horizon:
                    values["h%d_%s%s" % (horizon, metric, "_percent" if metric == "mape" else "")] = (
                        series[horizon - 1] * (100 if metric == "mape" else 1))
        records.append(values)
    save_json(output_root / "results.json", results)
    with (output_root / "results.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    summaries = []
    for dataset in dict.fromkeys(x["dataset"] for x in records):
        rows = [x for x in records if x["dataset"] == dataset]
        row = {"dataset": dataset, "n_seeds": len(rows), "seeds": [x["seed"] for x in rows]}
        for metric in records[0]:
            if metric in ("dataset", "seed"):
                continue
            vals = [x[metric] for x in rows]
            row[metric + "_mean"] = statistics.mean(vals)
            row[metric + "_std"] = statistics.stdev(vals) if len(vals) > 1 else None
        summaries.append(row)
    save_json(output_root / "summary.json", summaries)
    with (output_root / "summary.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summaries[0]))
        writer.writeheader()
        writer.writerows(summaries)
    print("[RESULTS] " + str(output_root / "summary.csv"), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", choices=("Alameda", "Contra_Costa", "Orange"), default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--all", action="store_true", help="Run all three datasets and all three paper seeds.")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--data-root", type=Path, default=ROOT / "data/xtraffic")
    parser.add_argument("--output-root", type=Path, default=ROOT / "artifacts/refer_paper")
    parser.add_argument("--config", type=Path, default=None, help="Optional settings override; defaults to PAPER_CONFIG in this script.")
    parser.add_argument("--resume", action="store_true", help="Reuse completed components; restart an interrupted component in a new attempt directory.")
    parser.add_argument("--dry-run", action="store_true", help="Print commands without importing PyTorch, training or creating outputs.")
    options = parser.parse_args()
    if options.all and (options.dataset is not None or options.seed is not None):
        parser.error("--all cannot be combined with --dataset or --seed")
    options.data_root = options.data_root.expanduser().resolve()
    options.output_root = options.output_root.expanduser().resolve()
    recipe = json.loads(options.config.expanduser().read_text()) if options.config else deepcopy(PAPER_CONFIG)
    pairs = [(d, s) for d in recipe["datasets"] for s in recipe["seeds"]] if options.all else [
        (options.dataset or "Alameda", options.seed if options.seed is not None else 2024)]
    if not options.dry_run:
        # Prepare missing splits once, using upstream order and normalization.
        for dataset in dict.fromkeys(d for d, unused in pairs):
            directory = options.data_root / dataset
            required = ("incident_all.npy", "incident_stats.npz", "adj_matrix.npy", "desc_mapping.json", "type_mapping.json")
            if recipe["common"].get("use_sensor_info", False):
                required += ("sensors.csv",)
            missing = [str(directory / n) for n in required if not (directory / n).is_file()]
            if missing:
                raise FileNotFoundError("Required IGSTGNN/XTraffic files are missing:\n" + "\n".join(missing))
            splits = [directory / ("incident_" + name + ".npy") for name in ("train", "val", "test")]
            if not all(p.is_file() for p in splits):
                if any(p.exists() for p in splits):
                    raise RuntimeError("Only some split files exist. Complete or move these files before running: " + str(directory))
                options.output_root.mkdir(parents=True, exist_ok=True)
                run_command([sys.executable, "-u", str(ROOT / "data/xtraffic/prepare_splits.py"),
                             "--dataset", dataset, "--data_root", str(options.data_root)],
                            options.output_root / ("prepare_" + dataset + ".log"))
        options.output_root.mkdir(parents=True, exist_ok=True)
    results = []
    for dataset, seed in pairs:
        result = run_job(recipe, dataset, seed, options)
        if result is not None:
            results.append(result)
            summarize(results, options.output_root)
    if not options.dry_run:
        print("[DONE] Completed %d/%d requested experiments." % (len(results), len(pairs)), flush=True)


if __name__ == "__main__":
    main()

