#!/usr/bin/env python3
"""Check the single-command pipeline on small synthetic CPU data."""
import argparse
import csv
from copy import deepcopy
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from run_experiments import PAPER_CONFIG


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work_dir", type=Path, help="Optional empty directory to retain synthetic outputs.")
    args = parser.parse_args()
    temporary = tempfile.TemporaryDirectory(prefix="refer_smoke_") if args.work_dir is None else None
    work = Path(temporary.name) if temporary else args.work_dir.expanduser().resolve()
    data = work / "data/Alameda"
    data.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(2025)
    samples = []
    for index in range(12):
        x = rng.normal(0, .4, (12, 521, 3)).astype(np.float32)
        y = x[-1:, :, :1] + rng.normal(0, .12, (12, 521, 1)).astype(np.float32)
        samples.append({
            "x_data": x, "y_data": y,
            "incident_features": {"Incident Time": float(index), "Description": index % 3, "Type": index % 2, "Holiday": 0},
            "incident_position": index % 521,
            "incident_distances": rng.uniform(.05, 1, (521, 2)).astype(np.float32),
        })
    np.save(data / "incident_all.npy", np.asarray(samples, dtype=object))
    np.save(data / "adj_matrix.npy", np.eye(521, dtype=np.float32))
    np.savez(data / "incident_stats.npz", mean=np.array(40., np.float32), std=np.array(10., np.float32))
    for name in ("desc_mapping.json", "type_mapping.json"):
        (data / name).write_text("{}")
    with (data / "sensors.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["Sensor Type", "Surface", "Roadway Use", "Road Width", "Design Speed Limit"])
        writer.writerows([["sensor", "paved", "highway", 3.5, 65] for unused in range(521)])
    recipe = deepcopy(PAPER_CONFIG)
    recipe["recipe_id"] = "synthetic_cpu_check_only"
    recipe["common"].update(base_layers=1, event_dim=8, mstf_hidden=8)
    recipe["datasets"]["Alameda"].update(base_hidden=8, memory_batch_size=2, fusion_batch_size=2)
    for stage in ("base", "refiner", "fusion"):
        recipe[stage].update(bs=2, max_epochs=1, patience=1)
    recipe["retriever"].update(epochs=2, batch_size=4, steps_per_epoch=1, eval_every=1, patience=1, hidden_dim=8, embed_dim=4)
    config = work / "smoke_recipe.json"
    config.write_text(json.dumps(recipe, indent=2))
    print("Synthetic CPU integration check; these are not benchmark results.", flush=True)
    command = [
        sys.executable, str(ROOT / "run_experiments.py"), "--dataset", "Alameda", "--seed", "2025",
        "--device", "cpu", "--config", str(config), "--data-root", str(data.parent),
        "--output-root", str(work / "outputs"),
    ]
    with (work / "pipeline.log").open("w") as handle:
        result = subprocess.run(command, cwd=ROOT, stdout=handle, stderr=subprocess.STDOUT)
    if result.returncode:
        print((work / "pipeline.log").read_text()[-12000:])
        raise RuntimeError("Synthetic check failed: " + str(work / "pipeline.log"))
    summary = json.loads((work / "outputs/summary.json").read_text())
    assert summary[0]["n_seeds"] == 1
    print("PASS: data preparation, training, memory, RSR, automatic test and CSV summary.", flush=True)
    if temporary:
        temporary.cleanup()
    else:
        print("Synthetic outputs: " + str(work), flush=True)


if __name__ == "__main__":
    main()

