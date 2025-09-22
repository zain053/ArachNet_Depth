# utils.py
"""
Utilities:
- load_config: YAML → dict
- make_run_dir: create (or reuse) run folder (base/exp/run_id_or_timestamp) + subdirs
- save_test_metrics_csv: write dict metrics to CSV
- to_uint8: float[0..1] → uint8
- write_json: small JSON writer
"""

import os, yaml, csv, json, datetime
import numpy as np

def load_config(path):
    with open(path, "r") as f:
        return yaml.safe_load(f)

def ensure_dir(p): os.makedirs(p, exist_ok=True)

def make_run_dir(base_out_dir, experiment_name, run_id=None):
    """
    If run_id is given (non-empty), reuse/create: base/experiment_name/run_id
    Else, create a new timestamped folder: base/experiment_name/YYYYmmdd_HHMMSS
    Also ensures standard subfolders exist.
    """
    if run_id is None or str(run_id).strip() == "":
        run_id = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")

    run_dir = os.path.join(base_out_dir, experiment_name, run_id)
    os.makedirs(run_dir, exist_ok=True)

    for sub in ["checkpoints", "logs", "tb", "qualitative", "splits"]:
        os.makedirs(os.path.join(run_dir, sub), exist_ok=True)

    return run_dir

def save_test_metrics_csv(dct, csv_path):
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["metric", "value"])
        for k, v in dct.items():
            w.writerow([k, float(v)])

def to_uint8(img_float01):
    return (np.clip(img_float01, 0, 1) * 255.0).astype(np.uint8)

def write_json(path, obj):
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)
