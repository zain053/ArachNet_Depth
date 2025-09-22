# evaluate.py
"""
Evaluation script (PIL RGB + robust global depth window):
- Loads best (or last) model from the chosen run
- Evaluates on TEST set (uint16 depths) with all metrics
- Computes a robust global [p1..p99] depth window from GT
- Saves results CSV and qualitative visualizations:
    * fixed-range grayscale using that window
    * paper-stretched grayscale (for nice figures)
"""

import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["TF_XLA_FLAGS"] = "--tf_xla_auto_jit=0"

import argparse
import numpy as np
import tensorflow as tf
from PIL import Image, ImageOps

from utils import load_config, ensure_dir, save_test_metrics_csv, to_uint8
from data.nyuv2_loader import make_test_dataset, _decode_depth_test_uint16
from metrics.depth_metrics import mae, rmse, abs_rel, log10_error, silog, delta1, delta2, delta3
from viz import save_triptych_gray, save_triptych_gray_paper
from models.pfms import build_pfms
from models.arachnet_fn import PerPixelBias

# ---- GPU hygiene ----
gpus = tf.config.experimental.list_physical_devices('GPU')
for g in gpus:
    try:
        tf.config.experimental.set_memory_growth(g, True)
    except Exception:
        pass

# ---------- Helpers ----------
def _pick_run_dir(cfg):
    base_out = cfg["logging"]["base_out_dir"]
    exp_name = cfg["logging"]["experiment_name"]
    run_id   = cfg["logging"].get("run_id")

    exp_root = os.path.join(base_out, exp_name)

    if run_id and str(run_id).strip():
        run_dir = os.path.join(exp_root, run_id)
        if not os.path.isdir(run_dir):
            raise FileNotFoundError(f"Run id '{run_id}' not found at {run_dir}")
        print(f"[INFO] Using fixed run_id: {run_id}")
        return run_dir

    if not os.path.isdir(exp_root):
        raise FileNotFoundError(f"No experiment folder found: {exp_root}")

    subdirs = [d for d in os.listdir(exp_root)
               if os.path.isdir(os.path.join(exp_root, d))]
    if not subdirs:
        raise FileNotFoundError(f"No runs found under: {exp_root}")

    subdirs.sort()
    run_dir = os.path.join(exp_root, subdirs[-1])
    print(f"[INFO] Using latest run: {os.path.basename(run_dir)}")
    return run_dir

def find_depth_window(depth_list, h, w, sample=300):
    """
    Compute robust global window [p1..p99] over a subset of test GT depths.
    Returns (d_lo, d_hi) in meters.
    """
    idxs = np.linspace(0, len(depth_list) - 1, num=min(sample, len(depth_list))).astype(int)
    vals = []
    for j in idxs:
        dp = depth_list[j]
        d  = _decode_depth_test_uint16(dp, h, w).numpy()[..., 0]
        d  = d[d > 0]
        if d.size:
            vals.append(d)
    if not vals:
        return 0.0, 10.0
    allv = np.concatenate(vals)
    return float(np.percentile(allv, 1.0)), float(np.percentile(allv, 99.0))

def load_rgb_pil(path, h, w):
    """PIL → RGB → resize → float32 [0,1]. More robust for eval visualization."""
    img = Image.open(path).convert("RGB")
    if img.size != (w, h):
        img = img.resize((w, h), Image.BILINEAR)
    arr = np.asarray(img, dtype=np.float32) / 255.0
    return arr  # HxWx3

def vis_rgb(rgb_u8):
    """Visual-only enhancement for the left panel; no effect on the model."""
    return np.array(ImageOps.autocontrast(Image.fromarray(rgb_u8), cutoff=1), dtype=np.uint8)

def _pick_channel_safe(x, preferred_idx=0):
    """
    x: (H,W,C). If C==1 -> that one. If C>preferred_idx -> pick preferred_idx.
    Else -> pick last available. Always returns (H,W,1).
    """
    x = tf.convert_to_tensor(x)
    c = tf.shape(x)[-1]
    idx = tf.minimum(preferred_idx, tf.maximum(c - 1, 0))
    return x[..., idx:idx+1]

def _pfms_as_1ch(pfms_list):
    """
    Accept PFMs where each map may be (H,W,1) or (H,W,3).
    Returns five (H,W,1) tensors for ArachNet:
      - LD: ch0 (or the only one)
      - CF: prefer 'mag' at ch2 if present; else last/only
      - B1/B2/B3: ch0 (or the only one)
    """
    ld, cf, b1, b2, b3 = pfms_list
    ld1 = _pick_channel_safe(ld, preferred_idx=0)
    cf1 = _pick_channel_safe(cf, preferred_idx=2)   # want magnitude if available
    b11 = _pick_channel_safe(b1, preferred_idx=0)
    b21 = _pick_channel_safe(b2, preferred_idx=0)
    b31 = _pick_channel_safe(b3, preferred_idx=0)
    return [ld1, cf1, b11, b21, b31]

# ---------- Main ----------
def main(cfg_path):
    cfg = load_config(cfg_path)
    h = int(cfg["data"]["height"]); w = int(cfg["data"]["width"])
    max_depth = float(cfg["data"].get("max_depth", 10.0))

    run_dir = _pick_run_dir(cfg)
    ckpt_dir = os.path.join(run_dir, "checkpoints")
    logs_dir = os.path.join(run_dir, "logs"); ensure_dir(logs_dir)
    q_dir    = os.path.join(run_dir, "qualitative"); ensure_dir(q_dir)

    # Load checkpoint (prefer best)
    ckpt_best = os.path.join(ckpt_dir, "best_model.keras")
    ckpt_last = os.path.join(ckpt_dir, "last_model.keras")
    ckpt = ckpt_best if os.path.exists(ckpt_best) else ckpt_last
    if not os.path.exists(ckpt):
        raise FileNotFoundError(f"No checkpoint found in {ckpt_dir}")
    print(f"[INFO] Loading checkpoint: {ckpt}")

    model = tf.keras.models.load_model(
        ckpt,
        custom_objects={
            "PerPixelBias": PerPixelBias,
            'mae': mae, 'rmse': rmse, 'abs_rel': abs_rel,
            'log10_error': log10_error, 'silog': silog,
            'delta1': delta1, 'delta2': delta2, 'delta3': delta3
        }
    )

    # Test dataset (for metrics aggregation only)
    test_batch = int(cfg["eval"].get("batch", 8))
    test_ds, rgb_list, depth_list = make_test_dataset(
        cfg["data"]["test_dir"], h, w, batch=test_batch, max_depth=max_depth
    )
    if len(rgb_list) == 0:
        raise RuntimeError("Test set is empty — check config.data.test_dir")

    # Evaluate metrics
    print("[INFO] Evaluating on test set...")
    res = model.evaluate(test_ds, return_dict=True, verbose=1)
    print("[INFO] Test metrics:", res)
    save_test_metrics_csv(res, os.path.join(logs_dir, "test_results.csv"))

    # Compute robust global fixed window once
    d_lo, d_hi = find_depth_window(depth_list, h, w, sample=300)
    print(f"[INFO] Using fixed depth window for viz: [{d_lo:.2f}..{d_hi:.2f}] m")

    # Qualitative sampling
    n_save = int(cfg["eval"].get("n_qualitative", 20))
    step = max(1, len(rgb_list) // max(1, n_save))
    sel = list(range(0, len(rgb_list), step))[:n_save]
    print(f"[INFO] Saving {len(sel)} qualitative samples to: {q_dir}")

    for i, idx in enumerate(sel):
        rp, dp = rgb_list[idx], depth_list[idx]

        # RGB for visualization (PIL) + GT depth
        rgb = load_rgb_pil(rp, h, w)                              # HxWx3 float01
        gt  = _decode_depth_test_uint16(dp, h, w, max_depth).numpy()[..., 0]  # HxW (m)

        # Build PFMs exactly like training, then adapt to 1-channel inputs
        pfms_any = build_pfms(tf.convert_to_tensor(rgb))          # list of 5; each may be (H,W,1) or (H,W,3)
        pfms1 = _pfms_as_1ch(pfms_any)                            # list of 5, each (H,W,1)
        pfms1 = [p[None, ...] for p in pfms1]                     # add batch dim

        pred = model.predict(pfms1, verbose=0)[0, ..., 0]         # HxW

        # Save a raw RGB snapshot (sanity)
        rgb_u8  = to_uint8(rgb)
        # Image.fromarray(rgb_u8).save(os.path.join(q_dir, f"s{i+1:02d}_rgb_raw.png"))

        # Use autocontrasted RGB for nicer panels (left block only)
        rgb_vis = vis_rgb(rgb_u8)

        # Fixed-range grayscale using robust global window
        # save_triptych_gray(
        #     rgb_vis, pred, gt,
        #     os.path.join(q_dir, f"s{i+1:02d}.png"),
        #     d_min=d_lo, d_max=d_hi, sep_width=4
        # )

        # Paper-stretched (per-image contrast) for figures
        save_triptych_gray_paper(
            rgb_vis, pred, gt,
            os.path.join(q_dir, f"s{i+1:02d}_paper.png"),
            sep_width=4
        )

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    main(args.config)
