# train.py
"""
Training script:
- Creates run dir (fixed run_id if provided)
- Splits train into train/val
- Compiles ArachNet functional model with chosen loss + all depth metrics
- Uses TensorBoard, CSVLogger, ModelCheckpoint (best + per-epoch), EarlyStopping, ReduceLROnPlateau
- Saves last model and split lists for reproducibility
"""

import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

# keep XLA off to reduce peak allocs during compile on smaller GPUs
os.environ["TF_XLA_FLAGS"] = "--tf_xla_auto_jit=0"

import argparse
import tensorflow as tf

# ---- GPU hygiene (memory growth) ----
gpus = tf.config.experimental.list_physical_devices('GPU')
for g in gpus:
    try:
        tf.config.experimental.set_memory_growth(g, True)
    except Exception:
        pass

# (optional) mixed precision for mem/speed gains
# from tensorflow.keras import mixed_precision
# mixed_precision.set_global_policy('mixed_float16')

from utils import load_config, ensure_dir, make_run_dir, write_json
from models.arachnet_fn import build_arachnet
from data.nyuv2_loader import make_train_val_datasets, make_test_dataset
from metrics.depth_metrics import mae, rmse, abs_rel, log10_error, silog, delta1, delta2, delta3

def main(cfg_path):
    cfg = load_config(cfg_path)

    # seeds for reproducibility
    tf.keras.utils.set_random_seed(int(cfg["data"].get("seed", 42)))

    h = int(cfg["data"]["height"]); w = int(cfg["data"]["width"])
    max_depth = float(cfg["data"].get("max_depth", 10.0))
    val_ratio = float(cfg["data"].get("val_ratio", 0.02))
    seed = int(cfg["data"].get("seed", 42))

    batch = int(cfg["train"]["batch"])
    epochs = int(cfg["train"]["epochs"])
    lr = float(cfg["train"].get("lr", 1e-4))
    loss_name = cfg["train"].get("loss", "mse").lower()

    base_out = cfg["logging"]["base_out_dir"]
    exp_name = cfg["logging"]["experiment_name"]
    run_id   = cfg["logging"].get("run_id")  # <- safe: may be None

    # Run dirs (fixed folder if run_id is set)
    run_dir = make_run_dir(base_out, exp_name, run_id)
    ckpt_dir   = os.path.join(run_dir, "checkpoints")
    logs_dir   = os.path.join(run_dir, "logs")
    tb_dir     = os.path.join(run_dir, "tb")
    # q_dir      = os.path.join(run_dir, "qualitative")
    splits_dir = os.path.join(run_dir, "splits")

    # Datasets
    train_ds, val_ds, splits = make_train_val_datasets(
        cfg["data"]["train_dir"], h, w, batch, max_depth,
        val_ratio=val_ratio, seed=seed, shuffle=True, augment=False
    )
    write_json(os.path.join(splits_dir, "train_files.json"), splits["train_files"])
    write_json(os.path.join(splits_dir, "val_files.json"),   splits["val_files"])

    _, test_rgb, test_depth = make_test_dataset(cfg["data"]["test_dir"], h, w, batch, max_depth)
    write_json(os.path.join(splits_dir, "test_files.json"), {"rgb": test_rgb, "depth": test_depth})

    # Model
    model, _ = build_arachnet(
        input_size=(h, w, 1),
        features_num=5,
        subnet_act='linear',
        arach_act=None
    )

    loss_fn = tf.keras.losses.MeanSquaredError() if loss_name == "mse" \
             else tf.keras.losses.MeanAbsoluteError()

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=lr),
        loss=loss_fn,
        metrics=[mae, rmse, abs_rel, log10_error, silog, delta1, delta2, delta3]
    )

    # Callbacks
    csv_log_path = os.path.join(logs_dir, "training_log.csv")
    callbacks = [
        tf.keras.callbacks.TensorBoard(log_dir=tb_dir),
        # append=True so retries in same run_id don’t wipe prior rows
        tf.keras.callbacks.CSVLogger(csv_log_path, append=True),
        tf.keras.callbacks.ModelCheckpoint(
            os.path.join(ckpt_dir, "best_model.keras"),
            monitor="val_rmse", mode="min",
            save_best_only=True, save_weights_only=False, verbose=1
        ),
        tf.keras.callbacks.ModelCheckpoint(
            os.path.join(ckpt_dir, "epoch_{epoch:03d}_valrmse_{val_rmse:.4f}.keras"),
            monitor="val_rmse", mode="min",
            save_best_only=False, save_weights_only=False, verbose=0
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_rmse", mode="min",
            patience=8, restore_best_weights=True, verbose=1
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_rmse", mode="min",
            factor=0.5, patience=3, min_lr=1e-6, verbose=1
        ),
    ]

    # Train
    model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=epochs,
        callbacks=callbacks,
        verbose=1
    )

    # Save last
    model.save(os.path.join(ckpt_dir, "last_model.keras"))
    print(f"\nRun saved at: {run_dir}\n")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    main(args.config)
