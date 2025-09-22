# data/nyuv2_loader.py
"""
NYU Depth V2 loader with:
- TRAIN pairing: scene_subfolder/N.jpg ↔ scene_subfolder/N.png
- TEST pairing:  *_colors.png ↔ *_depth.png
- Train/Val split
- PFM building via models.pfms.build_pfms (returns 5 maps, each (H,W,3))
- OUTPUTS **five single-channel** PFMs (H,W,1) → matches ArachNet subnets
"""

import os, glob, random
import tensorflow as tf
from models.pfms import build_pfms  # returns list of 5 tensors, each (H,W,3)

# --------------------- Pair collectors ---------------------

def collect_train_pairs(train_dir):
    """
    Recursively collect (RGB, depth) pairs from train_dir.

    train/
      scene_001/
        1.jpg
        1.png
        2.jpg
        2.png
      scene_002/ ...
    Pairs: N.jpg ↔ N.png
    """
    rgb_files = sorted(glob.glob(os.path.join(train_dir, "**", "*.jpg"), recursive=True))
    pairs = []
    for rp in rgb_files:
        stem = os.path.splitext(os.path.basename(rp))[0]
        dp = os.path.join(os.path.dirname(rp), f"{stem}.png")
        if os.path.exists(dp):
            pairs.append((rp, dp))
    rgb_list = [p[0] for p in pairs]
    depth_list = [p[1] for p in pairs]
    return rgb_list, depth_list


def collect_test_pairs(test_dir):
    """Collect (RGB, depth) from test_dir with *_colors.png ↔ *_depth.png"""
    colors = sorted(glob.glob(os.path.join(test_dir, "*_colors.png")))
    pairs = []
    for cp in colors:
        dp = cp.replace("_colors.png", "_depth.png")
        if os.path.exists(dp):
            pairs.append((cp, dp))
    rgb_list = [p[0] for p in pairs]
    depth_list = [p[1] for p in pairs]
    return rgb_list, depth_list


# --------------------- Decoders ---------------------

def _decode_rgb(path, h, w):
    x = tf.io.read_file(path)
    if tf.strings.regex_full_match(path, ".*\\.png"):
        img = tf.image.decode_png(x, channels=3)
    else:
        img = tf.image.decode_jpeg(x, channels=3)
    img = tf.image.resize(img, (h, w), method='bilinear')
    img = tf.image.convert_image_dtype(img, tf.float32)  # [0,1]
    return img  # (H,W,3)


def _decode_depth_train_uint8(path, h, w, max_depth=10.0):
    """Train depths are grayscale uint8: 0..255 → meters via max_depth."""
    x = tf.io.read_file(path)
    d = tf.image.decode_png(x, channels=1, dtype=tf.uint8)
    d = tf.cast(d, tf.float32) / 255.0 * max_depth
    d = tf.image.resize(d, (h, w), method='nearest')
    d = tf.clip_by_value(d, 0.0, max_depth)
    return d  # (H,W,1)


def _decode_depth_test_uint16(path, h, w, max_depth=10.0):
    """Test depths are uint16 (mm), possibly zeros everywhere."""
    x = tf.io.read_file(path)
    d = tf.image.decode_png(x, channels=1, dtype=tf.uint16)
    d = tf.cast(d, tf.float32) / 1000.0  # mm -> m
    d = tf.image.resize(d, (h, w), method='nearest')
    d = tf.clip_by_value(d, 0.0, max_depth)
    return d  # (H,W,1)


# --------------------- Split ---------------------

def split_train_val(rgb_list, depth_list, val_ratio=0.02, seed=42):
    idxs = list(range(len(rgb_list)))
    random.Random(seed).shuffle(idxs)
    n_val = int(len(idxs) * float(val_ratio))
    val_idx = set(idxs[:n_val])
    tr_rgb, tr_d, va_rgb, va_d = [], [], [], []
    for i, (r, d) in enumerate(zip(rgb_list, depth_list)):
        if i in val_idx:
            va_rgb.append(r); va_d.append(d)
        else:
            tr_rgb.append(r); tr_d.append(d)
    return (tr_rgb, tr_d), (va_rgb, va_d)


# --------------------- PFM channel adapter (3ch → 1ch) ---------------------

def _pfms_as_1ch(pfms_3ch, h=None, w=None):
    """
    Input: list of 5 tensors, each (H,W,3): [LD, CF, B1, B2, B3]
    Output: list of 5 tensors, each (H,W,1):
      - LD  replicated → take :1
      - CF  = [a, b, mag] → take mag (index 2) if present else :1
      - B1/B2/B3 replicated → take :1
    """
    ld, cf, b1, b2, b3 = pfms_3ch

    ld1 = ld[..., :1]
    cf1 = cf[..., 2:3] if cf.shape.rank == 3 and (cf.shape[-1] is None or cf.shape[-1] >= 3) else cf[..., :1]
    b11 = b1[..., :1]
    b21 = b2[..., :1]
    b31 = b3[..., :1]

    # Lock static shapes for Keras (optional but helps)
    if h is not None and w is not None:
        ld1 = tf.ensure_shape(ld1, (h, w, 1))
        cf1 = tf.ensure_shape(cf1, (h, w, 1))
        b11 = tf.ensure_shape(b11, (h, w, 1))
        b21 = tf.ensure_shape(b21, (h, w, 1))
        b31 = tf.ensure_shape(b31, (h, w, 1))

    return [ld1, cf1, b11, b21, b31]


# --------------------- Datasets ---------------------

def make_train_val_datasets(train_dir, h, w, batch, max_depth=10.0, val_ratio=0.02, seed=42,
                            shuffle=True, augment=False):
    """
    Returns:
      train_ds: ((LD,CF,B1,B2,B3), depth) batched; each PFM is (H,W,1)
      val_ds:   same
      splits:   file lists for reproducibility
    """
    rgb_list, depth_list = collect_train_pairs(train_dir)
    (tr_rgb, tr_d), (va_rgb, va_d) = split_train_val(rgb_list, depth_list, val_ratio, seed)

    def _map_train(rp, dp):
        rgb   = _decode_rgb(rp, h, w)
        depth = _decode_depth_train_uint8(dp, h, w, max_depth)
        pfms3 = build_pfms(rgb)                # list of 5, each (H,W,3)
        pfms1 = _pfms_as_1ch(pfms3, h, w)      # list of 5, each (H,W,1)
        # if augment:
        #     if tf.random.uniform(()) > 0.5:
        #         depth = tf.image.flip_left_right(depth)
        #         pfms1 = [tf.image.flip_left_right(p) for p in pfms1]
        return tuple(pfms1), depth

    def _map_val(rp, dp):
        rgb   = _decode_rgb(rp, h, w)
        depth = _decode_depth_train_uint8(dp, h, w, max_depth)
        pfms1 = _pfms_as_1ch(build_pfms(rgb), h, w)
        return tuple(pfms1), depth

    tr_ds = tf.data.Dataset.from_tensor_slices((tr_rgb, tr_d))
    if shuffle and len(tr_rgb) > 0:
        tr_ds = tr_ds.shuffle(len(tr_rgb), reshuffle_each_iteration=True)
    tr_ds = (tr_ds
             .map(_map_train, num_parallel_calls=tf.data.AUTOTUNE)
             .batch(batch)
             .prefetch(tf.data.AUTOTUNE))

    va_ds = tf.data.Dataset.from_tensor_slices((va_rgb, va_d))
    va_ds = (va_ds
             .map(_map_val, num_parallel_calls=tf.data.AUTOTUNE)
             .batch(batch)
             .prefetch(tf.data.AUTOTUNE))

    splits = {
        "train_files": {"rgb": tr_rgb, "depth": tr_d},
        "val_files":   {"rgb": va_rgb, "depth": va_d},
    }
    return tr_ds, va_ds, splits


def make_test_dataset(test_dir, h, w, batch, max_depth=10.0):
    """
    Returns:
      ds: batched ((LD,CF,B1,B2,B3), depth) with each PFM (H,W,1)
      rgb_list, depth_list: filename lists (for qualitative saving)
    """
    rgb_list, depth_list = collect_test_pairs(test_dir)

    def _map(rp, dp):
        rgb   = _decode_rgb(rp, h, w)
        depth = _decode_depth_test_uint16(dp, h, w, max_depth)
        pfms1 = _pfms_as_1ch(build_pfms(rgb), h, w)
        return tuple(pfms1), depth

    ds = tf.data.Dataset.from_tensor_slices((rgb_list, depth_list))
    ds = (ds
          .map(_map, num_parallel_calls=tf.data.AUTOTUNE)
          .batch(batch)
          .prefetch(tf.data.AUTOTUNE))
    return ds, rgb_list, depth_list
