# import imageio.v3 as iio
# import numpy as np
# import matplotlib.pyplot as plt

# # path to a test depth map
# path = "data/test/00000_depth.png"

# # read raw values (16-bit uint)
# d = iio.imread(path)   # shape (H,W), dtype=uint16

# print("dtype:", d.dtype)
# print("min:", d.min(), "max:", d.max(), "mean:", d.mean())

# # convert to meters (divide by 1000, since uint16 is mm)
# d_m = d.astype(np.float32) / 1000.0

# print("depth in meters -> min:", d_m.min(), "max:", d_m.max())

# # show raw grayscale (will look dark)
# plt.figure(figsize=(12,4))
# plt.subplot(1,2,1)
# plt.title("raw values (0–65535)")
# plt.imshow(d, cmap="gray")
# plt.colorbar()

# # show after scaling to meters with local stretch
# plt.subplot(1,2,2)
# plt.title("scaled to meters (contrast stretched)")
# plt.imshow(d_m, cmap="gray", vmin=np.percentile(d_m,1), vmax=np.percentile(d_m,99))
# plt.colorbar()
# plt.show()


# import tensorflow as tf
# import numpy as np
# from models.pfms import build_pfms

# rgb = tf.random.uniform([240,320,3])
# pfms = build_pfms(rgb)
# print([p.shape for p in pfms])  # expect 5 tensors of (240,320,3)


# demo_pfm_plot.py (robust to 1- or 3-channel PFMs)
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
from PIL import Image
from models.pfms import build_pfms  # your TF implementation

def load_rgb01(path, target_hw=None):
    img = Image.open(path).convert("RGB")
    if target_hw is not None:
        h, w = target_hw
        img = img.resize((w, h), Image.BILINEAR)
    return np.asarray(img).astype(np.float32) / 255.0

def to_gray01(arr, prefer_mag=False):
    """
    Accepts (H,W), (H,W,1), or (H,W,3) arrays.
    - If prefer_mag=True and arr has 3 channels, take channel 2 (mag) if available.
    - Otherwise:
        * if 3 channels: average across channels
        * if 1 channel: squeeze
        * if 2D: use as-is
    Then robust min-max to [0,1].
    """
    a = np.asarray(arr).astype(np.float32)
    if a.ndim == 3:
        if a.shape[-1] == 3 and prefer_mag:
            g = a[..., 2]                  # use 'mag' if CF provided as [a,b,mag]
        elif a.shape[-1] == 1:
            g = a[..., 0]
        else:
            g = a.mean(axis=-1)            # generic fallback
    elif a.ndim == 2:
        g = a
    else:
        raise ValueError(f"Unexpected array shape: {a.shape}")

    # robust contrast stretch to [0,1]
    lo, hi = np.percentile(g, 1), np.percentile(g, 99)
    g = (g - lo) / max(hi - lo, 1e-6)
    g = np.clip(g, 0, 1)
    return g

def demo(image_path, target_hw=None):
    rgb = load_rgb01(image_path, target_hw)
    pfms = build_pfms(tf.convert_to_tensor(rgb))   # list of 5 tensors
    pfms = [p.numpy() for p in pfms]

    # Names for display
    names = ["LD (light–dark)", "CF (coarse–fine)", "Band 1", "Band 2", "Band 3"]

    # Convert each to grayscale for plotting.
    # For CF we prefer 'mag' if it exists; for others we just squeeze/average.
    grays = [
        to_gray01(pfms[0], prefer_mag=False),  # LD
        to_gray01(pfms[1], prefer_mag=True),   # CF
        to_gray01(pfms[2]),                    # B1
        to_gray01(pfms[3]),                    # B2
        to_gray01(pfms[4]),                    # B3
    ]

    fig, ax = plt.subplots(1, 6, figsize=(16, 3))
    ax[0].imshow(rgb); ax[0].set_title("Input RGB"); ax[0].axis("off")
    for i in range(5):
        ax[i+1].imshow(grays[i], cmap="gray"); ax[i+1].set_title(names[i]); ax[i+1].axis("off")
    plt.tight_layout(); plt.show()

if __name__ == "__main__":
    demo("nyu_depth_v2/train/basement_0001a_out/1.jpg", target_hw=(480, 640))  # set H,W to your model’s input
