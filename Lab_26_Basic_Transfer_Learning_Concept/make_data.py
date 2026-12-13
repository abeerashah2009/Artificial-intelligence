import numpy as np, os
from PIL import Image

rng = np.random.default_rng(42)

def make(cls):
    img = np.zeros((224, 224, 3), dtype=np.float32)
    c1, c2 = rng.integers(0, 256, 3), rng.integers(0, 256, 3)
    for i in range(224):
        col = c1 if (i // 16) % 2 == 0 else c2
        if cls == "horizontal":
            img[i, :, :] = col
        else:
            img[:, i, :] = col
    img += rng.normal(0, 15, img.shape)
    return Image.fromarray(np.clip(img, 0, 255).astype("uint8"))

for split, n in (("train", 40), ("val", 10)):
    for cls in ("horizontal", "vertical"):
        d = f"data/{split}/{cls}"
        os.makedirs(d, exist_ok=True)
        for k in range(n):
            make(cls).save(f"{d}/{k}.png")
