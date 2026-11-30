"""Parallel Cellular Algorithm - image denoising + edge detection.
Every pixel is a cell updated simultaneously from its 3x3 neighbourhood only.
Run: python 6_parallel_cellular_image.py   -> saves 6_parallel_cellular_image.png"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

rng = np.random.default_rng(42)

def neighbours(img):                                       # the 9 cells of each Moore neighbourhood
    p = np.pad(img, 1, mode="edge"); h, w = img.shape
    return [p[dy:dy + h, dx:dx + w] for dy in range(3) for dx in range(3)]

size = 64
clean = np.zeros((size, size)); clean[16:48, 16:48] = 1.0
yy, xx = np.mgrid[:size, :size]
clean[(yy - 32) ** 2 + (xx - 32) ** 2 < 100] = 0.0          # hole in the middle
noisy = clean.copy()
mask = rng.random(clean.shape) < 0.10                       # 10% salt-and-pepper noise
noisy[mask] = rng.integers(0, 2, mask.sum())

den = np.median(np.stack(neighbours(noisy)), axis=0)        # Rule 1: median of neighbourhood
n = neighbours(den)                                         # Rule 2: Sobel gradient
gx = (n[2] + 2 * n[5] + n[8]) - (n[0] + 2 * n[3] + n[6])
gy = (n[6] + 2 * n[7] + n[8]) - (n[0] + 2 * n[1] + n[2])
edges = np.hypot(gx, gy) > 1.0
e0, e1 = (noisy != clean).mean(), (den != clean).mean()
print(f"Pixel error {e0:.3%} -> {e1:.3%} | edge pixels = {edges.sum()}")

fig, ax = plt.subplots(1, 4, figsize=(16, 4.4))
for a, im, t in zip(ax, [clean, noisy, den, edges],
                    ["Original", f"Noisy (error {e0:.1%})", f"After cellular denoise\n(error {e1:.2%})", "Cellular edge detection"]):
    a.imshow(im, cmap="gray", interpolation="nearest"); a.set_title(t); a.axis("off")
fig.suptitle("Parallel Cellular Algorithm - Image Processing", fontweight="bold")
plt.tight_layout(); plt.savefig("6_parallel_cellular_image.png", dpi=150)
