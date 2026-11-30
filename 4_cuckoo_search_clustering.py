"""Cuckoo Search - finding optimal cluster centroids of a dataset (clustering application).
Run: python 4_cuckoo_search_clustering.py   -> saves 4_cuckoo_search_clustering.png"""
import math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.datasets import make_blobs
from sklearn.cluster import KMeans

rng = np.random.default_rng(42)

# 1. Define the problem: cluster a 2-D dataset into k groups.
#    A nest = k centroids (flattened); quality = sum of squared distances of points to their nearest centroid (SSE).
X, _ = make_blobs(n_samples=400, centers=4, cluster_std=0.9, random_state=7)
k = 4
lo, hi = np.tile(X.min(0), k), np.tile(X.max(0), k)

def sse(nest):
    C = nest.reshape(k, 2)
    d = np.linalg.norm(X[:, None] - C[None], axis=2)
    return (d.min(axis=1) ** 2).sum()

def levy(size, beta=1.5):                                  # Mantegna's algorithm for Levy-flight steps
    sigma = (math.gamma(1 + beta) * math.sin(math.pi * beta / 2) /
             (math.gamma((1 + beta) / 2) * beta * 2 ** ((beta - 1) / 2))) ** (1 / beta)
    return rng.normal(0, sigma, size) / np.abs(rng.normal(0, 1, size)) ** (1 / beta)

# 2. Initialise parameters
n_nests, iters, pa, alpha = 25, 300, 0.25, 0.05

# 3. Initialise population: random centroids chosen from the data range
nests = np.array([X[rng.choice(len(X), k, replace=False)].ravel() for _ in range(n_nests)])
# 4. Evaluate fitness (lower SSE = better nest)
fit = np.array([sse(n) for n in nests])
hist = [fit.min()]

for _ in range(iters):
    best = nests[fit.argmin()].copy()
    # 5. Generate new solutions via Levy flights around the best nest
    for i in range(n_nests):
        cand = np.clip(nests[i] + alpha * levy(2 * k) * (nests[i] - best) * (hi - lo) / 10
                       + 0.01 * rng.normal(size=2 * k) * (hi - lo), lo, hi)
        f = sse(cand)
        if f < fit[i]: nests[i], fit[i] = cand, f
    # 6. Abandon a fraction pa of the worst nests and replace them with new random nests
    n_ab = int(pa * n_nests)
    for i in fit.argsort()[-n_ab:]:
        cand = X[rng.choice(len(X), k, replace=False)].ravel()
        f = sse(cand)
        if f < fit[i]: nests[i], fit[i] = cand, f
    hist.append(fit.min())                                 # 7. Iterate

# 8. Output the best solution
C = nests[fit.argmin()].reshape(k, 2)
labels = np.linalg.norm(X[:, None] - C[None], axis=2).argmin(axis=1)
km = KMeans(k, n_init=10, random_state=0).fit(X)
print(f"Cuckoo Search SSE = {fit.min():.2f} | K-Means SSE = {km.inertia_:.2f}")
print("Centroids:\n", np.round(C[np.argsort(C[:, 0])], 3))

fig, ax = plt.subplots(1, 2, figsize=(12, 5))
ax[0].scatter(X[:, 0], X[:, 1], c=labels, cmap="tab10", s=14)
ax[0].scatter(*C.T, c="red", marker="*", s=250, edgecolor="k", label="Cuckoo Search centroids")
ax[0].set(title=f"Clusters found (SSE = {fit.min():.1f})", xlabel="Feature 1", ylabel="Feature 2"); ax[0].legend()
ax[1].plot(hist); ax[1].axhline(km.inertia_, color="g", ls="--", label=f"K-Means SSE = {km.inertia_:.1f}")
ax[1].set(title="Convergence", xlabel="Iteration", ylabel="SSE"); ax[1].legend(); ax[1].grid(alpha=.3)
fig.suptitle("Cuckoo Search - Cluster Centroid Optimisation", fontweight="bold")
plt.tight_layout(); plt.savefig("4_cuckoo_search_clustering.png", dpi=150)
