"""Cuckoo Search - tension/compression spring design (engineering optimisation).
Run: python 4_cuckoo_search_spring.py   -> saves 4_cuckoo_search_spring.png"""
import math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

rng = np.random.default_rng(42)
lo = np.array([0.05, 0.25, 2.0]); hi = np.array([2.00, 1.30, 15.0])

def levy(size, beta=1.5):                                  # Mantegna's algorithm
    sigma = (math.gamma(1 + beta) * math.sin(math.pi * beta / 2) /
             (math.gamma((1 + beta) / 2) * beta * 2 ** ((beta - 1) / 2))) ** (1 / beta)
    return rng.normal(0, sigma, size) / np.abs(rng.normal(0, 1, size)) ** (1 / beta)

def constraints(x):
    x1, x2, x3 = x
    return [1 - x2 ** 3 * x3 / (71785 * x1 ** 4),
            (4 * x2 ** 2 - x1 * x2) / (12566 * (x2 * x1 ** 3 - x1 ** 4)) + 1 / (5108 * x1 ** 2) - 1,
            1 - 140.45 * x1 / (x2 ** 2 * x3),
            (x1 + x2) / 1.5 - 1]

def cost(x):
    weight = (x[2] + 2) * x[1] * x[0] ** 2                 # spring weight
    return weight + 1e5 * sum(max(0, c) ** 2 for c in constraints(x))

n_nests, iters, pa, step = 25, 500, 0.25, 0.01
nests = rng.uniform(lo, hi, (n_nests, 3))
fit = np.array([cost(n) for n in nests])
hist = []
for _ in range(iters):
    best = nests[fit.argmin()]
    for i in range(n_nests):                               # Levy-flight move
        cand = np.clip(nests[i] + step * levy(3) * (nests[i] - best) + 1e-3 * rng.normal(size=3) * (hi - lo), lo, hi)
        f = cost(cand)
        if f < fit[i]: nests[i], fit[i] = cand, f
    for i in np.where(rng.random(n_nests) < pa)[0]:        # abandon nests with probability pa
        d = rng.permutation(n_nests)
        cand = np.clip(nests[i] + rng.random() * (nests[d[0]] - nests[d[1]]), lo, hi)
        f = cost(cand)
        if f < fit[i]: nests[i], fit[i] = cand, f
    hist.append(fit.min())
b = nests[fit.argmin()]
g = constraints(b)
print(f"Weight {fit.min():.5f} | wire={b[0]:.4f}, coil={b[1]:.4f}, N={b[2]:.3f}")

fig, ax = plt.subplots(1, 3, figsize=(16, 4.8))
ax[0].semilogy(hist); ax[0].set(title="Convergence (log scale)", xlabel="Iteration", ylabel="Penalised cost"); ax[0].grid(alpha=.3)
ax[1].bar(["Wire dia", "Coil dia", "No. of coils"], b, color=["#264653", "#2a9d8f", "#e9c46a"])
for i, v in enumerate(b): ax[1].text(i, v + .1, f"{v:.3f}", ha="center")
ax[1].set(title="Best design variables")
ax[2].bar([f"g{i+1}" for i in range(4)], g, color=["#2a9d8f" if v <= 1e-6 else "#e76f51" for v in g])
ax[2].axhline(0, color="k"); ax[2].set(title="Constraint values (<= 0 is feasible)")
fig.suptitle(f"Cuckoo Search - Spring Design (weight = {fit.min():.5f})", fontweight="bold")
plt.tight_layout(); plt.savefig("4_cuckoo_search_spring.png", dpi=150)
