"""Ant Colony Optimisation - Travelling Salesman Problem (routing).
Run: python 3_aco_tsp.py   -> saves 3_aco_tsp.png"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

rng = np.random.default_rng(42)
n_cities, n_ants, iters = 25, 20, 100
alpha, beta, rho, Q = 1.0, 3.0, 0.5, 100.0
pts = rng.random((n_cities, 2))
D = np.linalg.norm(pts[:, None] - pts[None], axis=2) + np.eye(n_cities)
eta = 1 / D
tau = np.ones((n_cities, n_cities))
best_len, best_tour, hist = np.inf, None, []

for _ in range(iters):
    tours = []
    for _ in range(n_ants):
        tour = [rng.integers(n_cities)]
        while len(tour) < n_cities:
            i = tour[-1]
            p = (tau[i] ** alpha) * (eta[i] ** beta)
            p[tour] = 0                                    # visited cities excluded
            tour.append(rng.choice(n_cities, p=p / p.sum()))
        tours.append(tour)
    tau *= (1 - rho)                                       # pheromone evaporation
    for t in tours:
        L = sum(D[t[k], t[(k + 1) % n_cities]] for k in range(n_cities))
        if L < best_len:
            best_len, best_tour = L, t
        for k in range(n_cities):                          # pheromone deposit
            a, b = t[k], t[(k + 1) % n_cities]
            tau[a, b] += Q / L; tau[b, a] += Q / L
    hist.append(best_len)
print(f"Best tour length = {best_len:.4f}")

fig, ax = plt.subplots(1, 2, figsize=(13, 5.5))
tour = best_tour + [best_tour[0]]
ax[0].plot(pts[tour, 0], pts[tour, 1], "-o", color="#e76f51", mfc="k", mec="k")
ax[0].scatter(*pts[best_tour[0]], s=150, c="gold", edgecolor="k", zorder=5, label="Start")
ax[0].set(title=f"Best route (length {best_len:.3f})", aspect="equal"); ax[0].legend()
ax[1].plot(hist); ax[1].set(title="Best tour length vs iteration", xlabel="Iteration", ylabel="Tour length"); ax[1].grid(alpha=.3)
fig.suptitle("Ant Colony Optimisation - TSP / Network Routing", fontweight="bold")
plt.tight_layout(); plt.savefig("3_aco_tsp.png", dpi=150)
