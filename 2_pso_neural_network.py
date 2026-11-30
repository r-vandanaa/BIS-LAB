"""Particle Swarm Optimisation - training a 2-6-1 neural network (two-moons).
Run: python 2_pso_neural_network.py   -> saves 2_pso_neural_network.png"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.datasets import make_moons

rng = np.random.default_rng(42)
X, y = make_moons(200, noise=0.2, random_state=0)
hidden = 6
dim = 2 * hidden + hidden + hidden + 1                     # W1, b1, W2, b2

def forward(theta, X):
    W1 = theta[:2 * hidden].reshape(2, hidden)
    b1 = theta[2 * hidden:3 * hidden]
    W2 = theta[3 * hidden:4 * hidden]
    b2 = theta[-1]
    h = np.tanh(X @ W1 + b1)
    return 1 / (1 + np.exp(-(h @ W2 + b2)))

def loss(theta):                                           # binary cross-entropy
    p = np.clip(forward(theta, X), 1e-9, 1 - 1e-9)
    return -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))

n_particles, iters, w, c1, c2 = 30, 200, 0.72, 1.49, 1.49
pos = rng.uniform(-2, 2, (n_particles, dim)); vel = np.zeros_like(pos)
pbest, pbest_f = pos.copy(), np.array([loss(p) for p in pos])
gbest = pbest[pbest_f.argmin()].copy()
hist = []
for _ in range(iters):
    r1, r2 = rng.random((2, n_particles, dim))
    vel = w * vel + c1 * r1 * (pbest - pos) + c2 * r2 * (gbest - pos)   # velocity update
    pos = pos + vel
    f = np.array([loss(p) for p in pos])
    better = f < pbest_f
    pbest[better], pbest_f[better] = pos[better], f[better]
    gbest = pbest[pbest_f.argmin()].copy()
    hist.append(pbest_f.min())
acc = ((forward(gbest, X) > 0.5) == y).mean()
print(f"Final loss {hist[-1]:.4f} | training accuracy {acc:.3f}")

xx, yy = np.meshgrid(np.linspace(-2, 3, 300), np.linspace(-1.5, 2, 300))
zz = forward(gbest, np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)
fig, ax = plt.subplots(1, 2, figsize=(12, 5))
ax[0].plot(hist); ax[0].set(title="PSO loss curve", xlabel="Iteration", ylabel="Best BCE loss"); ax[0].grid(alpha=.3)
ax[1].contourf(xx, yy, zz, levels=20, cmap="RdBu", alpha=.7)
ax[1].scatter(X[:, 0], X[:, 1], c=y, cmap="RdBu", edgecolor="k", s=25)
ax[1].set(title=f"Decision boundary (accuracy {acc:.1%})")
fig.suptitle("Particle Swarm Optimisation - Neural Network Training", fontweight="bold")
plt.tight_layout(); plt.savefig("2_pso_neural_network.png", dpi=150)
