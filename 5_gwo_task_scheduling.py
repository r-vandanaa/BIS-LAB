"""Grey Wolf Optimizer - cloud task scheduling (minimise makespan).
Run: python 5_gwo_task_scheduling.py   -> saves 5_gwo_task_scheduling.png"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

rng = np.random.default_rng(42)
n_tasks, n_vms, n_wolves, iters = 30, 5, 20, 150
lengths = rng.integers(100, 1000, n_tasks)                 # task sizes (MI)
speeds = rng.integers(500, 1500, n_vms)                    # VM speeds (MIPS)

def assign_of(pos): return np.clip(pos.astype(int), 0, n_vms - 1)
def vm_times(pos): return np.bincount(assign_of(pos), weights=lengths, minlength=n_vms) / speeds
def makespan(pos): return vm_times(pos).max()

wolves = rng.uniform(0, n_vms, (n_wolves, n_tasks))
fit = np.array([makespan(w) for w in wolves])
random_baseline = fit.mean()
hist = []
for t in range(iters):
    order = fit.argsort()
    leaders = [wolves[order[k]].copy() for k in range(3)]  # alpha, beta, delta
    a = 2 - 2 * t / iters                                  # 2 -> 0 : exploration -> exploitation
    for i in range(n_wolves):
        new = np.zeros(n_tasks)
        for L in leaders:
            A = 2 * a * rng.random(n_tasks) - a
            C = 2 * rng.random(n_tasks)
            new += L - A * np.abs(C * L - wolves[i])
        wolves[i] = np.clip(new / 3, 0, n_vms - 1e-9)
    fit = np.array([makespan(w) for w in wolves])
    hist.append(fit.min())
best = wolves[fit.argmin()]
bound = lengths.sum() / speeds.sum()
print(f"Makespan {fit.min():.3f}s | lower bound {bound:.3f}s | random schedule avg {random_baseline:.3f}s")

fig, ax = plt.subplots(1, 2, figsize=(13, 5))
ax[0].plot(hist, label="GWO best makespan")
ax[0].axhline(bound, color="g", ls="--", label="Theoretical lower bound")
ax[0].axhline(random_baseline, color="r", ls=":", label="Avg random schedule")
ax[0].set(title="Convergence", xlabel="Iteration", ylabel="Makespan (s)"); ax[0].legend(); ax[0].grid(alpha=.3)
times = vm_times(best)
ax[1].bar([f"VM{i+1}\n({s} MIPS)" for i, s in enumerate(speeds)], times, color="#457b9d")
ax[1].axhline(times.max(), color="k", ls="--", lw=1)
ax[1].set(title="Execution time per VM (balanced load)", ylabel="Seconds")
fig.suptitle("Grey Wolf Optimizer - Cloud Task Scheduling", fontweight="bold")
plt.tight_layout(); plt.savefig("5_gwo_task_scheduling.png", dpi=150)
