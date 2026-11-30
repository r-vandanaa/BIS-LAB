"""Genetic Algorithm - feature selection (breast-cancer dataset + KNN).
Run: python 1_ga_feature_selection.py   -> saves 1_ga_feature_selection.png"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler

rng = np.random.default_rng(42)
data = load_breast_cancer()
X, y = data.data, data.target
X = StandardScaler().fit_transform(X)
n = X.shape[1]
cache = {}

def fitness(mask):
    key = mask.tobytes()
    if key not in cache:
        if mask.sum() == 0:
            cache[key] = 0.0
        else:
            acc = cross_val_score(KNeighborsClassifier(5), X[:, mask.astype(bool)], y, cv=3).mean()
            cache[key] = acc - 0.02 * mask.sum() / n      # reward accuracy, penalise subset size
    return cache[key]

pop_size, generations, p_cx, p_mut = 20, 15, 0.8, 0.03
pop = rng.integers(0, 2, (pop_size, n))
best_hist, avg_hist = [], []
for g in range(generations):
    fit = np.array([fitness(c) for c in pop])
    best_hist.append(fit.max()); avg_hist.append(fit.mean())
    new = [pop[fit.argmax()].copy()]                       # elitism
    while len(new) < pop_size:
        a, b = (pop[max(rng.choice(pop_size, 3), key=lambda i: fit[i])] for _ in range(2))  # tournament
        if rng.random() < p_cx:                            # one-point crossover
            cut = rng.integers(1, n)
            a = np.concatenate([a[:cut], b[cut:]])
        flip = rng.random(n) < p_mut                       # bit-flip mutation
        new.append(np.where(flip, 1 - a, a))
    pop = np.array(new)
fit = np.array([fitness(c) for c in pop])
best = pop[fit.argmax()]
best_hist.append(fit.max()); avg_hist.append(fit.mean())

full_acc = cross_val_score(KNeighborsClassifier(5), X, y, cv=3).mean()
sel_acc = cross_val_score(KNeighborsClassifier(5), X[:, best.astype(bool)], y, cv=3).mean()
print(f"Selected {best.sum()}/{n} features | accuracy {sel_acc:.4f} (all features: {full_acc:.4f})")

fig, ax = plt.subplots(1, 3, figsize=(17, 5))
ax[0].plot(best_hist, "o-", label="Best fitness"); ax[0].plot(avg_hist, "s--", label="Average fitness")
ax[0].set(title="GA convergence", xlabel="Generation", ylabel="Fitness"); ax[0].legend(); ax[0].grid(alpha=.3)
ax[1].barh(data.feature_names, best, color=["#2a9d8f" if b else "#cccccc" for b in best])
ax[1].set(title=f"Selected features ({best.sum()}/{n})", xlabel="1 = selected"); ax[1].tick_params(axis="y", labelsize=7)
ax[2].bar(["All features", "GA subset"], [full_acc, sel_acc], color=["#999999", "#2a9d8f"])
ax[2].set(title="KNN CV accuracy", ylim=(0.9, 1.0), ylabel="Accuracy")
for i, v in enumerate([full_acc, sel_acc]): ax[2].text(i, v + .002, f"{v:.3f}", ha="center")
fig.suptitle("Genetic Algorithm - Feature Selection", fontweight="bold")
plt.tight_layout(); plt.savefig("1_ga_feature_selection.png", dpi=150)
