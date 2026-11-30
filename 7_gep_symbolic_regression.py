"""Gene Expression Programming - symbolic regression.
Head+tail chromosome decoded in Karva notation (genotype -> expression tree).
Run: python 7_gep_symbolic_regression.py   -> saves 7_gep_symbolic_regression.png"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

rng = np.random.default_rng(42)
OPS = {"+": lambda a, b: a + b, "-": lambda a, b: a - b, "*": lambda a, b: a * b,
       "/": lambda a, b: np.where(np.abs(b) < 1e-6, 1.0, a / np.where(np.abs(b) < 1e-6, 1.0, b))}
TERMS = ["x", "1", "2", "3"]
HEAD, TAIL = 10, 11                                         # TAIL = HEAD*(max_arity-1)+1

def children(chrom):                                        # breadth-first (Karva) decoding
    kids, queue, pos = {}, [0], 1
    while queue:
        i = queue.pop(0)
        ar = 2 if chrom[i] in OPS else 0
        kids[i] = list(range(pos, pos + ar)); queue += kids[i]; pos += ar
    return kids

def evaluate(chrom, x):
    kids = children(chrom)
    def ev(i):
        s = chrom[i]
        if s in OPS: return OPS[s](ev(kids[i][0]), ev(kids[i][1]))
        return x if s == "x" else np.full_like(x, float(s))
    return ev(0)

def to_str(chrom):
    kids = children(chrom)
    def s(i): return f"({s(kids[i][0])} {chrom[i]} {s(kids[i][1])})" if chrom[i] in OPS else chrom[i]
    return s(0)

x = np.linspace(-3, 3, 40)
y = x ** 2 + 2 * x                                          # hidden target function

def rand_chrom():
    return [str(rng.choice(list(OPS) + TERMS)) for _ in range(HEAD)] + [str(rng.choice(TERMS)) for _ in range(TAIL)]

def mse(c):
    with np.errstate(all="ignore"):
        pred = np.nan_to_num(evaluate(c, x), nan=1e9, posinf=1e9, neginf=-1e9)
    return np.mean((pred - y) ** 2)

def mutate(c, p=0.08):
    c = c.copy()
    for i in range(len(c)):
        if rng.random() < p:
            c[i] = str(rng.choice(list(OPS) + TERMS)) if i < HEAD else str(rng.choice(TERMS))
    return c

pop_size, generations = 200, 300
pop = [rand_chrom() for _ in range(pop_size)]
hist = []
for g in range(generations):
    err = np.array([mse(c) for c in pop]); fit = -err
    hist.append(err.min())
    new = [pop[err.argmin()]]                               # elitism
    while len(new) < pop_size:
        a, b = (pop[max(rng.choice(pop_size, 4), key=lambda i: fit[i])] for _ in range(2))
        cut = rng.integers(1, len(a))
        new.append(mutate(a[:cut] + b[cut:]))
    pop = new
    if err.min() < 1e-9: break
err = np.array([mse(c) for c in pop]); best = pop[err.argmin()]
print(f"Best expression: {to_str(best)} | MSE {err.min():.6f} | target x^2 + 2x")

fig, ax = plt.subplots(1, 2, figsize=(13, 5))
ax[0].plot(x, y, "k-", lw=3, label="Target: x² + 2x")
ax[0].plot(x, evaluate(best, x), "r--", lw=2, label="GEP evolved")
ax[0].set(title="Fit to target function", xlabel="x", ylabel="y"); ax[0].legend(); ax[0].grid(alpha=.3)
ax[1].semilogy(np.maximum(hist, 1e-12)); ax[1].set(title="Best MSE per generation", xlabel="Generation", ylabel="MSE"); ax[1].grid(alpha=.3)
fig.suptitle("Gene Expression Programming - Symbolic Regression", fontweight="bold")
fig.text(0.5, 0.005, "Evolved: " + to_str(best), ha="center", fontsize=8, family="monospace")
plt.tight_layout(rect=(0, 0.03, 1, 1)); plt.savefig("7_gep_symbolic_regression.png", dpi=150)
