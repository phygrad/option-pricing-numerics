"""Convergence of the three numerical methods. Writes convergence.png and prints a table."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from optionpricing import asian_call, black_scholes, crank_nicolson, european

args = dict(spot=100.0, strike=100.0, rate=0.05, vol=0.2, expiry=1.0)
exact = black_scholes(**args)
sizes = np.array([50, 100, 200, 400, 800])
pde = [abs(crank_nicolson(**args, n_space=n, n_time=n) - exact) for n in sizes]
paths = np.array([1_000, 10_000, 100_000, 1_000_000])
plain = [european(**args, n_paths=n, antithetic=False)[1] for n in paths]
paired = [european(**args, n_paths=n)[1] for n in paths]

fig, (left, right) = plt.subplots(1, 2, figsize=(9, 3.4), constrained_layout=True)
left.loglog(sizes, pde, "o-", color="#0b5c74", label="Crank-Nicolson")
left.loglog(sizes, pde[0] * (sizes / sizes[0]) ** -2.0, "--", color="#8a969b", label="second order")
left.set(xlabel="grid points (space = time)", ylabel="absolute error", title="European call, PDE")
right.loglog(paths, plain, "o-", color="#c2571a", label="plain")
right.loglog(paths, paired, "o-", color="#0b5c74", label="antithetic")
right.set(xlabel="simulated paths", ylabel="standard error", title="European call, Monte Carlo")
left.set_xticks(sizes, [str(n) for n in sizes])
left.minorticks_off()
for ax in (left, right):
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
fig.savefig(Path(__file__).with_name("convergence.png"), dpi=170)

_, raw = asian_call(**args, control_variate=False)
price, reduced = asian_call(**args)
print(f"Asian call {price:.4f}: standard error {raw:.5f} plain, {reduced:.5f} with control variate "
      f"({(raw / reduced) ** 2:.0f}x less variance)")
print(f"Variance reduction, antithetic European call: {(plain[-1] / paired[-1]) ** 2:.1f}x")
print("PDE errors:", dict(zip(sizes.tolist(), (f"{e:.1e}" for e in pde))))
