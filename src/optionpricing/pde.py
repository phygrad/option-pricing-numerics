"""Finite-difference solution of the Black-Scholes equation in log-price."""
import numpy as np
from scipy.linalg import solve_banded


def crank_nicolson(spot, strike, rate, vol, expiry, kind="call", american=False,
                   n_space=400, n_time=400, width=6.0):
    """Crank-Nicolson price.

    The first two steps are each replaced by two half-size implicit Euler steps
    (Rannacher start-up), which damps the oscillations caused by the payoff kink.
    American exercise is imposed by projection after each step, so the American
    price is first order in time.
    """
    n_space += n_space % 2                    # keeps the spot on a grid node
    half_width = width * vol * np.sqrt(expiry) + abs(np.log(spot / strike))
    x = np.log(spot) + np.linspace(-half_width, half_width, n_space + 1)
    dx, dt = x[1] - x[0], expiry / n_time
    s = np.exp(x)
    sign = {"call": 1, "put": -1}[kind]
    payoff = np.maximum(sign * (s - strike), 0)
    value = payoff.copy()

    drift = rate - 0.5 * vol**2
    lower = 0.5 * vol**2 / dx**2 - 0.5 * drift / dx
    upper = 0.5 * vol**2 / dx**2 + 0.5 * drift / dx
    centre = -(vol**2) / dx**2 - rate

    def step(value, size, theta, tau):
        rhs = value.copy()
        explicit = (1 - theta) * size
        rhs[1:-1] += explicit * (lower * value[:-2] + centre * value[1:-1] + upper * value[2:])
        edges = np.maximum(sign * (s[[0, -1]] - strike * np.exp(-rate * tau)), 0)
        rhs[[0, -1]] = np.maximum(edges, payoff[[0, -1]]) if american else edges
        banded = np.zeros((3, x.size))
        banded[0, 2:] = -theta * size * upper
        banded[1] = 1.0
        banded[1, 1:-1] = 1 - theta * size * centre
        banded[2, :-2] = -theta * size * lower
        result = solve_banded((1, 1), banded, rhs)
        return np.maximum(result, payoff) if american else result

    tau = 0.0
    for index in range(n_time):
        for size, theta in ([(dt / 2, 1.0)] * 2 if index < 2 else [(dt, 0.5)]):
            tau += size
            value = step(value, size, theta, tau)
    return float(value[n_space // 2])
