"""Monte Carlo pricing with variance reduction. Each function returns (price, standard error)."""
import numpy as np
from scipy.stats import norm


def _summary(samples):
    return float(samples.mean()), float(samples.std(ddof=1) / np.sqrt(samples.size))


def european(spot, strike, rate, vol, expiry, kind="call", n_paths=100_000, antithetic=True, seed=0):
    """European option. ``n_paths`` counts all simulated paths, antithetic ones included."""
    rng = np.random.default_rng(seed)
    sign = {"call": 1, "put": -1}[kind]
    z = rng.standard_normal(n_paths // 2 if antithetic else n_paths)

    def discounted(z):
        terminal = spot * np.exp((rate - 0.5 * vol**2) * expiry + vol * np.sqrt(expiry) * z)
        return np.exp(-rate * expiry) * np.maximum(sign * (terminal - strike), 0)

    # An antithetic pair is one independent sample, so average the pair first.
    return _summary(0.5 * (discounted(z) + discounted(-z)) if antithetic else discounted(z))


def geometric_asian_call(spot, strike, rate, vol, expiry, n_dates):
    """Exact price of a geometric-average call with equally spaced dates."""
    dt = expiry / n_dates
    mean = np.log(spot) + (rate - 0.5 * vol**2) * dt * (n_dates + 1) / 2
    variance = vol**2 * dt * (n_dates + 1) * (2 * n_dates + 1) / (6 * n_dates)
    d2 = (mean - np.log(strike)) / np.sqrt(variance)
    forward = np.exp(mean + variance / 2)
    return float(np.exp(-rate * expiry) * (forward * norm.cdf(d2 + np.sqrt(variance))
                                           - strike * norm.cdf(d2)))


def asian_call(spot, strike, rate, vol, expiry, n_dates=50, n_paths=50_000,
               control_variate=True, seed=0):
    """Arithmetic-average Asian call, with the geometric average as control variate."""
    rng = np.random.default_rng(seed)
    dt = expiry / n_dates
    increments = (rate - 0.5 * vol**2) * dt + vol * np.sqrt(dt) * rng.standard_normal((n_paths, n_dates))
    log_paths = np.log(spot) + increments.cumsum(axis=1)
    discount = np.exp(-rate * expiry)
    arithmetic = discount * np.maximum(np.exp(log_paths).mean(axis=1) - strike, 0)
    if not control_variate:
        return _summary(arithmetic)
    geometric = discount * np.maximum(np.exp(log_paths.mean(axis=1)) - strike, 0)
    beta = np.cov(arithmetic, geometric)[0, 1] / geometric.var(ddof=1)
    exact = geometric_asian_call(spot, strike, rate, vol, expiry, n_dates)
    return _summary(arithmetic - beta * (geometric - exact))
