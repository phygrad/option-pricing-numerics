"""Black-Scholes prices, Greeks and implied volatility."""
import numpy as np
from scipy.optimize import brentq
from scipy.stats import norm


def _d(spot, strike, rate, vol, expiry):
    d1 = (np.log(spot / strike) + (rate + 0.5 * vol**2) * expiry) / (vol * np.sqrt(expiry))
    return d1, d1 - vol * np.sqrt(expiry)


def black_scholes(spot, strike, rate, vol, expiry, kind="call"):
    d1, d2 = _d(spot, strike, rate, vol, expiry)
    sign = {"call": 1, "put": -1}[kind]
    return sign * (spot * norm.cdf(sign * d1) - strike * np.exp(-rate * expiry) * norm.cdf(sign * d2))


def greeks(spot, strike, rate, vol, expiry, kind="call"):
    d1, d2 = _d(spot, strike, rate, vol, expiry)
    sign = {"call": 1, "put": -1}[kind]
    decay = -spot * norm.pdf(d1) * vol / (2 * np.sqrt(expiry))
    return {
        "delta": sign * norm.cdf(sign * d1),
        "gamma": norm.pdf(d1) / (spot * vol * np.sqrt(expiry)),
        "vega": spot * norm.pdf(d1) * np.sqrt(expiry),
        "theta": decay - sign * rate * strike * np.exp(-rate * expiry) * norm.cdf(sign * d2),
    }


def implied_volatility(price, spot, strike, rate, expiry, kind="call"):
    """Invert Black-Scholes with a bracketed root search on [1e-6, 5]."""
    def error(vol):
        return black_scholes(spot, strike, rate, vol, expiry, kind) - price
    if error(1e-6) > 0 or error(5.0) < 0:
        raise ValueError("price is outside the no-arbitrage range for volatilities up to 500%")
    return brentq(error, 1e-6, 5.0, xtol=1e-12)
