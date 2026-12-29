"""Cox-Ross-Rubinstein binomial tree, used as an independent check."""
import numpy as np


def binomial(spot, strike, rate, vol, expiry, kind="call", american=False, steps=2000):
    dt = expiry / steps
    up = np.exp(vol * np.sqrt(dt))
    probability = (np.exp(rate * dt) - 1 / up) / (up - 1 / up)
    sign = {"call": 1, "put": -1}[kind]
    prices = spot * up ** np.arange(-steps, steps + 1, 2, dtype=float)
    value = np.maximum(sign * (prices - strike), 0)
    for _ in range(steps):
        value = np.exp(-rate * dt) * (probability * value[1:] + (1 - probability) * value[:-1])
        if american:
            prices = prices[:-1] * up
            value = np.maximum(value, sign * (prices - strike))
    return float(value[0])
