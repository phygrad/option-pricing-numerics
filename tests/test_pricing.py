import numpy as np
import pytest

from optionpricing import (asian_call, binomial, black_scholes, crank_nicolson, european, greeks,
                           implied_volatility)
from optionpricing.montecarlo import geometric_asian_call

BASE = dict(spot=100.0, strike=105.0, rate=0.05, vol=0.2, expiry=1.0)


def test_put_call_parity():
    gap = black_scholes(**BASE) - black_scholes(**BASE, kind="put")
    assert gap == pytest.approx(100 - 105 * np.exp(-0.05))


@pytest.mark.parametrize("kind", ["call", "put"])
def test_greeks_match_finite_differences(kind):
    g, h = greeks(**BASE, kind=kind), 1e-3

    def price(**change):
        return black_scholes(**{**BASE, **change}, kind=kind)
    assert g["delta"] == pytest.approx((price(spot=100 + h) - price(spot=100 - h)) / (2 * h), abs=1e-6)
    assert g["gamma"] == pytest.approx((price(spot=100 + h) - 2 * price() + price(spot=100 - h)) / h**2, abs=1e-5)
    assert g["vega"] == pytest.approx((price(vol=0.2 + h) - price(vol=0.2 - h)) / (2 * h), rel=1e-4)
    assert g["theta"] == pytest.approx(-(price(expiry=1 + h) - price(expiry=1 - h)) / (2 * h), rel=1e-4)


@pytest.mark.parametrize("vol", [0.05, 0.2, 0.9])
def test_implied_volatility_round_trip(vol):
    args = {**BASE, "vol": vol}
    price = black_scholes(**args)
    args.pop("vol")
    assert implied_volatility(price, **args) == pytest.approx(vol, abs=1e-7)


def test_implied_volatility_rejects_arbitrage():
    with pytest.raises(ValueError):
        implied_volatility(150.0, 100.0, 105.0, 0.05, 1.0)


@pytest.mark.parametrize("kind", ["call", "put"])
def test_pde_matches_black_scholes(kind):
    assert crank_nicolson(**BASE, kind=kind) == pytest.approx(black_scholes(**BASE, kind=kind), abs=5e-3)


def test_pde_is_second_order():
    # At the money the strike sits on a node for every grid, which isolates the scheme's order.
    args = {**BASE, "strike": 100.0}
    exact = black_scholes(**args)
    errors = [abs(crank_nicolson(**args, n_space=n, n_time=n) - exact) for n in (100, 200, 400)]
    orders = np.log2(np.array(errors[:-1]) / errors[1:])
    assert np.all(np.abs(orders - 2) < 0.2)


def test_american_put_agrees_with_tree_and_has_premium():
    pde = crank_nicolson(**BASE, kind="put", american=True, n_space=800, n_time=800)
    assert pde == pytest.approx(binomial(**BASE, kind="put", american=True), abs=1e-2)
    assert pde > black_scholes(**BASE, kind="put") + 0.1


def test_american_call_without_dividends_equals_european():
    assert crank_nicolson(**BASE, american=True) == pytest.approx(black_scholes(**BASE), abs=5e-3)


@pytest.mark.parametrize("kind", ["call", "put"])
def test_monte_carlo_within_four_standard_errors(kind):
    price, error = european(**BASE, kind=kind)
    assert abs(price - black_scholes(**BASE, kind=kind)) < 4 * error


def test_variance_reduction_helps():
    assert european(**BASE)[1] < european(**BASE, antithetic=False)[1]
    assert asian_call(**BASE)[1] < 0.1 * asian_call(**BASE, control_variate=False)[1]


def test_control_variate_is_unbiased():
    fast, fast_error = asian_call(**BASE, seed=1)
    plain, plain_error = asian_call(**BASE, control_variate=False, n_paths=200_000, seed=2)
    assert abs(fast - plain) < 4 * np.hypot(fast_error, plain_error)


def test_single_date_geometric_asian_is_black_scholes():
    assert geometric_asian_call(**BASE, n_dates=1) == pytest.approx(black_scholes(**BASE))
