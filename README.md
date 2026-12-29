# Option pricing numerics

European, American and Asian options priced in four ways, with every method checked against another.

![Convergence of the PDE and Monte Carlo methods](examples/convergence.png)

| Method | Options | Notes |
| --- | --- | --- |
| Closed form | European | Prices, Greeks, implied volatility |
| Crank-Nicolson PDE | European, American | Second order for European options, with Rannacher start-up |
| Binomial tree | European, American | Independent check on the PDE |
| Monte Carlo | European, arithmetic Asian | Antithetic paths, geometric-average control variate |

## Results

For an at-the-money one-year call (spot 100, rate 5%, volatility 20%):

- The PDE error falls from 5.3e-2 to 2.0e-4 as the grid goes from 50 to 800 points, which is second-order convergence.
- Antithetic paths halve the variance of the European estimate for the same number of paths.
- The control variate cuts the variance of the Asian estimate about 1,300 times.

## Use

```bash
pip install -e ".[dev]"
pytest
python examples/convergence.py
```

```python
from optionpricing import black_scholes, crank_nicolson

black_scholes(100, 105, 0.05, 0.2, 1.0, kind="put")
crank_nicolson(100, 105, 0.05, 0.2, 1.0, kind="put", american=True)
```

## Limits

All methods assume constant volatility and rate, and no dividends. American exercise is imposed by projection, which is first order in time. The code is for study and has not been used with market data.
