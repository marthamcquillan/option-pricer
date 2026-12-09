
import numpy as np

from option_pricer.models.trinomial import (
    american_trinomial_and_greeks
)
from option_pricer.models.implied_volatility import black_scholes


def test_american_call_convergence():
    """American calls without dividends converge to Black-Scholes."""

    result = american_trinomial_and_greeks(
        100, 100, 1, 0.05, 0, 0.20, True, True, 200
    )

    expected = black_scholes(
        100, 100, 1, 0.05, 0, 0.20, "call"
    )

    assert abs(result["price"] - expected) < 0.02


def test_american_put_early_exercise():
    """American puts should be worth at least European puts."""

    result = american_trinomial_and_greeks(
        100, 100, 1, 0.05, 0, 0.20, False, True, 200
    )

    european_price = black_scholes(
        100, 100, 1, 0.05, 0, 0.20, "put"
    )

    assert result["price"] >= european_price


def test_intrinsic_value_bound():
    """American option prices cannot fall below intrinsic value."""

    result = american_trinomial_and_greeks(
        80, 100, 1, 0.05, 0, 0.20, False, True, 100
    )

    assert result["price"] >= 20


def test_numerical_greeks():
    """Check expected Greek signs for an at-the-money call."""

    result = american_trinomial_and_greeks(
        100, 100, 1, 0.05, 0, 0.20, True, True, 100
    )

    assert 0 < result["delta"] < 1
    assert result["gamma"] > 0
    assert result["theta_1day"] < 0

    for key in ["price", "delta", "gamma", "theta_1day"]:
        assert np.isfinite(result[key])


def test_jr_parameterization():
    """Check JR trinomial convergence to Black-Scholes."""

    result = american_trinomial_and_greeks(
        100, 100, 1, 0.05, 0, 0.20, True, False, 200
    )

    expected = black_scholes(
        100, 100, 1, 0.05, 0, 0.20, "call"
    )

    assert abs(result["price"] - expected) < 0.05
