
import pytest

from option_pricer.models.implied_volatility import (
    black_scholes,
    newton_raphson,
    vega
)


@pytest.mark.parametrize("option_type", ["call", "put"])
@pytest.mark.parametrize("sigma", [0.10, 0.20, 0.50])
def test_implied_volatility_recovery(option_type, sigma):
    """Recover known volatility from theoretical option prices."""

    market_price = black_scholes(
        100, 100, 1, 0.05, 0.02, sigma, option_type
    )

    implied_vol = newton_raphson(
        100, 100, 1, 0.05, 0.02,
        market_price, option_type
    )

    assert abs(implied_vol - sigma) < 1e-6


def test_invalid_market_price():
    """Reject market prices outside no-arbitrage bounds."""

    with pytest.raises(ValueError):
        newton_raphson(
            100, 100, 1, 0.05, 0, 110, "call"
        )


def test_vega():
    """Compare analytic vega with a finite-difference estimate."""

    sigma = 0.20
    h = 1e-5

    price_up = black_scholes(
        100, 100, 1, 0.05, 0, sigma + h, "call"
    )

    price_down = black_scholes(
        100, 100, 1, 0.05, 0, sigma - h, "call"
    )

    numerical_vega = (price_up - price_down) / (2 * h)

    analytic_vega = vega(
        100, 100, 1, 0.05, 0, sigma
    )

    assert abs(numerical_vega - analytic_vega) < 1e-5
