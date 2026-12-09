
import numpy as np
from scipy.stats import norm


def black_scholes(S, K, T, r, q, sigma, option_type):
    """Calculate the Black-Scholes price of a European option."""

    d1 = (
        np.log(S / K) + (r - q + 0.5 * sigma**2) * T
    ) / (sigma * np.sqrt(T))

    d2 = d1 - sigma * np.sqrt(T)

    if option_type == "call":
        price = (
            S * np.exp(-q * T) * norm.cdf(d1)
            - K * np.exp(-r * T) * norm.cdf(d2)
        )

    elif option_type == "put":
        price = (
            K * np.exp(-r * T) * norm.cdf(-d2)
            - S * np.exp(-q * T) * norm.cdf(-d1)
        )

    else:
        raise ValueError("option_type must be 'call' or 'put'")

    return price


def vega(S, K, T, r, q, sigma):
    """Calculate the sensitivity of option price to volatility."""

    d1 = (
        np.log(S / K) + (r - q + 0.5 * sigma**2) * T
    ) / (sigma * np.sqrt(T))

    return S * np.exp(-q * T) * np.sqrt(T) * norm.pdf(d1)


def newton_raphson(
    S, K, T, r, q, market_price, option_type,
    initial_guess=0.30, tol=1e-8, max_iter=100):

    if min(S, K, T, initial_guess, tol) <= 0:
        raise ValueError("Inputs must be positive.")

    discounted_spot = S * np.exp(-q * T)
    discounted_strike = K * np.exp(-r * T)

    # Check no-arbitrage price bounds
    if option_type == "call":
        lower = max(discounted_spot - discounted_strike, 0)
        upper = discounted_spot

    elif option_type == "put":
        lower = max(discounted_strike - discounted_spot, 0)
        upper = discounted_strike

    else:
        raise ValueError("option_type must be 'call' or 'put'")

    if not lower < market_price < upper:
        raise ValueError(
            "Market price must lie strictly within no-arbitrage bounds."
        )

    sigma = initial_guess

    for _ in range(max_iter):

        price = black_scholes(S, K, T, r, q, sigma, option_type)
        error = price - market_price

        if abs(error) < tol:
            return sigma

        v = vega(S, K, T, r, q, sigma)

        if abs(v) < 1e-12:
            raise ValueError("Vega too small for Newton-Raphson")

        sigma = sigma - error / v

        if sigma <= 0:
            raise ValueError(
                "Newton-Raphson produced nonpositive volatility"
            )

    raise ValueError("Newton-Raphson did not converge")
