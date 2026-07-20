"""
Implementation of Finite Difference Algorithm

The finite difference pricer solves the Black–Scholes partial differential equation
numerically instead of using the closed form formula (already implemented in black-scholes.py.)
The stock price domain is discretized into a grid of stock values and time steps, and the option value is
computed backward in time starting from the terminal payoff at maturity. At each
time step, the spatial derivatives in the Black–Scholes equation are approximated
using central differences, which produces a tridiagonal linear system. The fully
implicit (Backward Euler) time scheme requires solving this linear system at every
time step using the Thomas algorithm. After stepping backward to time t=0, the
option price is obtained by interpolating the grid value at the current spot price.

"""


import math

import numpy as np

from option_pricer.instruments import Option
from option_pricer.market import Market


def payoff_function(mkt: Market, opt: Option, S: float) -> float:
    """Return the option payoff at maturity."""
    K = opt.K

    if opt.kind == "call":
        return max(0.0, S - K)
    elif opt.kind == "put":
        return max(0.0, K - S)
    else:
        raise ValueError(f"Unknown option kind: {opt.kind!r}")


def apply_boundaries(
    mkt: Market,
    opt: Option,
    S_max: float,
    t: float,
) -> tuple[float, float]:
    """
    Return the lower and upper boundary values at time t.

    Parameters
    ----------
    mkt:
        Market parameters.
    opt:
        European option being priced.
    S_max:
        Maximum stock price represented by the grid.
    t:
        Current calendar time, where t=0 is today and t=T is maturity.

    Returns
    -------
    tuple[float, float]
        Option values at S=0 and S=S_max.
    """
    remaining_time = max(opt.T - t, 0.0)

    discounted_strike = opt.K * math.exp(-mkt.r * remaining_time)
    discounted_stock_max = S_max * math.exp(-mkt.q * remaining_time)

    if opt.kind == "call":
        lower_boundary = 0.0
        upper_boundary = max(
            0.0,
            discounted_stock_max - discounted_strike,
        )
    elif opt.kind == "put":
        lower_boundary = discounted_strike
        upper_boundary = 0.0
    else:
        raise ValueError(f"Unknown option kind: {opt.kind!r}")

    return lower_boundary, upper_boundary


def thomas_solve(
    lower: np.ndarray,
    diagonal: np.ndarray,
    upper: np.ndarray,
    rhs: np.ndarray,
) -> np.ndarray:
    """
    Solve a tridiagonal linear system using the Thomas algorithm.

    The system has the form

        diagonal[i] * x[i]
        + lower[i - 1] * x[i - 1]
        + upper[i] * x[i + 1]
        = rhs[i].

    Parameters
    ----------
    lower:
        Lower diagonal, with length n - 1.
    diagonal:
        Main diagonal, with length n.
    upper:
        Upper diagonal, with length n - 1.
    rhs:
        Right-hand-side vector, with length n.

    Returns
    -------
    np.ndarray
        Solution vector.
    """
    lower = np.asarray(lower, dtype=float)
    diagonal = np.asarray(diagonal, dtype=float)
    upper = np.asarray(upper, dtype=float)
    rhs = np.asarray(rhs, dtype=float)

    n = len(diagonal)

    if n == 0:
        return np.array([], dtype=float)

    if len(rhs) != n:
        raise ValueError("rhs and diagonal must have the same length.")

    if len(lower) != n - 1 or len(upper) != n - 1:
        raise ValueError(
            "lower and upper diagonals must have length n - 1."
        )

    modified_diagonal = diagonal.copy()
    modified_rhs = rhs.copy()

    tolerance = 1e-14

    # Forward elimination
    for i in range(1, n):
        pivot = modified_diagonal[i - 1]

        if abs(pivot) < tolerance:
            raise np.linalg.LinAlgError(
                "Zero or near-zero pivot encountered in Thomas algorithm."
            )

        multiplier = lower[i - 1] / pivot

        modified_diagonal[i] -= multiplier * upper[i - 1]
        modified_rhs[i] -= multiplier * modified_rhs[i - 1]

    if abs(modified_diagonal[-1]) < tolerance:
        raise np.linalg.LinAlgError(
            "Zero or near-zero pivot encountered in Thomas algorithm."
        )

    # Back substitution
    solution = np.empty(n, dtype=float)
    solution[-1] = modified_rhs[-1] / modified_diagonal[-1]

    for i in range(n - 2, -1, -1):
        if abs(modified_diagonal[i]) < tolerance:
            raise np.linalg.LinAlgError(
                "Zero or near-zero pivot encountered in Thomas algorithm."
            )

        solution[i] = (
            modified_rhs[i] - upper[i] * solution[i + 1]
        ) / modified_diagonal[i]

    return solution


def implicit_fd_pricer(
    opt: Option,
    mkt: Market,
    S_max: float | None = None,
    M: int = 400,
    N: int = 400,
) -> float:
    """
    Price a European option with an implicit finite-difference method.

    Parameters
    ----------
    opt:
        European call or put.
    mkt:
        Market parameters.
    S_max:
        Upper bound of the stock-price grid. When omitted, a conservative
        value based on the strike and current spot price is used.
    M:
        Number of stock-price intervals. The grid contains M + 1 points.
    N:
        Number of time intervals.

    Returns
    -------
    float
        Estimated option price at the current spot price.
    """
    if opt.style != "european":
        raise ValueError(
            "The finite-difference pricer currently supports only "
            "European options."
        )

    if opt.K <= 0.0:
        raise ValueError("Strike price must be positive.")

    if mkt.S0 < 0.0:
        raise ValueError("Spot price cannot be negative.")

    if opt.T <= 0.0:
        return payoff_function(mkt, opt, mkt.S0)

    if M < 2:
        raise ValueError("M must be at least 2.")

    if N < 1:
        raise ValueError("N must be at least 1.")

    # Under zero volatility, the terminal stock price is deterministic.
    if mkt.sigma <= 0.0:
        forward_stock = mkt.S0 * math.exp((mkt.r - mkt.q) * opt.T)
        discounted_payoff = payoff_function(
            mkt,
            opt,
            forward_stock,
        ) * math.exp(-mkt.r * opt.T)

        return discounted_payoff

    if S_max is None:
        # Keep the current spot comfortably inside the numerical domain.
        S_max = max(
            4.0 * opt.K,
            4.0 * mkt.S0,
            opt.K + 6.0 * mkt.sigma * mkt.S0 * math.sqrt(opt.T),
        )

    if S_max <= mkt.S0:
        raise ValueError("S_max must be greater than the current spot price.")

    dS = S_max / M
    dt = opt.T / N

    stock_grid = np.linspace(0.0, S_max, M + 1)

    # Terminal condition V(S, T) = payoff(S).
    values = np.array(
        [payoff_function(mkt, opt, S) for S in stock_grid],
        dtype=float,
    )

    # Interior grid indices j = 1, ..., M - 1.
    j = np.arange(1, M, dtype=float)

    sigma_squared_j_squared = (mkt.sigma ** 2) * (j ** 2)
    drift_j = (mkt.r - mkt.q) * j

    # Backward Euler matrix coefficients:
    #
    # lower_j * V_{j-1}^n
    # + diagonal_j * V_j^n
    # + upper_j * V_{j+1}^n
    # = V_j^{n+1}
    lower_full = -0.5 * dt * (
        sigma_squared_j_squared - drift_j
    )

    diagonal = 1.0 + dt * (
        sigma_squared_j_squared + mkt.r
    )

    upper_full = -0.5 * dt * (
        sigma_squared_j_squared + drift_j
    )

    # Only M - 2 coefficients lie strictly inside the tridiagonal system.
    lower = lower_full[1:]
    upper = upper_full[:-1]

    # Step backward from t=T-dt to t=0.
    for time_index in range(N - 1, -1, -1):
        current_time = time_index * dt

        lower_boundary, upper_boundary = apply_boundaries(
            mkt=mkt,
            opt=opt,
            S_max=S_max,
            t=current_time,
        )

        rhs = values[1:M].copy()

        # Move known boundary terms onto the right-hand side.
        rhs[0] -= lower_full[0] * lower_boundary
        rhs[-1] -= upper_full[-1] * upper_boundary

        interior_values = thomas_solve(
            lower=lower,
            diagonal=diagonal,
            upper=upper,
            rhs=rhs,
        )

        values[0] = lower_boundary
        values[1:M] = interior_values
        values[M] = upper_boundary

    # S0 generally lies between grid nodes, so interpolate.
    price = np.interp(mkt.S0, stock_grid, values)

    return float(price)