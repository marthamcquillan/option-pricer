
import numpy as np


def payoff_helper(stock_price, strike, isCall):
    """Calculate the intrinsic value of an option."""
    if isCall:
        return np.maximum(stock_price - strike, 0)
    return np.maximum(strike - stock_price, 0)


def american_trinomial_and_greeks(
    spot, strike, T, r, div, volatility, isCall, isCRR, n):


    if n < 2:
        raise ValueError("At least two time steps are required.")

    dt = T / n
    mu = r - div
    sigma = volatility

    # CRR parameterization
    if isCRR:
        a = np.exp(sigma * np.sqrt(dt / 2))
        b = np.exp(-sigma * np.sqrt(dt / 2))
        growth = np.exp(mu * dt / 2)

        p_up = ((growth - b) / (a - b))**2
        p_down = ((a - growth) / (a - b))**2
        p_middle = 1 - p_up - p_down

        u = np.exp(sigma * np.sqrt(2 * dt))
        m = 1.0

    # JR parameterization
    else:
        p_up = 0.25
        p_down = 0.25
        p_middle = 0.50

        m = np.exp((mu - sigma**2 / 2) * dt)
        u = m * np.exp(sigma * np.sqrt(2 * dt))

    # Extend the tree backward by one step
    S_prime = spot / m
    N = n + 1

    stock_tree = []

    for i in range(N + 1):
        prices = np.array([
            S_prime * m**i * (u / m)**j
            for j in range(-i, i + 1)
        ])
        stock_tree.append(prices)

    # Terminal payoff
    option_values = payoff_helper(
        stock_tree[-1], strike, isCall
    )

    values_t0 = None
    values_t1 = None

    # Backward induction with early exercise
    for i in range(N - 1, 0, -1):

        current_values = []

        for j in range(2 * i + 1):

            continuation = np.exp(-r * dt) * (
                p_down * option_values[j]
                + p_middle * option_values[j + 1]
                + p_up * option_values[j + 2]
            )

            exercise = payoff_helper(
                stock_tree[i][j], strike, isCall
            )

            current_values.append(
                max(continuation, exercise)
            )

        option_values = np.array(current_values)

        if i == 2:
            values_t1 = option_values.copy()

        if i == 1:
            values_t0 = option_values.copy()

    # Delta and gamma using a second-order Taylor system
    S_minus, S0, S_plus = stock_tree[1]
    V_minus, V0, V_plus = values_t0

    A = np.array([
        [S_plus - S0, 0.5 * (S_plus - S0)**2],
        [S_minus - S0, 0.5 * (S_minus - S0)**2]
    ])

    b = np.array([
        V_plus - V0,
        V_minus - V0
    ])

    delta, gamma = np.linalg.solve(A, b)

    # Theta using quadratic interpolation
    S1, S2, S3 = stock_tree[2][1:4]
    V1, V2, V3 = values_t1[1:4]

    A_theta = np.array([
        [S1**2, S1, 1],
        [S2**2, S2, 1],
        [S3**2, S3, 1]
    ])

    b_theta = np.array([V1, V2, V3])

    a, b_coef, c = np.linalg.solve(A_theta, b_theta)

    V_next = a * S0**2 + b_coef * S0 + c

    theta_1day = ((V_next - V0) / dt) / 365

    return {
        "price": V0,
        "delta": delta,
        "gamma": gamma,
        "theta_1day": theta_1day,
        "delta_gamma_matrix": A,
        "delta_gamma_rhs": b,
        "theta_matrix": A_theta,
        "theta_rhs": b_theta,
        "theta_coefficients": (a, b_coef, c),
        "V_next": V_next,
        "dt": dt
    }
