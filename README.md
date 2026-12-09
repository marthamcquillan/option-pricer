
# `option-pricer`

A modular Python library for pricing European and American options using binomial and trinomial trees, Black–Scholes, and finite-difference PDE methods. The library also includes implied volatility calibration and option Greeks, with an emphasis on financial theory validation, numerical correctness, and test-driven development.

## Features

### Pricing models

* Cox–Ross–Rubinstein binomial tree
* Black–Scholes closed-form solution
* Finite-difference Black–Scholes PDE solver
* Recombining trinomial trees using CRR and Jarrow–Rudd parameterizations
* American option pricing with early exercise

### Financial instruments

* European calls and puts
* American calls and puts

### Market abstraction

Explicit representation of market inputs:

* Spot price $S_0$
* Risk-free rate $r$
* Dividend yield $q$
* Volatility $\sigma$
* Time to maturity $T$

### Greeks

* Analytic Black–Scholes Greeks
* Finite-difference approximations
* Numerical delta and gamma using second-order Taylor approximations
* Daily theta using quadratic interpolation

### Implied volatility

* Newton–Raphson implied volatility solver
* Calibration to observed market option prices
* Analytic vega for iterative volatility estimation
* No-arbitrage price bounds and convergence criteria

### Numerical validation

The existing test suite covers:

* No-arbitrage bounds
* Put–call parity
* Binomial convergence to Black–Scholes
* Expiry behavior and sanity checks
* PDE convergence to analytic solution (in progress)
* CRR and JR trinomial convergence to Black–Scholes
* American option early exercise premium and intrinsic value bounds
* Numerical Greek sign and sanity checks
* Implied volatility recovery across multiple volatility levels
* Analytic vega validation using finite differences

All 13 dedicated trinomial pricing and implied volatility tests pass.

## Project Structure

```
option_pricer/
│
├── instruments.py          # Option definitions
├── market.py               # Market data container
│
└── models/
    ├── black_scholes.py     # Closed-form analytic pricing
    ├── binomial.py          # Cox–Ross–Rubinstein tree
    ├── finite_difference.py # Black–Scholes PDE solver
    ├── trinomial.py         # American pricing and numerical Greeks
    └── implied_volatility.py # Newton–Raphson volatility solver
```

Tests:

```
tests/
├── Black–Scholes validation tests
├── Binomial convergence tests
├── Finite-difference PDE tests
├── test_trinomial.py
└── test_implied_volatility.py
```

## Model Descriptions

### Black–Scholes

The Black–Scholes model prices European options by assuming the underlying asset follows a geometric Brownian motion under the risk-neutral measure. The option value satisfies a parabolic partial differential equation which admits a closed-form analytic solution. This implementation serves as both a pricing method and the reference solution used to validate numerical schemes.

### Binomial Tree

The Cox–Ross–Rubinstein binomial model discretizes the underlying price process into a recombining tree. At each step, the asset moves up or down by fixed factors, and the option value is computed by backward induction under risk-neutral probabilities. As the number of time steps increases, the European binomial price converges to the Black–Scholes price.

### Trinomial Tree

The trinomial model extends the binomial framework by allowing the underlying asset to move up, down, or remain at a middle node at each time step. The implementation supports both Cox–Ross–Rubinstein and Jarrow–Rudd parameterizations.

American options are priced through backward induction by comparing the continuation value with the intrinsic value at each node. This incorporates the possibility of early exercise.

Delta and gamma are estimated using second-order Taylor approximations, while theta is calculated using quadratic interpolation.

### Finite Difference (PDE)

The Black–Scholes equation can also be solved numerically by discretizing both time and asset price into a grid. The current implementation uses an implicit finite-difference time-stepping scheme which requires solving a tridiagonal linear system at each time step.

The solver is being validated through convergence tests against the analytic Black–Scholes solution.

### Implied Volatility

Implied volatility is estimated by solving for the volatility parameter that equates the theoretical Black–Scholes option price with an observed market price.

The implementation uses the Newton–Raphson method, with analytic vega representing the derivative of the option price with respect to volatility. The solver incorporates no-arbitrage price bounds, convergence tolerances, and safeguards against invalid volatility estimates.

## Mathematical Background

### Black–Scholes PDE

Under the risk-neutral measure, the European option price $V(S,t)$ satisfies the Black–Scholes PDE:

```math
\frac{\partial V}{\partial t}
+ (r-q)S\frac{\partial V}{\partial S}
+ \frac{1}{2}\sigma^2S^2\frac{\partial^2V}{\partial S^2}
-rV=0
```

with terminal conditions:

$$
V(S,T)=\max(S-K,0) \quad \text{(call)}
$$

$$
V(S,T)=\max(K-S,0) \quad \text{(put)}
$$

The finite-difference solver approximates the spatial derivatives using central differences and advances the solution backward in time.

### American Option Pricing

At each node of the trinomial tree, the American option value is given by:

```math
V=\max\left(
V_{\text{intrinsic}},
e^{-r\Delta t}
\left(p_uV_u+p_mV_m+p_dV_d\right)
\right)
```

where $p_u$, $p_m$, and $p_d$ represent the risk-neutral transition probabilities.

### Implied Volatility Calibration

Implied volatility is obtained by solving:

```math
V_{\text{BS}}(\sigma)-V_{\text{market}}=0
```

The Newton–Raphson iteration is given by:

```math
\sigma_{n+1}=\sigma_n-\frac{V_{\text{BS}}(\sigma_n)-V_{\text{market}}}{\text{Vega}(\sigma_n)}
```

The iteration continues until the pricing error falls below a specified tolerance.


## Dependencies

* Python 3
* NumPy
* SciPy
* pytest (for testing)

## Running Tests

Run the validation suite from the project root:

```bash
python -m pytest tests/ -v
```

## Project Goals

This project demonstrates:

* Derivative valuation and financial modeling
* European and American option pricing
* Numerical PDE and lattice methods in finance
* Market-data-driven implied volatility calibration
* Option risk sensitivities and Greeks
* Numerical optimization and convergence analysis
* Arbitrage-free pricing validation
* Software engineering practices, including modular design and testing

Rather than relying on a single pricing formula, the library implements independent pricing methodologies and provides a framework for comparing their results under theoretical constraints.

## Future Work

* Complete finite-difference solver validation
* Crank–Nicolson scheme
* Monte Carlo option pricing
* Dynamic delta hedging simulations
* Multi-leg option strategy valuation
* Volatility smile and surface modeling

