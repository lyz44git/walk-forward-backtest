"""Part 9 (design/pricing_hedging_plan.md): option pricing by independent methods and discrete hedging."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import integrate, linalg, optimize
from scipy.stats import norm


# ---------------------------------------------------------------- Black-Scholes, closed form

def _d1_d2(S, K, r, sigma, T):
    d1 = (np.log(S / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T))
    return d1, d1 - sigma * np.sqrt(T)


def bs_call(S, K, r, sigma, T):
    d1, d2 = _d1_d2(S, K, r, sigma, T)
    return S * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)


def bs_put(S, K, r, sigma, T):
    return bs_call(S, K, r, sigma, T) - S + K * np.exp(-r * T)


def bs_delta(S, K, r, sigma, T):
    return norm.cdf(_d1_d2(S, K, r, sigma, T)[0])


def bs_gamma(S, K, r, sigma, T):
    return norm.pdf(_d1_d2(S, K, r, sigma, T)[0]) / (S * sigma * np.sqrt(T))


def bs_vega(S, K, r, sigma, T):
    return S * norm.pdf(_d1_d2(S, K, r, sigma, T)[0]) * np.sqrt(T)


def implied_vol(price, S, K, r, T):
    return optimize.brentq(lambda v: bs_call(S, K, r, v, T) - price, 1e-4, 3.0, xtol=1e-10)


# ---------------------------------------------------------------- Black-Scholes, Monte Carlo

def _estimate(pair_values):
    return float(pair_values.mean()), float(pair_values.std(ddof=1) / np.sqrt(len(pair_values)))


def mc_black_scholes(S, K, r, sigma, T, paths=1_000_000, seed=0, gamma_bump=0.01):
    """Exact terminal draws in antithetic pairs. Price and pathwise delta and vega; gamma by a central difference.

    Every estimate and standard error is taken over the pair averages, so the antithetic correlation is accounted for.
    """
    z = np.random.default_rng(seed).standard_normal(paths // 2)
    discount = np.exp(-r * T)
    drift, vol = (r - 0.5 * sigma ** 2) * T, sigma * np.sqrt(T)

    def terminal(spot, sign):
        return spot * np.exp(drift + sign * vol * z)

    def payoff(spot, sign):
        return discount * np.maximum(terminal(spot, sign) - K, 0.0)

    def pair(function):
        return 0.5 * (function(1.0) + function(-1.0))

    def delta(sign):
        end = terminal(S, sign)
        return discount * (end > K) * end / S

    def vega(sign):
        end = terminal(S, sign)
        return discount * (end > K) * end * (np.log(end / S) - (r + 0.5 * sigma ** 2) * T) / sigma

    h = gamma_bump * S
    gamma = pair(lambda s: (payoff(S + h, s) - 2 * payoff(S, s) + payoff(S - h, s)) / h ** 2)
    return {"price": _estimate(pair(lambda s: payoff(S, s))), "delta": _estimate(pair(delta)),
            "vega": _estimate(pair(vega)), "gamma": _estimate(gamma)}


# ---------------------------------------------------------------- Black-Scholes, finite differences

def fd_half_width(S, K, r, sigma, T):
    """Half-width of the log-price grid around the strike: six standard deviations plus moneyness and drift."""
    return 6.0 * sigma * np.sqrt(T) + abs(np.log(S / K)) + abs(r) * T


def _cubic_at(y, values, dx, at):
    """Value and first two derivatives at `at` from the cubic through the four surrounding nodes."""
    i = int(np.clip(np.searchsorted(y, at) - 2, 0, len(y) - 4))
    coefficients = np.polyfit((y[i:i + 4] - at) / dx, values[i:i + 4], 3)
    return coefficients[3], coefficients[2] / dx, 2 * coefficients[1] / dx ** 2


def fd_black_scholes(S, K, r, sigma, T, steps, half_width=None):
    """Crank-Nicolson in y = log(S/K) with the strike on a node; the first time step is two implicit half-steps.

    `steps` is both the number of space intervals (even) and of time steps. Returns price, delta and gamma.
    """
    if steps % 2:
        raise ValueError("steps must be even so that the strike is a node")
    L = fd_half_width(S, K, r, sigma, T) if half_width is None else half_width
    dx = 2 * L / steps
    y = dx * (np.arange(steps + 1) - steps // 2)
    dt = T / steps
    low = 0.5 * sigma ** 2 / dx ** 2 - (r - 0.5 * sigma ** 2) / (2 * dx)
    mid = -sigma ** 2 / dx ** 2 - r
    high = 0.5 * sigma ** 2 / dx ** 2 + (r - 0.5 * sigma ** 2) / (2 * dx)
    upper = lambda tau: K * (np.exp(y[-1]) - np.exp(-r * tau))  # noqa: E731

    def advance(v, tau, h, theta):
        n = steps - 1
        applied = low * v[:-2] + mid * v[1:-1] + high * v[2:]
        rhs = v[1:-1] + (1 - theta) * h * applied
        new_top = upper(tau + h)
        rhs[-1] += theta * h * high * new_top                # the lower boundary value is zero
        bands = np.zeros((3, n))
        bands[0, 1:] = -theta * h * high
        bands[1, :] = 1 - theta * h * mid
        bands[2, :-1] = -theta * h * low
        out = np.empty_like(v)
        out[0], out[-1] = 0.0, new_top
        out[1:-1] = linalg.solve_banded((1, 1), bands, rhs)
        return out

    v = K * np.maximum(np.exp(y) - 1.0, 0.0)
    v = advance(v, 0.0, dt / 2, 1.0)
    v = advance(v, dt / 2, dt / 2, 1.0)
    for m in range(1, steps):
        v = advance(v, m * dt, dt, 0.5)
    value, first, second = _cubic_at(y, v, dx, np.log(S / K))
    return {"price": float(value), "delta": float(first / S), "gamma": float((second - first) / S ** 2)}


# ---------------------------------------------------------------- Heston

@dataclass(frozen=True)
class Heston:
    kappa: float = 2.0
    theta: float = 0.04
    xi: float = 0.5
    rho: float = -0.7
    v0: float = 0.04


def _complex_log1p(z):
    """log(1 + z) that keeps its relative accuracy for tiny complex z, which numpy's complex log1p does not."""
    z = np.asarray(z, dtype=complex)
    small = np.abs(z) < 1e-5
    return np.where(small, z - z ** 2 / 2 + z ** 3 / 3, np.log(1 + np.where(small, 0, z)))


def heston_cf(u, S, r, T, p: Heston):
    """Characteristic function of log S_T in the formulation of Albrecher et al. (2007), written to stay accurate as xi -> 0."""
    a = u ** 2 + 1j * u
    b = p.kappa - p.rho * p.xi * 1j * u
    d = np.sqrt(b ** 2 + p.xi ** 2 * a)
    plus = b + d
    minus_over_xi2 = -a / plus                            # (b - d) / xi^2
    g = p.xi ** 2 * minus_over_xi2 / plus
    decay = np.exp(-d * T)
    log_term = _complex_log1p(g * (1 - decay) / (1 - g))
    C = 1j * u * r * T + p.kappa * p.theta * (minus_over_xi2 * T - 2 * log_term / p.xi ** 2)
    D = minus_over_xi2 * (1 - decay) / (1 - g * decay)
    return np.exp(C + D * p.v0 + 1j * u * np.log(S))


def heston_call(S, K, r, T, p: Heston, upper=400.0):
    k = np.log(K)
    forward = S * np.exp(r * T)

    def first(u):
        return (np.exp(-1j * u * k) * heston_cf(u - 1j, S, r, T, p) / (1j * u * forward)).real

    def second(u):
        return (np.exp(-1j * u * k) * heston_cf(u + 0j, S, r, T, p) / (1j * u)).real

    p1 = 0.5 + integrate.quad(first, 1e-10, upper, limit=2000, epsabs=1e-11, epsrel=1e-11)[0] / np.pi
    p2 = 0.5 + integrate.quad(second, 1e-10, upper, limit=2000, epsabs=1e-11, epsrel=1e-11)[0] / np.pi
    return float(S * p1 - K * np.exp(-r * T) * p2)


def qe_step(v, dt, p: Heston, rng):
    """One step of the variance by the quadratic-exponential scheme of Andersen (2008), switching at psi = 1.5."""
    e = np.exp(-p.kappa * dt)
    m = p.theta + (v - p.theta) * e
    s2 = v * p.xi ** 2 * e * (1 - e) / p.kappa + p.theta * p.xi ** 2 * (1 - e) ** 2 / (2 * p.kappa)
    psi = s2 / m ** 2
    out = np.empty_like(v)
    quadratic = psi <= 1.5
    if quadratic.any():
        inverse = 2 / psi[quadratic]
        b2 = inverse - 1 + np.sqrt(inverse) * np.sqrt(inverse - 1)
        out[quadratic] = m[quadratic] / (1 + b2) * (np.sqrt(b2) + rng.standard_normal(int(quadratic.sum()))) ** 2
    if (~quadratic).any():
        q = psi[~quadratic]
        prob = (q - 1) / (q + 1)
        beta = (1 - prob) / m[~quadratic]
        uniform = rng.random(len(q))
        tail = np.zeros(len(q))
        above = uniform > prob
        tail[above] = np.log((1 - prob[above]) / (1 - uniform[above])) / beta[above]
        out[~quadratic] = tail
    return out


def heston_log_step(x, v, v_next, r, dt, p: Heston, rng):
    """Log-price step of Andersen (2008) with central weights, given the variance at both ends of the step."""
    k0 = -p.rho * p.kappa * p.theta * dt / p.xi
    k1 = 0.5 * dt * (p.kappa * p.rho / p.xi - 0.5) - p.rho / p.xi
    k2 = 0.5 * dt * (p.kappa * p.rho / p.xi - 0.5) + p.rho / p.xi
    k3 = 0.5 * dt * (1 - p.rho ** 2)
    return x + r * dt + k0 + k1 * v + k2 * v_next + np.sqrt(k3 * (v + v_next)) * rng.standard_normal(len(x))


def mc_heston_terminal(S, r, T, p: Heston, paths=1_000_000, steps_per_year=100, seed=0):
    rng = np.random.default_rng(seed)
    steps = int(round(T * steps_per_year))
    dt = T / steps
    x, v = np.full(paths, np.log(S)), np.full(paths, p.v0)
    for _ in range(steps):
        v_next = qe_step(v, dt, p, rng)
        x = heston_log_step(x, v, v_next, r, dt, p, rng)
        v = v_next
    return np.exp(x)


# ---------------------------------------------------------------- discrete delta hedging

def simulate_hedge(S, K, r, sigma, T, rebalances, paths=200_000, seed=0, heston: Heston | None = None, max_dt=None):
    """Short one call, sold at the Black-Scholes price and hedged at the Black-Scholes delta `rebalances` times.

    The hedge is set at t = 0 and adjusted at the start of each later interval. Prices follow Black-Scholes at `sigma`,
    or Heston when `heston` is given (then each interval has substeps no longer than `max_dt`).
    Returns present values per path: the error before costs, and the traded value at the start, in between and at expiry,
    so that the cost at a proportional rate k is k times traded value.
    """
    rng = np.random.default_rng(seed)
    dt = T / rebalances
    discount = np.exp(-r * dt)
    spot = np.full(paths, float(S))
    variance = np.full(paths, heston.v0) if heston else None
    substeps = int(np.ceil(dt / max_dt)) if heston and max_dt else 1
    premium = bs_call(S, K, r, sigma, T)
    shares = np.full(paths, float(bs_delta(S, K, r, sigma, T)))
    cash = premium - shares * spot
    start_traded = np.abs(shares) * spot
    between = np.zeros(paths)

    def grow(values):
        if heston is None:
            return values * np.exp((r - 0.5 * sigma ** 2) * dt + sigma * np.sqrt(dt) * rng.standard_normal(paths))
        nonlocal variance
        x, h = np.log(values), dt / substeps
        for _ in range(substeps):
            next_variance = qe_step(variance, h, heston, rng)
            x = heston_log_step(x, variance, next_variance, r, h, heston, rng)
            variance = next_variance
        return np.exp(x)

    for i in range(1, rebalances):
        spot = grow(spot)
        cash *= 1 / discount
        target = bs_delta(spot, K, r, sigma, T - i * dt)
        trade = target - shares
        cash -= trade * spot
        between += np.abs(trade) * spot * np.exp(-r * i * dt)
        shares = target
    spot = grow(spot)
    cash *= 1 / discount
    final = np.exp(-r * T)
    return {"error": (cash + shares * spot - np.maximum(spot - K, 0.0)) * final, "start_traded": start_traded,
            "between_traded": between, "end_traded": np.abs(shares) * spot * final, "premium": float(premium)}


def discrete_hedge_sd(S, K, r, sigma, T, rebalances):
    """Boyle and Emanuel (1980), Derman and Kamal (1999): sqrt(pi/4) x vega x sigma / sqrt(N)."""
    return float(np.sqrt(np.pi / 4) * bs_vega(S, K, r, sigma, T) * sigma / np.sqrt(rebalances))


def leland_number(cost, sigma, T, rebalances):
    """Leland's (1985) adjustment to variance, with `cost` the one-way proportional cost."""
    return float(np.sqrt(8 / np.pi) * cost / (sigma * np.sqrt(T / rebalances)))


def leland_cost(S, K, r, sigma, T, cost, rebalances):
    """Premium needed for the costs of rebalancing: price at Leland's adjusted volatility minus the Black-Scholes price."""
    adjusted = sigma * np.sqrt(1 + leland_number(cost, sigma, T, rebalances))
    return float(bs_call(S, K, r, adjusted, T) - bs_call(S, K, r, sigma, T))
