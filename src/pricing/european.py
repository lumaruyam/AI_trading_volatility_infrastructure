"""
European option pricer — Black-Scholes with continuous dividend/carry yield.

All downstream analytics must call these functions rather than reimplementing
the formulas elsewhere.

Unit conventions (explicit and stable):
  delta        ∂V/∂S                  dimensionless, range [−1, 1]
  gamma        ∂²V/∂S²                per unit of S
  vega         ∂V/∂σ per 1 percentage-point move in vol (= raw_vega / 100)
  theta        ∂V/∂t per calendar day (negative for long options in normal regimes)
  dollar_gamma Γ × S² × multiplier
  dollar_vega  vega × multiplier
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from scipy.stats import norm

from src.pricing.models import PricingResult

N = norm.cdf
n = norm.pdf


@dataclass(frozen=True)
class EuropeanInputs:
    S: float           # Reference spot price
    K: float           # Strike price
    T: float           # Maturity in years (act/365)
    r: float           # Risk-free rate (continuous, annual)
    q: float           # Dividend / carry yield (continuous, annual)
    sigma: float       # Implied volatility
    option_type: str   # "C" (call) or "P" (put)
    multiplier: float = 100.0


# Backward-compatibility alias — downstream code that imports EuropeanResult still works.
EuropeanResult = PricingResult


def price_european(inputs: EuropeanInputs) -> PricingResult:
    """
    Price a European option and compute all first/second-order Greeks.

    C = S·e^(−qT)·N(d1) − K·e^(−rT)·N(d2)
    P = K·e^(−rT)·N(−d2) − S·e^(−qT)·N(−d1)
    d1 = [ln(S/K) + (r − q + σ²/2)·T] / (σ√T)
    d2 = d1 − σ√T
    """
    S, K, T, r, q, sigma = inputs.S, inputs.K, inputs.T, inputs.r, inputs.q, inputs.sigma

    if T <= 0:
        price = _intrinsic_value(S, K, inputs.option_type)
        return PricingResult(
            price=price,
            delta=_intrinsic_delta(S, K, inputs.option_type),
            gamma=0.0, vega=0.0, theta=0.0,
            dollar_gamma=0.0, dollar_vega=0.0,
            model_name="black_scholes",
            rho=0.0, d1=0.0, d2=0.0,
        )

    sqrt_T = math.sqrt(T)
    d1 = (math.log(S / K) + (r - q + 0.5 * sigma ** 2) * T) / (sigma * sqrt_T)
    d2 = d1 - sigma * sqrt_T

    disc_r = math.exp(-r * T)
    disc_q = math.exp(-q * T)

    if inputs.option_type == "C":
        price = S * disc_q * N(d1) - K * disc_r * N(d2)
        delta = disc_q * N(d1)
        rho = K * T * disc_r * N(d2)
    elif inputs.option_type == "P":
        price = K * disc_r * N(-d2) - S * disc_q * N(-d1)
        delta = -disc_q * N(-d1)
        rho = -K * T * disc_r * N(-d2)
    else:
        raise ValueError(f"option_type must be 'C' or 'P', got {inputs.option_type!r}")

    gamma = disc_q * n(d1) / (S * sigma * sqrt_T)

    raw_vega = S * disc_q * n(d1) * sqrt_T    # Per 1 unit of σ (per 100% vol move)
    vega = raw_vega / 100.0                     # Per 1 percentage-point vol move

    if inputs.option_type == "C":
        theta_annual = (
            -S * disc_q * n(d1) * sigma / (2 * sqrt_T)
            - r * K * disc_r * N(d2)
            + q * S * disc_q * N(d1)
        )
    else:
        theta_annual = (
            -S * disc_q * n(d1) * sigma / (2 * sqrt_T)
            + r * K * disc_r * N(-d2)
            - q * S * disc_q * N(-d1)
        )
    theta = theta_annual / 365.0

    dollar_gamma = gamma * S ** 2 * inputs.multiplier
    dollar_vega = vega * inputs.multiplier

    return PricingResult(
        price=price, delta=delta, gamma=gamma,
        vega=vega, theta=theta,
        dollar_gamma=dollar_gamma, dollar_vega=dollar_vega,
        model_name="black_scholes",
        rho=rho, d1=d1, d2=d2,
    )


def local_pnl_approximation(
    result: PricingResult,
    dS: float,
    d_sigma_pct: float,
    dt_days: float,
) -> float:
    """
    Local PnL approximation from Greeks:
      ΔV ≈ Δ·dS + ½·Γ·dS² + vega·dσ_pct + Θ·dt

    Args:
        result:       PricingResult from price_european
        dS:           spot move in currency units
        d_sigma_pct:  vol move in percentage points (e.g. 1.0 = 1 vol point)
        dt_days:      time elapsed in calendar days
    """
    return (
        result.delta * dS
        + 0.5 * result.gamma * dS ** 2
        + result.vega * d_sigma_pct
        + result.theta * dt_days
    )


def _intrinsic_value(S: float, K: float, option_type: str) -> float:
    if option_type == "C":
        return max(S - K, 0.0)
    return max(K - S, 0.0)


def _intrinsic_delta(S: float, K: float, option_type: str) -> float:
    if option_type == "C":
        return 1.0 if S > K else 0.0
    return -1.0 if S < K else 0.0
