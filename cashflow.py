from functools import lru_cache

from numba import njit

from config import Config
from data import Application


@njit(cache=True)
def _realized_cashflow(amount: float, rate: float, default_period: int,
                       term: int, lgd: float, funding: float) -> tuple[float, float]:
    """Вычисляет прибыль и потери для одного возможного исхода кредита."""
    paid = default_period - 1 if default_period else term
    ead_at_default = amount * (1 - paid / term) if default_period else 0.0
    loss = ead_at_default * lgd
    total_weight = term * (term + 1) / 2
    interest_weight = paid * (2 * term - paid + 1) / 2 / total_weight
    funded = default_period if default_period else term
    funding_weight = funded * (2 * term - funded + 1) / 2 / total_weight
    profit = amount * (rate * interest_weight - funding * funding_weight) - loss
    return profit, loss


def realized_cashflow(application: Application, default_period: int, config: Config) -> tuple[float, float]:
    """Возвращает чистую прибыль и потери; 0 означает полное погашение."""
    return _realized_cashflow(application.loan_amount, application.rate, default_period,
                              config.term, config.lgd, config.funding)


@njit(cache=True)
def _expected_cashflow(pd: float, amount: float, rate: float, term: int,
                       lgd: float, funding: float) -> tuple[float, float]:
    """Усредняет денежные потоки по распределению момента дефолта."""
    conditional_period_pd = 1 - (1 - pd) ** (1 / term)
    profit, loss = 0.0, 0.0
    survival = 1.0
    for period in range(1, term + 1):
        probability = survival * conditional_period_pd
        p, l = _realized_cashflow(amount, rate, period, term, lgd, funding)
        profit += probability * p
        loss += probability * l
        survival *= 1 - conditional_period_pd
    p, _ = _realized_cashflow(amount, rate, 0, term, lgd, funding)
    return profit + survival * p, loss


@lru_cache(maxsize=10_000)
def expected_cashflow(application: Application, config: Config) -> tuple[float, float]:
    """Возвращает математическое ожидание прибыли и потерь."""
    return _expected_cashflow(application.pd, application.loan_amount, application.rate,
                              config.term, config.lgd, config.funding)


def expected_loss(application: Application, config: Config) -> float:
    """Ожидаемые потери с учетом погашения долга."""
    return expected_cashflow(application, config)[1]


def expected_profit(application: Application, config: Config) -> float:
    """Ожидаемая прибыль с учетом момента дефолта."""
    return expected_cashflow(application, config)[0]
