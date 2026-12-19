from config import Config
from simulator import Decision


def calculate_metrics(decisions: list[Decision], config: Config) -> dict[str, float]:
    """Вычисляет прибыль, риск и использование ресурсов за эпизод."""
    approved = sum(d.approved for d in decisions)
    issued = sum(d.application.loan_amount for d in decisions if d.approved)
    el = sum(d.expected_loss for d in decisions)
    profit = sum(d.expected_profit for d in decisions)
    realized = sum(d.realized_profit for d in decisions)
    return {
        'expected_profit': profit,
        'realized_profit': realized,
        'roi': realized / issued if issued else 0.0,
        'approval_rate': approved / len(decisions) if decisions else 0.0,
        'preliminary_approval_rate': sum(d.preliminary_approved for d in decisions) / len(decisions) if decisions else 0.0,
        'resource_rejection_rate': sum(d.preliminary_approved and not d.approved for d in decisions) / len(decisions) if decisions else 0.0,
        'default_rate': sum(d.default_indicator for d in decisions) / approved if approved else 0.0,
        'expected_loss': el,
        'realized_loss': sum(d.realized_loss for d in decisions),
        'loss_rate': el / issued if issued else 0.0,
        'budget_utilization': issued / config.budget,
        'loss_utilization': el / config.loss_limit,
        'budget_violation': max(0.0, issued - config.budget),
        'loss_violation': max(0.0, el - config.loss_limit),
    }


def trajectory_metrics(decisions: list[Decision], config: Config) -> dict:
    """Динамика доступной на момент заявки ожидаемой прибыли и расхода."""
    import numpy as np
    result = {
        'expected_profit': np.cumsum([d.expected_profit for d in decisions]),
        'budget_utilization': np.array([1 - d.budget_remaining / config.budget for d in decisions]),
        'loss_utilization': np.array([1 - d.loss_remaining / config.loss_limit for d in decisions]),
    }
    if decisions and decisions[0].dual_before is not None:
        dual_before = np.asarray([d.dual_before for d in decisions])
        result['lambda_budget'] = dual_before[:, 0]
        result['mu_loss'] = dual_before[:, 1]
        result['reference_cutoff'] = reference_cutoffs(dual_before[:, 0], dual_before[:, 1], config)
    return result


from functools import lru_cache


@lru_cache(maxsize=8)
def _reference_grid(config: Config):
    """Фиксированная эталонная ставка — середина исходного диапазона."""
    import numpy as np
    from cashflow import expected_cashflow
    from data import Application
    pd = np.linspace(0.0, 1.0, 10_001)
    rate = (config.rate_min + config.rate_max) / 2
    # Cashflow линеен по сумме, поэтому достаточно кредита в 1 рубль.
    flows = np.array([expected_cashflow(Application(float(p), 1.0, rate), config) for p in pd])
    return pd, flows[:, 0], flows[:, 1]


def reference_cutoffs(lambdas, mus, config: Config):
    """Максимальный PD на сетке при фиксированной исходной средней ставке.

    Только диагностика (не правило выдачи); ноль также обозначает отсутствие
    допустимого PD. Не учитывает жёсткие ограничения на остатки.
    """
    import numpy as np
    pd, profit, loss = _reference_grid(config)
    # При фиксированной ставке profit не возрастает, а EL не убывает с PD.
    # Векторизованный двоичный поиск первого отрицательного/нулевого score.
    lo = np.zeros(len(lambdas), dtype=int)
    hi = np.full(len(lambdas), len(pd), dtype=int)
    while np.any(lo < hi):
        mid = (lo + hi) // 2
        safe_mid = np.minimum(mid, len(pd) - 1)
        passes = profit[safe_mid] - lambdas - mus * loss[safe_mid] > 0
        active = lo < hi
        lo = np.where(active & passes, mid + 1, lo)
        hi = np.where(active & ~passes, mid, hi)
    return pd[np.maximum(0, lo - 1)]
