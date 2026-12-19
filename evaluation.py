from itertools import product

import numpy as np
from numba import njit
from cashflow import expected_cashflow

from banks import Bank, ApprovalRateBank, LossBasedBank, ProfitBasedBank, AdaptiveDualBank
from banks.adaptive_dual import dual_decide, dual_update
from config import Config, CUTOFF_STEP, DUAL_LAMBDA_GRID, DUAL_MU_GRID, DUAL_ETA_GRID
from data import Episode
from metrics import calculate_metrics
from simulator import simulate


def evaluate(bank: Bank, episodes: list[Episode], config: Config) -> list[dict[str, float]]:
    """Возвращает метрики по независимым эпизодам."""
    return [calculate_metrics(simulate(bank, episode, config), config) for episode in episodes]


def summarize(rows: list[dict[str, float]]) -> dict[str, float]:
    """Средние и стандартные отклонения метрик по эпизодам."""
    return {
        f'{key}_{stat}': float(func([row[key] for row in rows]))
        for key in rows[0]
        for stat, func in [('mean', np.mean), ('std', lambda x: np.std(x, ddof=1) if len(x) > 1 else 0.0)]
    }


@njit(cache=True)
def score_cutoffs(pd: np.ndarray, amounts: np.ndarray, profits: np.ndarray,
                  losses: np.ndarray, grid: np.ndarray, budget: float,
                  loss_limit: float) -> np.ndarray:
    """Вычисляет средние метрики порогов с теми же правилами выдачи."""
    result = np.zeros((len(grid), 4))
    n, horizon = pd.shape
    for k in range(len(grid)):
        for j in range(n):
            b, l = budget, loss_limit
            count, profit, issued, el = 0, 0.0, 0.0, 0.0
            for t in range(horizon):
                amount = amounts[j, t]
                loss = losses[j, t]
                if pd[j, t] <= grid[k] and amount <= b and loss <= l:
                    b -= amount
                    l -= loss
                    count += 1
                    profit += profits[j, t]
                    issued += amount
                    el += loss
            result[k, 0] += count / horizon
            result[k, 1] += profit
            result[k, 2] += issued / budget
            result[k, 3] += el / issued if issued else 0.0
    return result / n


def tune_banks(episodes: list[Episode], config: Config) -> list[Bank]:
    """Подбирает статические пороги на validation текущего эпизода."""
    grid = np.arange(round(1 / CUTOFF_STEP) + 1, dtype=float) / round(1 / CUTOFF_STEP)
    pd = np.array([[a.pd for a in ep.applications] for ep in episodes])
    amounts = np.array([[a.loan_amount for a in ep.applications] for ep in episodes])
    flows = np.array([[expected_cashflow(a, config) for a in ep.applications] for ep in episodes])
    indices = np.searchsorted(grid, pd.ravel(), side='left')
    grid = grid[np.unique(np.concatenate(([0], indices)))]
    scores = score_cutoffs(pd, amounts, flows[:, :, 0], flows[:, :, 1], grid,
                           config.budget, config.loss_limit)
    profitable = [i for i in range(len(grid)) if scores[i, 1] >= config.min_expected_profit]
    approval = max(profitable, key=lambda i: (scores[i, 0], scores[i, 1], -i))
    feasible = [i for i in profitable if scores[i, 2] >= config.min_budget_utilization]
    if feasible:
        loss = min(feasible, key=lambda i: (scores[i, 3], -scores[i, 1], i))
    else:
        # Цель 90% недостижима в пределах cutoff-сетки при текущих ресурсах.
        # Сначала максимизируем достижимую загрузку, затем минимизируем EL/выдачи.
        loss = min(profitable, key=lambda i: (-scores[i, 2], scores[i, 3], -scores[i, 1], i))
    profit = max(range(len(grid)), key=lambda i: (scores[i, 1], -i))
    return [ApprovalRateBank(float(grid[approval])), LossBasedBank(float(grid[loss]), validation_target_met=bool(feasible),
                                                   validation_utilization=float(scores[loss, 2])),
            ProfitBasedBank(float(grid[profit]))]


@njit(cache=True)
def score_dual_parameters(amounts: np.ndarray, profits: np.ndarray, losses: np.ndarray,
                          grid: np.ndarray, budget: float, loss_limit: float,
                          horizon: int) -> np.ndarray:
    """Validation: ожидаемая прибыль при точном онлайн-правиле Algorithm 1."""
    scores = np.zeros(len(grid))
    for k in range(len(grid)):
        lambda_initial, mu_initial, eta = grid[k]
        for j in range(len(amounts)):
            b, l = budget, loss_limit
            lam, mu = lambda_initial, mu_initial
            for t in range(amounts.shape[1]):
                amount, profit, loss = amounts[j, t], profits[j, t], losses[j, t]
                preliminary = dual_decide(profit, amount, loss, lam, mu)
                if preliminary and amount <= b and loss <= l:
                    b -= amount
                    l -= loss
                    scores[k] += profit
                lam, mu = dual_update(lam, mu, preliminary, amount, loss, eta,
                                      budget / horizon, loss_limit / horizon)
    return scores / len(amounts)


def tune_adaptive(episodes: list[Episode], config: Config) -> AdaptiveDualBank:
    """Подбирает начальные множители и общую eta исключительно на validation."""
    grid = np.asarray(list(product(DUAL_LAMBDA_GRID, DUAL_MU_GRID, DUAL_ETA_GRID)))
    amounts = np.array([[a.loan_amount for a in ep.applications] for ep in episodes])
    flows = np.array([[expected_cashflow(a, config) for a in ep.applications] for ep in episodes])
    scores = score_dual_parameters(amounts, flows[:, :, 0], flows[:, :, 1], grid,
                                   config.budget, config.loss_limit, config.horizon)
    # np.argmax выбирает первый максимум; порядок сетки фиксирован.
    lam, mu, eta = grid[int(np.argmax(scores))]
    return AdaptiveDualBank(float(lam), float(mu), float(eta))
