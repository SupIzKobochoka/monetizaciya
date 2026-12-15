import numpy as np
from numba import njit
from cashflow import expected_cashflow

from banks import Bank, ApprovalRateBank, LossBasedBank, ProfitBasedBank
from config import Config, CUTOFF_STEP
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
    if not feasible:
        raise ValueError('Loss Based: минимальная загрузка бюджета недостижима на validation')
    loss = min(feasible, key=lambda i: (scores[i, 3], -scores[i, 1], i))
    profit = max(range(len(grid)), key=lambda i: (scores[i, 1], -i))
    return [ApprovalRateBank(float(grid[approval])), LossBasedBank(float(grid[loss])),
            ProfitBasedBank(float(grid[profit]))]
