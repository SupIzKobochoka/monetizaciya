"""Эталон с полным знанием характеристик заявок, но не исходов дефолта."""
from dataclasses import dataclass, field
import math

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

from cashflow import expected_cashflow
from config import Config
from data import Application
from banks.base import StaticBank


@dataclass
class OfflineOptimumBank(StaticBank):
    """Фиксированный бинарный план выдачи, найденный MILP до симуляции."""
    plan: tuple[bool, ...]
    optimum: float
    mip_gap: float
    upper_bound: float
    name: str = 'offline_optimum'
    _index: int = field(init=False, default=0)

    def reset(self) -> None:
        self._index = 0

    def decide(self, application: Application, config: Config) -> bool:
        decision = self.plan[self._index]
        self._index += 1
        return decision


def solve_offline(applications: tuple[Application, ...], config: Config) -> OfflineOptimumBank:
    """Решает бинарную задачу рюкзака с двумя ресурсами.

    Получает только характеристики заявок, не Episode.default_periods.
    Требует оптимального решения HiGHS с нулевым целевым MIP gap.
    Никакого подбора параметров по test для онлайн-банков нет.
    """
    if not applications:
        return OfflineOptimumBank((), 0.0, 0.0, 0.0)
    amounts = np.array([a.loan_amount for a in applications], dtype=float)
    flows = np.array([expected_cashflow(a, config) for a in applications])
    profits, losses = flows[:, 0], flows[:, 1]
    n = len(applications)
    # Изменение единиц (тыс. руб.) улучшает численный масштаб,
    # не меняя оптимум. Отрицательная цель нужна для минимизации SciPy.
    scale = 1000.0
    constraints = [LinearConstraint(
        np.vstack((amounts, losses)) / scale,
        np.zeros(2), np.array([config.budget, config.loss_limit]) / scale,
    )]
    excluded = set()
    while True:
        result = milp(
            c=-profits / scale,
            integrality=np.ones(n, dtype=int),
            bounds=Bounds(np.zeros(n), np.ones(n)),
            constraints=constraints,
            options={'mip_rel_gap': 0.0},
        )
        if not result.success or result.status != 0 or result.x is None:
            raise RuntimeError(f'Offline MILP не подтвердил оптимум: {result.message}')
        rounded = np.rint(result.x)
        if np.max(np.abs(result.x - rounded)) > 1e-5:
            raise RuntimeError('Offline MILP вернул нецелочисленный план')
        mask = rounded.astype(bool)
        # MILP допускает малую погрешность feasibility. Симулятор проверяет
        # остатки в исходных рублях строго, поэтому воспроизводим его порядок.
        budget, loss_limit = config.budget, config.loss_limit
        feasible = True
        for amount, loss in zip(amounts[mask], losses[mask]):
            if amount > budget or loss > loss_limit:
                feasible = False
                break
            budget -= float(amount)
            loss_limit -= float(loss)
        if feasible:
            break

        # No-good cut запрещает ровно этот недопустимый бинарный вектор,
        # не ослабляя и не ужесточая исходные ресурсные ограничения.
        # sum(x_i для выбранных) - sum(x_i для остальных) <= |S| - 1
        key = mask.tobytes()
        if key in excluded:
            raise RuntimeError('Offline MILP повторил исключённый бинарный план')
        excluded.add(key)
        coefficients = np.where(mask, 1.0, -1.0)
        constraints.append(LinearConstraint(coefficients, -np.inf, int(mask.sum()) - 1))
    optimum = math.fsum(profits[mask])
    upper_bound = -float(result.mip_dual_bound) * scale
    gap = float(result.mip_gap)
    if not math.isfinite(gap) or gap > 1e-9:
        raise RuntimeError(f'Offline MILP не подтвердил нулевой gap: {gap}')
    if not math.isclose(optimum, -float(result.fun) * scale, rel_tol=1e-8, abs_tol=1e-5):
        raise RuntimeError('Offline MILP: цель не совпадает с бинарным планом')
    return OfflineOptimumBank(tuple(map(bool, mask)), optimum, gap, upper_bound)
