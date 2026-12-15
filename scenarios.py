from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import NDArray
from scipy.special import betainc, betaincinv

from config import Config


@dataclass(frozen=True)
class Scenario:
    """Параметры сдвига входящего потока относительно базового распределения."""

    name: str
    pd_mean: float | None = None  # Целевое среднее PD; None — без сдвига
    timing: Literal['constant', 'gradual', 'abrupt'] = 'constant'  # Динамика сдвига PD
    rate_shift: float = 0.0  # Аддитивный сдвиг доходности
    amount_multiplier: float = 1.0  # Множитель суммы кредита


BASELINE = Scenario('baseline')
SCENARIOS = (
    BASELINE,
    Scenario('pd_up', pd_mean=0.10),
    Scenario('pd_down', pd_mean=0.06),
    Scenario('rate_down', rate_shift=-0.02),
    Scenario('amount_up', amount_multiplier=1.15),
    Scenario('combined', pd_mean=0.10, rate_shift=-0.02, amount_multiplier=1.15),
    Scenario('pd_gradual', pd_mean=0.12, timing='gradual'),
    Scenario('pd_abrupt', pd_mean=0.12, timing='abrupt'),
)


def shift_applications(
    pd: NDArray[np.float64],
    amount: NDArray[np.float64],
    rate: NDArray[np.float64],
    config: Config,
    scenario: Scenario,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Преобразует базовые распределения в распределения выбранного сценария."""
    if scenario.pd_mean is not None:
        concentration = config.pd_alpha + config.pd_beta
        base_mean = config.pd_alpha / concentration
        if scenario.timing == 'gradual':
            weight = np.linspace(0.0, 1.0, len(pd))
        elif scenario.timing == 'abrupt':
            weight = (np.arange(len(pd)) >= len(pd) // 2).astype(float)
        else:
            weight = np.ones(len(pd))
        mean = base_mean + weight * (scenario.pd_mean - base_mean)
        quantile = betainc(config.pd_alpha, config.pd_beta, pd)
        shifted = betaincinv(mean * concentration, (1 - mean) * concentration, quantile)
        pd = np.where(weight == 0, pd, shifted)
    return pd, amount * scenario.amount_multiplier, rate + scenario.rate_shift
