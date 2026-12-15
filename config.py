from dataclasses import dataclass


@dataclass(frozen=True)
class Config:
    """Параметры базового сценария кредитования."""

    horizon: int = 1000  # Количество заявок в эпизоде
    term: int = 10  # Срок кредита в периодах
    lgd: float = 0.6  # Доля остатка долга, теряемая при дефолте
    funding: float = 0.04  # Стоимость фондирования за полный срок
    budget: float = 40_000_000  # Невозобновляемый бюджет выдач, руб.
    loss_limit: float = 1_200_000  # Лимит ожидаемых потерь, руб.
    min_expected_profit: float = 0.0  # Минимальная средняя ожидаемая прибыль для Approval и Loss, руб.
    min_budget_utilization: float = 0.90  # Минимальная средняя доля использования бюджета для Loss

    pd_alpha: float = 2  # Первый параметр Beta для PD
    pd_beta: float = 23  # Второй параметр Beta для PD
    loan_amount_min: float = 50_000  # Минимальная сумма кредита, руб.
    loan_amount_max: float = 150_000  # Максимальная сумма кредита, руб.
    rate_min: float = 0.08  # Минимальная доходность за полный срок
    rate_max: float = 0.22  # Максимальная доходность за полный срок



N_EPISODES = 200
CUTOFF_STEP = 0.0001


def episode_seeds(scenario_index: int, episode_index: int) -> dict[str, int]:
    """Раздельные seed для всех сценариев, эпизодов и выборок."""
    if scenario_index < 0 or not 0 <= episode_index < 1_000_000:
        raise ValueError('Некорректный индекс сценария или эпизода')
    base = 1_000 + (scenario_index * 1_000_000 + episode_index) * 3
    return {'train': base, 'validation': base + 1, 'test': base + 2}
