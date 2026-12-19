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

# Детерминированная сетка для Adaptive Dual, одна общая eta (ресурсы в рублях).
# Настройка выполняется только по validation; не выбирается по test.
DUAL_LAMBDA_GRID = (0.0, 0.03, 0.06, 0.09, 0.12)
DUAL_MU_GRID = (0.0, 0.5, 1.0, 2.0, 4.0)
DUAL_ETA_GRID = (1e-10, 1e-9, 1e-8, 1e-7, 1e-6)
# Старые результаты репозитория использовали episode_index 0..199.
FINAL_EPISODE_OFFSET = 200

# Однофакторное сравнение ресурсов при baseline-потоке.
# Базовый вариант (40 млн, 1,2 млн) уже входит в основной market test.
RESOURCE_CASES = (
    ('budget_20m', 20_000_000.0, 1_200_000.0),
    ('budget_60m', 60_000_000.0, 1_200_000.0),
    ('el_400k', 40_000_000.0, 400_000.0),
    ('el_800k', 40_000_000.0, 800_000.0),
)
