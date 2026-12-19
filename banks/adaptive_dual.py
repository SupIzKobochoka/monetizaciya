from dataclasses import dataclass, field
import math

from numba import njit

from cashflow import expected_cashflow
from config import Config
from data import Application


@njit(cache=True)
def dual_decide(profit: float, amount: float, loss: float,
                lambda_budget: float, mu_loss: float) -> bool:
    """Предварительное primal-решение; при равенстве — отказ."""
    return profit - lambda_budget * amount - mu_loss * loss > 0.0


@njit(cache=True)
def dual_update(lambda_budget: float, mu_loss: float, preliminary: bool,
                amount: float, loss: float, eta: float,
                budget_target: float, loss_target: float) -> tuple[float, float]:
    """Algorithm 1 (евклидов случай): проекция на неотрицательный ортант."""
    a = 1.0 if preliminary else 0.0
    return (max(0.0, lambda_budget + eta * (a * amount - budget_target)),
            max(0.0, mu_loss + eta * (a * loss - loss_target)))


@dataclass
class AdaptiveDualBank:
    """Dual Mirror Descent с общей eta и постоянными целями B/T, L/T.

    Balseiro, Lu, Mirrokni (2020), Algorithm 1, формула (8),
    h(mu) = ||mu||²/2. Двойственные переменные обновляются даже при
    отказе, используя предварительное решение до жёстких ограничений.
    """

    lambda_initial: float
    mu_initial: float
    eta: float
    name: str = 'adaptive_dual'
    lambda_budget: float = field(init=False)
    mu_loss: float = field(init=False)

    def __post_init__(self) -> None:
        if not all(math.isfinite(v) and v >= 0
                   for v in (self.lambda_initial, self.mu_initial, self.eta)):
            raise ValueError('Начальные множители и eta должны быть конечными и неотрицательными')
        if self.eta == 0:
            raise ValueError('Для адаптивной стратегии eta должна быть положительной')
        self.reset()

    def reset(self) -> None:
        self.lambda_budget = self.lambda_initial
        self.mu_loss = self.mu_initial

    def decide(self, application: Application, config: Config) -> bool:
        profit, loss = expected_cashflow(application, config)
        return bool(dual_decide(profit, application.loan_amount, loss,
                                self.lambda_budget, self.mu_loss))

    def update(self, preliminary: bool, amount: float, loss: float, config: Config) -> None:
        self.lambda_budget, self.mu_loss = dual_update(
            self.lambda_budget, self.mu_loss, preliminary, amount, loss, self.eta,
            config.budget / config.horizon, config.loss_limit / config.horizon,
        )

    def dual_state(self) -> tuple[float, float]:
        return self.lambda_budget, self.mu_loss

    def parameters(self) -> dict[str, float]:
        return {'lambda_initial': self.lambda_initial, 'mu_initial': self.mu_initial,
                'eta': self.eta}
