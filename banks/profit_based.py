from dataclasses import dataclass
from config import Config
from data import Application


@dataclass(frozen=True)
class ProfitBasedBank:
    """Статический порог PD для максимизации ожидаемой прибыли."""

    cutoff: float
    name: str = 'profit_based'

    def decide(self, application: Application, config: Config) -> bool:
        """Проверяет, проходит ли заявка по порогу PD банка."""
        return application.pd <= self.cutoff
