from dataclasses import dataclass
from config import Config
from banks.base import StaticBank
from data import Application


@dataclass(frozen=True)
class ApprovalRateBank(StaticBank):
    """Статический порог PD для максимизации доли одобрений."""

    cutoff: float
    name: str = 'approval_rate'

    def decide(self, application: Application, config: Config) -> bool:
        """Проверяет, проходит ли заявка по порогу PD банка."""
        return application.pd <= self.cutoff
