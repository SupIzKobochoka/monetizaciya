from dataclasses import dataclass
from config import Config
from banks.base import StaticBank
from data import Application


@dataclass(frozen=True)
class LossBasedBank(StaticBank):
    """Статический порог PD, минимизирующий относительный EL при достаточной загрузке бюджета."""

    cutoff: float
    name: str = 'loss_based'
    validation_target_met: bool = True
    validation_utilization: float = 0.0

    def decide(self, application: Application, config: Config) -> bool:
        """Проверяет, проходит ли заявка по порогу PD банка."""
        return application.pd <= self.cutoff
