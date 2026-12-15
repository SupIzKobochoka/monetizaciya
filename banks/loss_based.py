from dataclasses import dataclass
from config import Config
from data import Application


@dataclass(frozen=True)
class LossBasedBank:
    """Статический порог PD, минимизирующий относительный EL при достаточной загрузке бюджета."""

    cutoff: float
    name: str = 'loss_based'

    def decide(self, application: Application, config: Config) -> bool:
        """Проверяет, проходит ли заявка по порогу PD банка."""
        return application.pd <= self.cutoff
