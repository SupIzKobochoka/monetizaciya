from typing import Protocol

from config import Config
from data import Application


class Bank(Protocol):
    """Общий интерфейс банковских стратегий."""

    name: str

    def decide(self, application: Application, config: Config) -> bool:
        """Возвращает решение об одобрении заявки."""
        ...
