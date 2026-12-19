from typing import Protocol

from config import Config
from data import Application


class Bank(Protocol):
    """Общий интерфейс банковских стратегий."""

    name: str

    def reset(self) -> None:
        """Сбрасывает состояние перед независимым эпизодом."""
        ...

    def decide(self, application: Application, config: Config) -> bool:
        """Предварительное решение (до проверки остатка ресурсов)."""
        ...

    def update(self, preliminary: bool, amount: float, loss: float, config: Config) -> None:
        """Обновляет состояние по текущей заявке, без будущих исходов."""
        ...

    def dual_state(self) -> tuple[float, float] | None:
        """Текущие двойственные переменные, если они есть."""
        ...


class StaticBank:
    """Общие действия для неизменяемых стратегий с фиксированным cutoff."""

    def reset(self) -> None:
        pass

    def update(self, preliminary: bool, amount: float, loss: float, config: Config) -> None:
        pass

    def dual_state(self) -> None:
        return None
