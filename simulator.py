from dataclasses import dataclass

from banks import Bank
from cashflow import expected_cashflow, expected_loss, expected_profit, realized_cashflow
from config import Config
from data import Application, Episode


@dataclass(frozen=True)
class Decision:
    """Результат решения банка. default_indicator: 1 — дефолт выданного
    кредита, 0 — иначе. default_period: номер периода дефолта или 0.
    """

    step: int
    application: Application
    approved: bool
    default_indicator: int
    expected_profit: float
    realized_profit: float
    expected_loss: float
    realized_loss: float
    budget_remaining: float
    loss_remaining: float
    settlement_step: int
    default_period: int
    preliminary_approved: bool = False
    dual_before: tuple[float, float] | None = None
    dual_after: tuple[float, float] | None = None


def simulate(bank: Bank, episode: Episode, config: Config) -> list[Decision]:
    """Последовательно обрабатывает заявки; дефолты не доступны банку."""
    bank.reset()
    budget = config.budget
    loss_limit = config.loss_limit
    decisions: list[Decision] = []
    for step, (app, default_period) in enumerate(zip(episode.applications, episode.default_periods), start=1):
        loan_expected_profit, loan_expected_loss = expected_cashflow(app, config)
        dual_before = bank.dual_state()
        preliminary = bank.decide(app, config)
        approved = preliminary and app.loan_amount <= budget and loan_expected_loss <= loss_limit
        # В статье подградиент считается по предварительному решению.
        # Ни фактический дефолт, ни будущие заявки не передаются банку.
        bank.update(preliminary, app.loan_amount, loan_expected_loss, config)
        rp, rl = (0.0, 0.0)
        if approved:
            budget -= app.loan_amount
            loss_limit -= loan_expected_loss
            rp, rl = realized_cashflow(app, default_period, config)
        decisions.append(Decision(
            step, app, approved, int(approved and default_period > 0),
            loan_expected_profit if approved else 0.0, rp,
            loan_expected_loss if approved else 0.0, rl,
            budget, loss_limit, step + (default_period or config.term) if approved else step,
            default_period if approved else 0, preliminary, dual_before, bank.dual_state(),
        ))
    return decisions
