from config import Config
from simulator import Decision


def calculate_metrics(decisions: list[Decision], config: Config) -> dict[str, float]:
    """Вычисляет прибыль, риск и использование ресурсов за эпизод."""
    approved = sum(d.approved for d in decisions)
    issued = sum(d.application.loan_amount for d in decisions if d.approved)
    el = sum(d.expected_loss for d in decisions)
    profit = sum(d.expected_profit for d in decisions)
    realized = sum(d.realized_profit for d in decisions)
    return {
        'expected_profit': profit,
        'realized_profit': realized,
        'roi': realized / issued if issued else 0.0,
        'approval_rate': approved / len(decisions) if decisions else 0.0,
        'default_rate': sum(d.default_indicator for d in decisions) / approved if approved else 0.0,
        'expected_loss': el,
        'realized_loss': sum(d.realized_loss for d in decisions),
        'loss_rate': el / issued if issued else 0.0,
        'budget_utilization': issued / config.budget,
        'loss_utilization': el / config.loss_limit,
        'budget_violation': max(0.0, issued - config.budget),
        'loss_violation': max(0.0, el - config.loss_limit),
    }
