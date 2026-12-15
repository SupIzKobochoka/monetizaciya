from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from scenarios import SCENARIOS


def client_metrics(row: dict[str, float], horizon: int) -> dict[str, float]:
    """Вычисляет дополнительные показатели только для графиков."""
    approved = round(row['approval_rate'] * horizon)
    defaults = round(row['default_rate'] * approved)
    return {
        'approved_clients': float(approved),
        'defaulted_clients': float(defaults),
        'repaid_clients': float(approved - defaults),
        'expected_profit_per_client': row['expected_profit'] / approved if approved else 0.0,
        'realized_profit_per_client': row['realized_profit'] / approved if approved else 0.0,
        'expected_loss_per_client': row['expected_loss'] / approved if approved else 0.0,
    }


def plot_results(summary: list[dict], output: Path) -> None:
    """Строит графики drift test со средним и стандартным отклонением."""
    names = [s.name for s in SCENARIOS]
    banks = list(dict.fromkeys(row['bank'] for row in summary))
    labels = {'approval_rate': 'Approval Rate', 'loss_based': 'Loss Based', 'profit_based': 'Profit Based'}
    metrics = [
        ('expected_profit', 'Expected profit, million RUB', 1_000_000),
        ('realized_profit', 'Realized profit, million RUB', 1_000_000),
        ('budget_utilization', 'Budget utilization, %', 0.01),
        ('loss_utilization', 'EL limit utilization, %', 0.01),
        ('approved_clients', 'Approved clients per episode', 1),
        ('defaulted_clients', 'Defaulted clients per episode', 1),
        ('repaid_clients', 'Fully repaid clients per episode', 1),
        ('expected_profit_per_client', 'Expected profit per approved client, RUB', 1),
        ('realized_profit_per_client', 'Realized profit per approved client, RUB', 1),
        ('expected_loss_per_client', 'Expected loss per approved client, RUB', 1),
        ('default_rate', 'Default rate among approved clients, %', 0.01),
        ('roi', 'Realized ROI, %', 0.01),
    ]
    for metric, label, scale in metrics:
        fig, ax = plt.subplots(figsize=(13, 5.5))
        x = np.arange(len(names))
        width = 0.8 / len(banks)
        for i, bank in enumerate(banks):
            rows = [next(row for row in summary if row['scenario'] == name and row['bank'] == bank) for name in names]
            means = [r[metric + '_mean'] / scale for r in rows]
            stds = [r[metric + '_std'] / scale for r in rows]
            bars = ax.bar(x + (i - (len(banks) - 1) / 2) * width, means, width,
                          label=labels.get(bank, bank), yerr=stds, capsize=2)
            for bar, mean, std in zip(bars, means, stds):
                value = f'{mean:.2f}' if scale == 1_000_000 else f'{mean:.1f}' if scale == 0.01 else f'{mean:,.0f}'
                ax.annotate(value, (bar.get_x() + bar.get_width() / 2, mean + std),
                            xytext=(0, 3), textcoords='offset points', ha='center', fontsize=7)
        ax.set_xticks(x, names, rotation=25, ha='right')
        ax.set_ylabel(label)
        ax.set_title('Drift test — mean ± SD across episodes')
        if 'utilization' in metric:
            ax.axhline(100, linestyle='--', color='gray', linewidth=1)
        ax.margins(y=0.18)
        ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.20), ncol=len(banks), frameon=False)
        fig.tight_layout()
        fig.savefig(output / f'{metric}.png', dpi=150, bbox_inches='tight')
        plt.close(fig)


def plot_cutoffs(cutoffs: dict[str, dict[str, list[float]]], output: Path) -> None:
    """Строит эмпирические распределения порогов по эпизодам."""
    labels = {'approval_rate': 'Approval Rate', 'loss_based': 'Loss Based', 'profit_based': 'Profit Based'}
    names = list(cutoffs)
    banks = list(next(iter(cutoffs.values())))
    fig, axes = plt.subplots(len(banks), 1, figsize=(13, 9), sharex=True)
    for ax, bank in zip(axes, banks):
        values = [np.asarray(cutoffs[name][bank]) * 100 for name in names]
        ax.boxplot(values, showmeans=True)
        ax.set_ylabel('PD cutoff, %')
        ax.set_title(labels[bank])
        ax.grid(axis='y', alpha=0.2)
    axes[-1].set_xticks(range(1, len(names) + 1), names, rotation=25, ha='right')
    fig.suptitle('Cutoff distributions — independent baseline validation per episode')
    fig.tight_layout()
    fig.savefig(output / 'cutoffs.png', dpi=150)
    plt.close(fig)
