from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from scenarios import SCENARIOS

LABELS = {'approval_rate': 'Approval Rate', 'loss_based': 'Loss Based',
          'profit_based': 'Profit Based', 'adaptive_dual': 'Adaptive Dual',
          'offline_optimum': 'Offline Optimum (oracle)'}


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
    labels = LABELS
    metrics = [
        ('expected_profit', 'Expected profit, million RUB', 1_000_000),
        ('regret', 'Expected profit regret, million RUB', 1_000_000),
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
    labels = LABELS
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


def plot_trajectories(trajectories: dict, static_cutoffs: dict, scenario: str, output: Path) -> None:
    """Test: средняя динамика ресурсов, прибыли, cutoff и множителей по заявкам."""
    fig, axes = plt.subplots(2, 3, figsize=(16, 8), sharex=True)
    specs = [
        ('expected_profit', 'Cumulative expected profit, mln RUB', 1e6),
        ('budget_utilization', 'Budget utilization, %', .01),
        ('loss_utilization', 'EL utilization, %', .01),
        ('reference_cutoff', 'Reference PD cutoff, %', .01),
        ('lambda_budget', 'Budget dual variable', 1),
        ('mu_loss', 'EL dual variable', 1),
    ]
    colors = {name: f'C{i}' for i, name in enumerate(trajectories)}
    for ax, (metric, label, scale) in zip(axes.flat, specs):
        for name, fields in trajectories.items():
            if metric not in fields:
                if metric == 'reference_cutoff' and name in static_cutoffs:
                    ax.axhline(np.mean(static_cutoffs[name]) / scale, linestyle='--',
                               color=colors[name], label=LABELS[name])
                continue
            mean = np.array(fields[metric]['mean']) / scale
            std = np.array(fields[metric]['std']) / scale
            x = np.arange(1, len(mean) + 1)
            ax.plot(x, mean, color=colors[name], label=LABELS[name],
                    linestyle='--' if name == 'offline_optimum' else '-')
            lower, upper = mean - std, mean + std
            if 'utilization' in metric or 'cutoff' in metric:
                lower, upper = np.clip(lower, 0, 100), np.clip(upper, 0, 100)
            elif metric in ('lambda_budget', 'mu_loss'):
                lower = np.maximum(lower, 0)
            ax.fill_between(x, lower, upper, color=colors[name], alpha=.10)
        if 'utilization' in metric:
            ax.axhline(100, color='gray', linestyle=':')
        ax.set_ylabel(label)
        ax.grid(alpha=.2)
    for ax in axes[-1, :]:
        ax.set_xlabel('Application number')
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', bbox_to_anchor=(.5, .94), ncol=len(labels))
    fig.suptitle(f'{scenario}: test trajectories, mean ± SD')
    fig.tight_layout(rect=(0, 0, 1, .90))
    fig.savefig(output / f'trajectories_{scenario}.png', dpi=150)
    plt.close(fig)


def plot_resource_sensitivity(summary: list[dict], output: Path) -> None:
    """Однофакторное сравнение: одинаковый baseline-поток и пять лимитов."""
    panels = [
        ('budget', ('budget_20m', 'baseline', 'budget_60m'), 'Budget, mln RUB', 1e6),
        ('loss_limit', ('el_400k', 'el_800k', 'baseline'), 'EL limit, mln RUB', 1e6),
    ]
    specs = [
        ('expected_profit', 'Expected profit, mln RUB', 1e6),
        ('regret', 'Regret, mln RUB', 1e6),
        ('budget_utilization', 'Budget utilization, %', .01),
        ('loss_utilization', 'EL utilization, %', .01),
        ('default_rate', 'Default rate, %', .01),
        ('approval_rate', 'Approval rate, %', .01),
    ]
    banks = list(dict.fromkeys(r['bank'] for r in summary))
    indexed = {(r['scenario'], r['bank']): r for r in summary}
    for metric, ylabel, scale in specs:
        fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
        for ax, (field, cases, xlabel, xscale) in zip(axes, panels):
            for i, bank in enumerate(banks):
                rows = [indexed[(case, bank)] for case in cases]
                x = [r[field] / xscale for r in rows]
                y = [r[metric + '_mean'] / scale for r in rows]
                sd = [r[metric + '_std'] / scale for r in rows]
                ax.errorbar(x, y, yerr=sd, color=f'C{i}', marker='o', capsize=3,
                            linestyle='--' if bank == 'offline_optimum' else '-',
                            label=LABELS[bank])
                ax.set_xticks(x)
            ax.set_xlabel(xlabel)
            ax.grid(alpha=.2)
            if 'utilization' in metric:
                ax.axhline(100, color='gray', linestyle=':')
        axes[0].set_ylabel(ylabel)
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc='lower center', ncol=len(banks))
        fig.suptitle('Resource sensitivity — baseline test, mean ± SD')
        fig.tight_layout(rect=(0, .12, 1, .95))
        fig.savefig(output / f'resources_{metric}.png', dpi=150)
        plt.close(fig)
