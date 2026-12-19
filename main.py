import argparse
import csv
import json
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from banks import AdaptiveDualBank, LossBasedBank, OfflineOptimumBank, solve_offline
from config import (Config, N_EPISODES, CUTOFF_STEP, episode_seeds,
                    DUAL_LAMBDA_GRID, DUAL_MU_GRID, DUAL_ETA_GRID, FINAL_EPISODE_OFFSET, RESOURCE_CASES)
from data import generate_split
from evaluation import summarize, tune_banks, tune_adaptive
from metrics import calculate_metrics, trajectory_metrics
from simulator import simulate
from plots import client_metrics, plot_results, plot_cutoffs, plot_trajectories, plot_resource_sensitivity
from scenarios import SCENARIOS


ROOT = Path(__file__).resolve().parent
DUAL_GRID = {'lambda_initial': DUAL_LAMBDA_GRID, 'mu_initial': DUAL_MU_GRID,
             'eta': DUAL_ETA_GRID}


def run_scenario(index: int, config: Config, n_episodes: int,
                 episode_offset: int = FINAL_EPISODE_OFFSET, case_name: str | None = None) -> dict:
    """Настройка каждого банка на validation и оценка на отдельном test."""
    scenario = SCENARIOS[index]
    rows_by_bank = {}
    records = []
    trajectory_sums = {}
    for j in range(episode_offset, episode_offset + n_episodes):
        split = generate_split(index, j, config, scenario)
        try:
            banks = tune_banks([split.validation], config)
            adaptive = tune_adaptive([split.validation], config)
        except ValueError as exc:
            raise ValueError(f'{scenario.name}, episode_index {j}: {exc}') from exc
        banks.append(adaptive)
        # Только офлайн-эталону передаётся полный поток test (без дефолтов).
        offline = solve_offline(split.test.applications, config)
        banks.append(offline)
        loss_bank = next(bank for bank in banks if isinstance(bank, LossBasedBank))
        records.append({
            'episode': j + 1, 'episode_index': j, 'seeds': episode_seeds(index, j),
            'cutoffs': {bank.name: bank.cutoff for bank in banks
                        if hasattr(bank, 'cutoff')},
            'adaptive_dual': adaptive.parameters(),
            'loss_based_validation': {'target_met': loss_bank.validation_target_met,
                                      'budget_utilization': loss_bank.validation_utilization},
            'offline': {'expected_profit': offline.optimum, 'mip_gap': offline.mip_gap,
                        'upper_bound': offline.upper_bound},
        })
        for bank in banks:
            decisions = simulate(bank, split.test, config)
            metrics = calculate_metrics(decisions, config)
            traces = trajectory_metrics(decisions, config)
            if isinstance(bank, AdaptiveDualBank):
                params = bank.parameters()
                params.update(lambda_final=bank.lambda_budget, mu_final=bank.mu_loss,
                              reference_cutoff=float(traces['reference_cutoff'].mean()))
            elif isinstance(bank, OfflineOptimumBank):
                if tuple(d.approved for d in decisions) != bank.plan:
                    raise RuntimeError('Offline план не полностью соблюдён симулятором')
                params = {'mip_gap': bank.mip_gap, 'mip_upper_bound': bank.upper_bound}
            else:
                params = {'cutoff': bank.cutoff}
                if isinstance(bank, LossBasedBank):
                    params.update(validation_target_met=float(bank.validation_target_met),
                                  validation_utilization=bank.validation_utilization)
            regret = offline.optimum - metrics['expected_profit']
            if regret < -max(1e-5, abs(offline.optimum) * 1e-9):
                raise RuntimeError('Онлайн-стратегия превысила подтверждённый offline optimum')
            metrics['regret'] = max(0.0, regret)
            rows_by_bank.setdefault(bank.name, []).append({**params, **metrics})
            bank_sums = trajectory_sums.setdefault(bank.name, {})
            for key, values in traces.items():
                if key not in bank_sums:
                    bank_sums[key] = [np.zeros_like(values), np.zeros_like(values)]
                bank_sums[key][0] += values
                bank_sums[key][1] += values ** 2
        if (j - episode_offset + 1) % 10 == 0 or j == episode_offset + n_episodes - 1:
            print(f'{case_name or scenario.name}: {j - episode_offset + 1}/{n_episodes} episodes', flush=True)

    trajectories = {}
    for bank, metrics in trajectory_sums.items():
        trajectories[bank] = {}
        for key, (total, total_sq) in metrics.items():
            mean = total / n_episodes
            variance = np.maximum(0, (total_sq - total ** 2 / n_episodes)
                                  / max(1, n_episodes - 1))
            trajectories[bank][key] = {
                'mean': mean.tolist(), 'std': np.sqrt(variance).tolist()
            }
    return {'episodes': records, 'rows_by_bank': rows_by_bank, 'trajectories': trajectories}


def write_csv(path: Path, rows: list[dict]) -> None:
    """Объединяет поля статических и адаптивных стратегий."""
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open('w', newline='', encoding='utf-8') as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def experiment_cases(config: Config, mode: str = 'all') -> list[tuple[str, int, Config]]:
    """8 market cases + 4 resource cases (baseline уже считается в market)."""
    if mode not in ('all', 'market', 'resources'):
        raise ValueError(f'Неизвестный режим: {mode}')
    if mode != 'market' and (config.budget != Config().budget or config.loss_limit != Config().loss_limit):
        raise ValueError('Произвольные ресурсы поддерживаются только в режиме market')
    cases = [(s.name, i, config) for i, s in enumerate(SCENARIOS)
             if mode != 'resources' or i == 0]
    if mode != 'market':
        cases.extend((name, 0, replace(config, budget=budget, loss_limit=loss))
                     for name, budget, loss in RESOURCE_CASES)
    return cases


def run_experiment(config: Config, n_episodes: int, output: Path, resume: bool = False,
                   episode_offset: int = FINAL_EPISODE_OFFSET, mode: str = 'all') -> None:
    """Сравнение на test: market drift, resource sensitivity, offline optimum."""
    if n_episodes < 1 or episode_offset < 0 or episode_offset + n_episodes > 1_000_000:
        raise ValueError('Некорректное число эпизодов или начальный индекс')
    if not all(np.isfinite(v) and v > 0 for v in (config.budget, config.loss_limit, config.horizon)):
        raise ValueError('Бюджет, EL и горизонт должны быть положительными')
    cases = experiment_cases(config, mode)
    output.mkdir(parents=True, exist_ok=True)
    checkpoints = output / '.checkpoints'
    checkpoints.mkdir(exist_ok=True)
    if not resume:
        for name, _, _ in cases:
            (checkpoints / f'{name}.json').unlink(missing_ok=True)
    grid = {key: list(values) for key, values in DUAL_GRID.items()}
    settings = {'config': asdict(config), 'cutoff_step': CUTOFF_STEP,
                'dual_grid': grid, 'episode_offset': episode_offset,
                'n_episodes': n_episodes, 'mode': mode, 'scenarios': {},
                'offline_solver': {'method': 'scipy.optimize.milp / HiGHS',
                                   'mip_rel_gap': 0.0}}
    summary, plot_summary, episode_rows = [], [], []
    cutoffs = {}
    resource_names = {'baseline', *(name for name, _, _ in RESOURCE_CASES)}
    market_names = {s.name for s in SCENARIOS}
    for name, i, case_config in cases:
        scenario = SCENARIOS[i]
        checkpoint = checkpoints / f'{name}.json'
        metadata = {'version': 3, 'case': name, 'config': asdict(case_config),
                    'scenario': asdict(scenario), 'index': i, 'n_episodes': n_episodes,
                    'cutoff_step': CUTOFF_STEP, 'dual_grid': grid, 'episode_offset': episode_offset}
        if resume and checkpoint.exists():
            saved = json.loads(checkpoint.read_text(encoding='utf-8'))
            if saved['metadata'] != metadata:
                raise ValueError(f'Параметры checkpoint {name} изменились; запустите без --resume')
            result = saved['result']
        else:
            result = run_scenario(i, case_config, n_episodes, episode_offset, name)
            temporary = checkpoint.with_suffix('.tmp')
            temporary.write_text(json.dumps({'metadata': metadata, 'result': result}), encoding='utf-8')
            temporary.replace(checkpoint)
        settings['scenarios'][name] = {
            'scenario': asdict(scenario), 'config': asdict(case_config),
            'episodes': result['episodes']}
        context = {'scenario': name, 'market_scenario': scenario.name,
                   'budget': case_config.budget, 'loss_limit': case_config.loss_limit}
        cutoffs[name] = {}
        for bank_name, rows in result['rows_by_bank'].items():
            if 'cutoff' in rows[0]:
                cutoffs[name][bank_name] = [row['cutoff'] for row in rows]
            summary.append({**context, 'bank': bank_name, 'n_episodes': len(rows),
                            **summarize(rows)})
            extra = summarize([client_metrics(row, case_config.horizon) for row in rows])
            plot_summary.append({**summary[-1], **extra})
            for record, row in zip(result['episodes'], rows):
                episode_rows.append({**context, 'bank': bank_name,
                                     'episode_index': record['episode_index'],
                                     'test_seed': record['seeds']['test'], **row})
        trace_rows = []
        for bank_name, fields in result['trajectories'].items():
            for t in range(case_config.horizon):
                trace_rows.append({'bank': bank_name, 'step': t + 1, **{
                    f'{key}_{stat}': values[stat][t] for key, values in fields.items()
                    for stat in ('mean', 'std')}})
        write_csv(output / f'trajectories_{name}.csv', trace_rows)
        plot_trajectories(result['trajectories'], cutoffs[name], name, output)
        print(f'{name}: {n_episodes} episodes completed', flush=True)
    write_csv(output / 'summary.csv', summary)
    write_csv(output / 'episode_metrics.csv', episode_rows)
    (output / 'settings.json').write_text(json.dumps(settings, indent=2), encoding='utf-8')
    if mode != 'resources':
        market_summary = [r for r in plot_summary if r['scenario'] in market_names]
        plot_results(market_summary, output)
        plot_cutoffs({name: v for name, v in cutoffs.items() if name in market_names}, output)
    if mode != 'market':
        resources = [r for r in summary if r['scenario'] in resource_names]
        write_csv(output / 'resource_summary.csv', resources)
        plot_resource_sensitivity(resources, output)
    for name, _, _ in cases:
        (checkpoints / f'{name}.json').unlink()
    if not any(checkpoints.iterdir()):
        checkpoints.rmdir()


def main() -> None:
    parser = argparse.ArgumentParser(description='Сравнение статических стратегий, Adaptive Dual и Offline Optimum')
    parser.add_argument('--episodes', type=int, default=N_EPISODES)
    parser.add_argument('--output', type=Path, default=ROOT / 'results_final')
    parser.add_argument('--episode-offset', type=int, default=FINAL_EPISODE_OFFSET,
                        help='Начальный индекс seed (200 по умолчанию, чтобы не повторять старый test)')
    parser.add_argument('--budget', type=float, default=None)
    parser.add_argument('--loss-limit', type=float, default=None)
    parser.add_argument('--mode', choices=('all', 'market', 'resources'), default=None,
                        help='all: 12 комбинаций; market: 8 drift; resources: 5 baseline-вариантов')
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    custom = args.budget is not None or args.loss_limit is not None
    mode = args.mode or ('market' if custom else 'all')
    config = replace(Config(), budget=args.budget if args.budget is not None else Config().budget,
                     loss_limit=args.loss_limit if args.loss_limit is not None else Config().loss_limit)
    run_experiment(config, args.episodes, args.output, args.resume, args.episode_offset, mode)


if __name__ == '__main__':
    main()
