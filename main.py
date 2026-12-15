import argparse
import csv
import json
from dataclasses import asdict
from pathlib import Path

from config import Config, N_EPISODES, CUTOFF_STEP, episode_seeds
from data import generate_split
from evaluation import evaluate, summarize, tune_banks
from plots import client_metrics, plot_results, plot_cutoffs
from scenarios import SCENARIOS


ROOT = Path(__file__).resolve().parent


def run_scenario(index: int, config: Config, n_episodes: int) -> dict:
    """Настраивает и тестирует новые банки для каждого эпизода сценария."""
    scenario = SCENARIOS[index]
    rows_by_bank = {}
    records = []
    for j in range(n_episodes):
        split = generate_split(index, j, config, scenario)
        try:
            banks = tune_banks([split.validation], config)
        except ValueError as exc:
            raise ValueError(f'{scenario.name}, эпизод {j + 1}: {exc}') from exc
        records.append({'episode': j + 1, 'seeds': episode_seeds(index, j),
                        'cutoffs': {bank.name: bank.cutoff for bank in banks}})
        for bank in banks:
            row = evaluate(bank, [split.test], config)[0]
            rows_by_bank.setdefault(bank.name, []).append({'cutoff': bank.cutoff, **row})
    return {'episodes': records, 'rows_by_bank': rows_by_bank}


def run_experiment(config: Config, n_episodes: int, output: Path, resume: bool = False) -> None:
    """Запускает все сценарии и агрегирует независимые test-метрики."""
    if not 1 <= n_episodes <= 1_000_000:
        raise ValueError('Число эпизодов должно быть от 1 до 1 000 000')
    output.mkdir(parents=True, exist_ok=True)
    checkpoints = output / '.checkpoints'
    checkpoints.mkdir(exist_ok=True)
    if not resume:
        for scenario in SCENARIOS:
            (checkpoints / f'{scenario.name}.json').unlink(missing_ok=True)
    settings = {'config': asdict(config), 'cutoff_step': CUTOFF_STEP,
                'n_episodes': n_episodes, 'scenarios': {}}
    summary, plot_summary = [], []
    cutoffs = {}
    for i, scenario in enumerate(SCENARIOS):
        checkpoint = checkpoints / f'{scenario.name}.json'
        metadata = {'version': 1, 'config': asdict(config), 'scenario': asdict(scenario),
                    'index': i, 'n_episodes': n_episodes, 'cutoff_step': CUTOFF_STEP}
        if resume and checkpoint.exists():
            saved = json.loads(checkpoint.read_text(encoding='utf-8'))
            if saved['metadata'] != metadata:
                raise ValueError(f'Параметры checkpoint {scenario.name} изменились; запустите без --resume')
            result = saved['result']
        else:
            result = run_scenario(i, config, n_episodes)
            temporary = checkpoint.with_suffix('.tmp')
            temporary.write_text(json.dumps({'metadata': metadata, 'result': result}), encoding='utf-8')
            temporary.replace(checkpoint)
        settings['scenarios'][scenario.name] = {'scenario': asdict(scenario), 'episodes': result['episodes']}
        cutoffs[scenario.name] = {}
        for name, rows in result['rows_by_bank'].items():
            cutoffs[scenario.name][name] = [row['cutoff'] for row in rows]
            summary.append({'scenario': scenario.name, 'bank': name, 'n_episodes': len(rows),
                            **summarize(rows)})
            extra = summarize([client_metrics(row, config.horizon) for row in rows])
            plot_summary.append({**summary[-1], **extra})
        print(f'{scenario.name}: {n_episodes} episodes completed', flush=True)
    with (output / 'summary.csv').open('w', newline='', encoding='utf-8') as file:
        writer = csv.DictWriter(file, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    (output / 'settings.json').write_text(json.dumps(settings, indent=2), encoding='utf-8')
    plot_results(plot_summary, output)
    plot_cutoffs(cutoffs, output)
    for scenario in SCENARIOS:
        (checkpoints / f'{scenario.name}.json').unlink()
    if not any(checkpoints.iterdir()):
        checkpoints.rmdir()


def main() -> None:
    """Запускает полный эксперимент или короткую проверку."""
    parser = argparse.ArgumentParser()
    parser.add_argument('--episodes', type=int, default=N_EPISODES)
    parser.add_argument('--output', type=Path, default=ROOT / 'results')
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    run_experiment(Config(), args.episodes, args.output, args.resume)


if __name__ == '__main__':
    main()
