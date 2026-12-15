from dataclasses import dataclass

import numpy as np

from scenarios import Scenario, BASELINE, shift_applications

from config import Config, episode_seeds


@dataclass(frozen=True)
class Application:
    """Заявка: pd — вероятность дефолта за весь срок,
    loan_amount — первоначальная сумма кредита, rate — доходность за весь срок.
    """

    pd: float
    loan_amount: float
    rate: float


@dataclass(frozen=True)
class Episode:
    """Последовательность заявок и скрытые периоды дефолта (0 — полное погашение)."""

    applications: tuple[Application, ...]
    default_periods: tuple[int, ...]


def generate_episode(seed: int, config: Config, scenario: Scenario = BASELINE) -> Episode:
    """Генерирует независимый эпизод выбранного сценария."""
    rng = np.random.default_rng(seed)
    pd = rng.beta(config.pd_alpha, config.pd_beta, config.horizon)
    loan_amount = rng.uniform(config.loan_amount_min, config.loan_amount_max, config.horizon)
    rate = rng.uniform(config.rate_min, config.rate_max, config.horizon)
    pd, loan_amount, rate = shift_applications(pd, loan_amount, rate, config, scenario)
    conditional_period_pd = -np.expm1(np.log1p(-pd) / config.term)
    default_periods = np.zeros(config.horizon, dtype=int)
    for period in range(1, config.term + 1):
        mask = (default_periods == 0) & (rng.random(config.horizon) < conditional_period_pd)
        default_periods[mask] = period
    applications = tuple(
        Application(float(p), float(e), float(r))
        for p, e, r in zip(pd, loan_amount, rate)
    )
    return Episode(applications, tuple(map(int, default_periods)))


@dataclass(frozen=True)
class EpisodeSplit:
    """Три независимых потока заявок одного экспериментального эпизода."""

    train: Episode
    validation: Episode
    test: Episode


def generate_split(scenario_index: int, episode_index: int, config: Config,
                   scenario: Scenario) -> EpisodeSplit:
    """Train и validation всегда baseline; test соответствует сценарию."""
    seeds = episode_seeds(scenario_index, episode_index)
    return EpisodeSplit(
        train=generate_episode(seeds['train'], config, BASELINE),
        validation=generate_episode(seeds['validation'], config, BASELINE),
        test=generate_episode(seeds['test'], config, scenario),
    )
