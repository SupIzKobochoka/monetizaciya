import unittest

import numpy as np

from config import Config, episode_seeds
from data import generate_episode, generate_split
from scenarios import BASELINE, SCENARIOS


class ScenarioTest(unittest.TestCase):
    """Проверяет воспроизводимость и изоляцию сдвигов."""

    def test_independent_scenarios(self) -> None:
        seeds = [seed for i in range(len(SCENARIOS)) for j in range(200)
                 for seed in episode_seeds(i, j).values()]
        self.assertEqual(len(seeds), len(set(seeds)))

    def test_splits(self) -> None:
        config = Config()
        for i, scenario in enumerate(SCENARIOS):
            split = generate_split(i, 0, config, scenario)
            seeds = episode_seeds(i, 0)
            self.assertEqual(split.train, generate_episode(seeds['train'], config, BASELINE))
            self.assertEqual(split.validation, generate_episode(seeds['validation'], config, BASELINE))
            self.assertEqual(split.test, generate_episode(seeds['test'], config, scenario))
            self.assertNotEqual(split.train, split.validation)
            self.assertNotEqual(split.validation, split.test)

    def test_shifts(self) -> None:
        config = Config()
        base = generate_episode(200, config, BASELINE)
        for scenario in SCENARIOS:
            episode = generate_episode(200, config, scenario)
            self.assertEqual(episode, generate_episode(200, config, scenario))
            self.assertEqual(len(episode.applications), config.horizon)
            self.assertEqual(len(episode.default_periods), config.horizon)
            self.assertTrue(all(0 <= app.pd <= 1 for app in episode.applications))
            self.assertTrue(all(0 <= p <= config.term for p in episode.default_periods))
            np.testing.assert_allclose([a.loan_amount for a in episode.applications], [a.loan_amount * scenario.amount_multiplier for a in base.applications])
            np.testing.assert_allclose([a.rate for a in episode.applications], [a.rate + scenario.rate_shift for a in base.applications])
            if scenario.pd_mean is None:
                self.assertEqual(episode.default_periods, base.default_periods)
            if scenario.timing == 'abrupt':
                self.assertEqual(episode.applications[:500], base.applications[:500])
