import itertools
import unittest
from dataclasses import replace
from unittest.mock import patch

from banks import LossBasedBank, solve_offline
from cashflow import expected_cashflow
from config import Config
from data import Application, Episode, EpisodeSplit, generate_split
from evaluation import tune_banks
from main import experiment_cases, run_scenario
from metrics import calculate_metrics
from scenarios import BASELINE
from simulator import simulate


class OfflineOptimumTest(unittest.TestCase):
    def setUp(self):
        self.apps = (
            Application(.01, 100, .20),
            Application(.15, 80, .22),
            Application(.02, 70, .16),
            Application(.10, 90, .15),
            Application(.04, 130, .08),
        )
        self.config = Config(horizon=len(self.apps), budget=220, loss_limit=5)

    def test_exact_optimum_matches_brute_force(self):
        flows = [expected_cashflow(a, self.config) for a in self.apps]
        candidates = []
        for mask in itertools.product((0, 1), repeat=len(self.apps)):
            if (sum(x * a.loan_amount for x, a in zip(mask, self.apps)) <= self.config.budget
                    and sum(x * f[1] for x, f in zip(mask, flows)) <= self.config.loss_limit):
                candidates.append(sum(x * f[0] for x, f in zip(mask, flows)))
        bank = solve_offline(self.apps, self.config)
        self.assertAlmostEqual(bank.optimum, max(candidates), places=8)
        self.assertAlmostEqual(bank.mip_gap, 0)
        ep = Episode(self.apps, (0, 1, 0, 3, 0))
        decisions = simulate(bank, ep, self.config)
        self.assertEqual(tuple(d.approved for d in decisions), bank.plan)
        metrics = calculate_metrics(decisions, self.config)
        self.assertAlmostEqual(metrics['expected_profit'], bank.optimum)
        self.assertEqual(metrics['budget_violation'], 0)
        self.assertEqual(metrics['loss_violation'], 0)
        # Фактические дефолты влияют лишь на реализованную прибыль.
        decisions2 = simulate(bank, Episode(self.apps, (1, 0, 5, 0, 4)), self.config)
        self.assertEqual(tuple(d.approved for d in decisions2), bank.plan)

    def test_nothing_feasible(self):
        config = replace(self.config, budget=1.)
        bank = solve_offline(self.apps, config)
        self.assertEqual(bank.plan, (False,) * len(self.apps))
        self.assertEqual(bank.optimum, 0.)

    def test_loss_fallback_recorded(self):
        config = Config(horizon=2, budget=1000, loss_limit=1000)
        apps = (Application(.01, 100, .22), Application(.03, 100, .18))
        bank = next(b for b in tune_banks([Episode(apps, (0, 0))], config)
                    if isinstance(b, LossBasedBank))
        self.assertFalse(bank.validation_target_met)
        self.assertAlmostEqual(bank.validation_utilization, .2)

    def test_resource_cases_and_common_stream(self):
        cases = experiment_cases(Config())
        self.assertEqual(len(cases), 12)
        self.assertEqual(len(experiment_cases(Config(), 'resources')), 5)
        self.assertEqual(len(experiment_cases(Config(), 'market')), 8)
        resources = experiment_cases(Config(), 'resources')
        self.assertEqual(len({(c.budget, c.loss_limit) for _, _, c in resources}), 5)
        tiny_config = replace(Config(), horizon=5)
        streams = [generate_split(i, 200, replace(c, horizon=tiny_config.horizon), BASELINE)
                   for _, i, c in resources]
        self.assertTrue(all(ep == streams[0] for ep in streams))

    def test_integration_on_fixed_fixture(self):
        # Не рыночный эксперимент: один заданный вручную поток из 5 заявок.
        ep = Episode(self.apps, (0, 0, 0, 0, 0))
        with patch('main.generate_split', return_value=EpisodeSplit(ep, ep, ep)):
            result = run_scenario(0, self.config, 1, 200)
        self.assertEqual(len(result['rows_by_bank']), 5)
        self.assertEqual(result['rows_by_bank']['offline_optimum'][0]['regret'], 0)
        self.assertTrue(all(rows[0]['regret'] >= 0 for rows in result['rows_by_bank'].values()))


if __name__ == '__main__':
    unittest.main()
