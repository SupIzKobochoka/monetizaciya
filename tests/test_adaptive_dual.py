import unittest

import numpy as np

from banks import AdaptiveDualBank
from cashflow import expected_cashflow
from config import Config
from data import Application, Episode
from evaluation import evaluate, score_dual_parameters
from metrics import reference_cutoffs
from simulator import simulate


class AdaptiveDualTest(unittest.TestCase):
    def test_exact_update_after_rejection(self):
        config = Config(horizon=10, budget=1000, loss_limit=100)
        bank = AdaptiveDualBank(0.5, 0.1, 0.001)
        bank.update(False, 1000, 100, config)
        self.assertAlmostEqual(bank.lambda_budget, 0.4)
        self.assertAlmostEqual(bank.mu_loss, 0.09)
        bank.update(True, 200, 30, config)
        self.assertAlmostEqual(bank.lambda_budget, 0.5)
        self.assertAlmostEqual(bank.mu_loss, 0.11)
        bank.update(False, 0, 0, config)
        self.assertGreaterEqual(bank.mu_loss, 0)
        bank.reset()
        self.assertEqual(bank.dual_state(), (0.5, 0.1))

    def test_preliminary_decision_before_hard_constraints(self):
        config = Config(horizon=2, budget=100, loss_limit=100)
        app = Application(0.01, 100, 0.22)
        bank = AdaptiveDualBank(0, 0, 0.00001)
        decisions = simulate(bank, Episode((app, app), (0, 0)), config)
        self.assertEqual([d.preliminary_approved for d in decisions], [True, True])
        self.assertEqual([d.approved for d in decisions], [True, False])
        self.assertEqual(decisions[-1].budget_remaining, 0)
        self.assertGreater(decisions[1].dual_after[0], decisions[1].dual_before[0])
        self.assertEqual(decisions, simulate(bank, Episode((app, app), (0, 0)), config))

    def test_hidden_defaults_not_used(self):
        config = Config(horizon=2, budget=200, loss_limit=100)
        a = Application(0.01, 100, 0.22)
        bank = AdaptiveDualBank(0.04, 0.1, 0.00001)
        first = simulate(bank, Episode((a, a), (0, 0)), config)
        second = simulate(bank, Episode((a, a), (1, 5)), config)
        self.assertEqual([(d.approved, d.dual_after) for d in first],
                         [(d.approved, d.dual_after) for d in second])

    def test_fast_validation_scoring_matches_simulator(self):
        config = Config(horizon=3, budget=170, loss_limit=12)
        apps = (Application(0.01, 100, 0.22), Application(0.1, 90, 0.08),
                Application(0.03, 70, 0.20))
        ep = Episode(apps, (0, 1, 2))
        amounts = np.array([[a.loan_amount for a in apps]])
        flows = np.array([[expected_cashflow(a, config) for a in apps]])
        grid = np.array([[0, 0, 0.001], [0.1, 0.5, 0.0001], [1., 0, 1e-5]])
        actual = score_dual_parameters(amounts, flows[:, :, 0], flows[:, :, 1], grid,
                                       config.budget, config.loss_limit, config.horizon)
        expected = [evaluate(AdaptiveDualBank(*params), [ep], config)[0]['expected_profit']
                    for params in grid]
        np.testing.assert_allclose(actual, expected)

    def test_reference_cutoff_is_monotone(self):
        config = Config()
        cutoffs = reference_cutoffs(np.array([0., .05, .2]), np.array([0., 0., 0.]), config)
        self.assertTrue(np.all(np.diff(cutoffs) <= 0))
        self.assertEqual(cutoffs[-1], 0)


if __name__ == '__main__':
    unittest.main()
