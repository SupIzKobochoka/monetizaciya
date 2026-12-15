import unittest

from banks import ApprovalRateBank, ProfitBasedBank
from config import Config, episode_seeds
from data import Application, Episode, generate_episode
from metrics import calculate_metrics
from simulator import simulate, expected_profit, expected_loss, realized_cashflow


class SimulatorTest(unittest.TestCase):
    """Проверки воспроизводимости, ограничений и расчета прибыли."""

    def test_seeds(self) -> None:
        self.assertEqual(len(set(episode_seeds(0, 0).values())), 3)
        self.assertEqual(generate_episode(0, Config()), generate_episode(0, Config()))

    def test_limits(self) -> None:
        app = Application(0.1, 100, 0.2)
        episode = Episode((app, app), (0, 1))
        for config in [Config(budget=100, loss_limit=100), Config(budget=1000, loss_limit=expected_loss(app, Config()))]:
            decisions = simulate(ApprovalRateBank(1), episode, config)
            self.assertEqual([d.approved for d in decisions], [True, False])
            metrics = calculate_metrics(decisions, config)
            self.assertEqual(metrics['budget_violation'], 0)
            self.assertEqual(metrics['loss_violation'], 0)

    def test_profit_bank_cutoff(self) -> None:
        config = Config()
        bank = ProfitBasedBank(0.05)
        for rate in (0.08, 0.22):
            for amount in (50_000, 150_000):
                self.assertTrue(bank.decide(Application(0.05, amount, rate), config))
                self.assertFalse(bank.decide(Application(0.06, amount, rate), config))

    def test_fast_grid(self) -> None:
        import numpy as np
        from evaluation import score_cutoffs, evaluate
        from cashflow import expected_cashflow
        config = Config(horizon=30, budget=500_000, loss_limit=8_000)
        episodes = [generate_episode(seed, config) for seed in range(3)]
        grid = np.array([0.0, 0.0512, 0.15, 1.0])
        pd = np.array([[a.pd for a in ep.applications] for ep in episodes])
        amount = np.array([[a.loan_amount for a in ep.applications] for ep in episodes])
        flows = np.array([[expected_cashflow(a, config) for a in ep.applications] for ep in episodes])
        actual = score_cutoffs(pd, amount, flows[:, :, 0], flows[:, :, 1], grid,
                               config.budget, config.loss_limit)
        for cutoff, values in zip(grid, actual):
            rows = evaluate(ApprovalRateBank(cutoff), episodes, config)
            expected = [np.mean([r[key] for r in rows]) for key in
                        ('approval_rate', 'expected_profit', 'budget_utilization', 'loss_rate')]
            np.testing.assert_allclose(values, expected)

    def test_profit_and_delay(self) -> None:
        config = Config()
        app = Application(0.2, 100, 0.2)
        good = simulate(ApprovalRateBank(1), Episode((app,), (0,)), config)[0]
        bad = simulate(ApprovalRateBank(1), Episode((app,), (1,)), config)[0]
        self.assertAlmostEqual(good.realized_profit, 16)
        self.assertAlmostEqual(bad.realized_profit, -60 - 4 * 10 / 55)
        q = 1 - (1 - app.pd) ** (1 / config.term)
        expected = 0.8 * 16 + sum(
            (1 - q) ** (k - 1) * q * realized_cashflow(app, k, config)[0]
            for k in range(1, config.term + 1)
        )
        self.assertAlmostEqual(expected_profit(app, config), expected)
        late = simulate(ApprovalRateBank(1), Episode((app,), (6,)), config)[0]
        self.assertAlmostEqual(late.realized_loss, 30)
        self.assertEqual(late.settlement_step, 7)
        self.assertEqual(late.default_indicator, 1)
        self.assertEqual(bad.settlement_step, 2)
        self.assertEqual(good.settlement_step, 11)
        self.assertEqual(good.approved, bad.approved)


if __name__ == '__main__':
    unittest.main()
