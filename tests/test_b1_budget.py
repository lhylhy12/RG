"""Budget transitions preserve completed updates and use one paired LR curve."""
import copy
import math
import unittest
from rgbt.b1_schedule import learning_rate


class BudgetScheduleTests(unittest.TestCase):
    def setUp(self):
        self.old = dict(epochs=500, warmup_epochs=10, lr=6e-5, lr_power=.9)
        self.new = dict(self.old, epochs=300,
                        lr_retarget=dict(original_epochs=500, switch_epoch=80))
        self.steps = 99

    def test_completed_history_is_unchanged_for_both_resume_points(self):
        for update in range(80 * self.steps):
            expected = self.old['lr'] * (update / 990 if update < 990 else
                                        (1 - update / 49500) ** .9)
            self.assertEqual(learning_rate(self.old, update, self.steps), expected)
            self.assertEqual(learning_rate(self.new, update, self.steps), expected)

    def test_transition_is_continuous_monotonic_and_finishes_at_zero(self):
        boundary = 80 * self.steps
        self.assertAlmostEqual(learning_rate(self.new, boundary, self.steps),
                               learning_rate(self.old, boundary, self.steps), places=18)
        previous = math.inf
        for update in range(10 * self.steps, 300 * self.steps + 1):
            value = learning_rate(self.new, update, self.steps)
            self.assertGreaterEqual(value, 0.)
            self.assertLessEqual(value, previous)
            previous = value
        self.assertEqual(previous, 0.)
        self.assertGreater(learning_rate(self.new, 300 * self.steps - 1, self.steps), 0.)

    def test_invalid_budget_boundaries_are_rejected(self):
        for switch in (0, 300, 500):
            cfg = copy.deepcopy(self.new)
            cfg['lr_retarget']['switch_epoch'] = switch
            with self.assertRaises(ValueError):
                learning_rate(cfg, 0, self.steps)


if __name__ == '__main__':
    unittest.main()
