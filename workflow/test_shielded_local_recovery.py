"""Regression checks run on the scientific worker before building any cubes."""
import unittest
import numpy as np
from shield_background_all_halos import recover_local_rate, assert_rate_roundoff_equal


class LocalRecoveryTests(unittest.TestCase):
    def test_independent_background_roundoff(self):
        bg = np.array([0., 1e-30, 1e-12])
        assert_rate_roundoff_equal(bg * (1 + 2.4e-15), bg)

    def test_background_change_is_rejected(self):
        with self.assertRaises(AssertionError):
            assert_rate_roundoff_equal(np.array([1e-12 * (1 + 1e-10)]),
                                       np.array([1e-12]))
        with self.assertRaises(AssertionError):
            assert_rate_roundoff_equal(np.array([1e-30]), np.array([0.]))

    def test_control_roundoff_is_not_amplified(self):
        bg = np.full((3, 2), 1e-12)
        before = bg.copy()
        before[1, 0] = np.nextafter(bg[1, 0], np.inf)
        before[2, 1] = np.nextafter(bg[2, 1], 0)
        local, _, _ = recover_local_rate(
            before, bg, np.zeros((1, 2)), np.zeros(3), bg, True)
        np.testing.assert_array_equal(local, np.zeros_like(bg))
        np.testing.assert_array_equal(50 * local + bg * .01, bg * .01)

    def test_saved_small_component_is_preserved(self):
        bg = np.full((3, 2), 1e-12)
        saved = np.full((1, 2), 1e-30)
        before = bg.copy()
        before[1:] += 1e-25
        local, _, _ = recover_local_rate(before, bg, saved, np.ones(3), bg)
        np.testing.assert_array_equal(local[:1], saved)
        np.testing.assert_array_equal(local[1:], before[1:] - bg[1:])

    def test_inconsistent_control_fails(self):
        bg = np.full((3, 2), 1e-12)
        with self.assertRaises(AssertionError):
            recover_local_rate(bg * 2, bg, np.zeros((1, 2)), np.zeros(3), bg, True)

    def test_nonzero_control_intensity_fails(self):
        bg = np.full((3, 2), 1e-12)
        with self.assertRaises(AssertionError):
            recover_local_rate(bg, bg, np.zeros((1, 2)), np.ones(3), bg, True)


if __name__ == '__main__':
    unittest.main()
