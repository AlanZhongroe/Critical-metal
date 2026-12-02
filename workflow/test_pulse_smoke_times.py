"""Regression checks for endpoint and zero-width pulse smoke sampling."""
import unittest
from run_square_pulse_grid import smoke_sample_times


class SmokeTimesTest(unittest.TestCase):
    def test_zero_width_control(self):
        times=smoke_sample_times(0.,0.,20.,35.)
        self.assertEqual(times[0],0.)
        self.assertEqual(times[-1],35.)
        self.assertIn(17.5,times)
        self.assertTrue(all(0<=t<=35 for t in times))

    def test_ordinary_pulse_edges(self):
        times=smoke_sample_times(5.,10.,20.,35.)
        for t in [5.-1e-7,5.,10.-1e-7,10.,10.+1e-7,20.-1e-7,20.]:
            self.assertIn(t,times)

    def test_start_end_and_boundary(self):
        times=smoke_sample_times(0.,35.,0.,35.)
        self.assertTrue(all(0<=t<=35 for t in times))
        self.assertIn(0.,times)
        self.assertIn(35.,times)

    def test_invalid_interval(self):
        for args in [(-1,0,10,35),(10,5,20,35),(0,40,20,35),(0,0,0,0)]:
            with self.assertRaises(ValueError):smoke_sample_times(*args)


if __name__=='__main__':unittest.main()
