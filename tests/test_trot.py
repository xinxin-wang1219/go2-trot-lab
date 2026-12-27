import unittest

import numpy as np

from run import load_simulation, run_episode
from trot_controller import Go2TrotController, leg_ik


class TrotControllerTests(unittest.TestCase):
    def test_home_pose_ik(self):
        thigh, calf = leg_ik(0.0, -0.265, 0.213)
        self.assertAlmostEqual(thigh, 0.8994, places=3)
        self.assertAlmostEqual(calf, -1.7988, places=3)

    def test_controller_starts_and_stops(self):
        model, data = load_simulation()
        controller = Go2TrotController(model)
        controller.start(0.3)
        for _ in range(700):
            _, torque, _ = controller.update(data)
            self.assertEqual(len(torque), 12)
        self.assertEqual(controller.mode, "trotting")
        controller.stop()
        for _ in range(600):
            _, _, _ = controller.update(data)
        self.assertEqual(controller.mode, "standing")

    def test_closed_loop_velocity_tracking(self):
        result = run_episode(0.3, feedback=True, duration=8.0)
        self.assertTrue(result.completed)
        self.assertFalse(result.fell)
        self.assertLess(abs(result.mean_speed_mps - 0.3), 0.03)
        self.assertLess(result.max_tilt_deg, 5.0)
        self.assertLess(result.final_stop_speed_norm, 0.05)


if __name__ == "__main__":
    unittest.main()
