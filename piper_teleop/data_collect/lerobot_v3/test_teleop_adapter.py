"""Exercise reviewed limiting code against a fake SDK; never connect CAN."""
import sys
from pathlib import Path
import unittest
from unittest.mock import patch
import numpy as np

from .core import EventHub
from .sources import CommandTap


class ReviewedAdapterTests(unittest.TestCase):
    def test_original_limiter_and_exact_action_capture(self):
        sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
        # The isolated Writer environment intentionally has no python-can.
        # Make hardware construction impossible even if dry_run regresses.
        import types
        sdk_module = types.ModuleType("piper_sdk")
        def forbidden_sdk(*args, **kwargs):
            raise AssertionError("Hardware SDK construction is forbidden in this test")
        sdk_module.C_PiperInterface_V2 = forbidden_sdk
        with patch.dict(sys.modules, {"piper_sdk": sdk_module}):
            from piper_teleop.piper_teleop_reviewed import PiperTeleop
        class FakeSDK:
            def JointCtrl(self,*args): self.joints=args
            def GripperCtrl(self,opening,*args): self.opening=opening
        # Explicitly dry-run construction: no connection, queries, enable, or ARM prompt.
        teleop=PiperTeleop(dry_run=True)
        hub=EventHub(); sdk=FakeSDK()
        teleop.piper=CommandTap(sdk,hub)
        teleop._base_pos=np.array([0,0.5,-0.5,0,0,0],dtype=float)
        teleop._base_grip=0.03
        teleop._check_live_feedback=lambda now: None
        # Switch only after the hardware object is replaced by this local fake.
        teleop.dry_run=False
        with patch('piper_teleop.piper_teleop_reviewed.time.monotonic',side_effect=[10.0,10.05]):
            teleop.send_cmd([0]*7)
            first=hub.events['action'][-1]['payload'].copy()
            teleop.send_cmd([10000]*6+[45])
        last=hub.events['action'][-1]
        self.assertEqual(last['sdk_joint_int'],list(sdk.joints))
        self.assertEqual(last['sdk_gripper_um'],sdk.opening)
        self.assertTrue(np.all(np.abs(last['payload'][:6]-first[:6]) <= teleop.max_joint_vel*0.05+2e-5))
        mapped=teleop._deg_to_rad_mapped([1,2,3,4,5,6,0])
        np.testing.assert_allclose(mapped[3:5],np.deg2rad([4,-5]))
        self.assertTrue(np.all(np.rad2deg(last['payload'][:6]) >= teleop.joint_lo_deg-0.002))
        self.assertTrue(np.all(np.rad2deg(last['payload'][:6]) <= teleop.joint_hi_deg+0.002))


class TrackingGuardTests(unittest.TestCase):
    def make_teleop(self):
        import types
        stub = types.ModuleType("piper_sdk")
        def forbidden(*args, **kwargs):
            raise AssertionError("Hardware construction forbidden")
        stub.C_PiperInterface_V2 = forbidden
        with patch.dict(sys.modules, {"piper_sdk": stub}):
            from piper_teleop.piper_teleop_reviewed import PiperTeleop
        teleop = PiperTeleop(dry_run=True)
        class SDK:
            def __init__(self): self.calls = []
            def GetArmEnableStatus(self): return [True] * 6
            def DisconnectPort(self): self.calls.append("disconnect")
            def DisablePiper(self): raise AssertionError("Automatic disable forbidden")
            def DisableArm(self, *args): raise AssertionError("Automatic disable forbidden")
            def GripperCtrl(self, *args): raise AssertionError("Unexpected gripper command")
        sdk = SDK()
        teleop.piper = sdk
        teleop.dry_run = False
        teleop._inited_cmd = True
        teleop._last_cmd_pos = np.deg2rad([0, 30, -30, 0, 0, 0])
        self.actual = np.array([14.3, 30, -30, 0, 0, 0], dtype=float)
        teleop.read_follower = lambda: (np.deg2rad(self.actual), 0.08)
        return teleop, sdk

    def test_previous_14_degree_case_is_within_new_limit(self):
        teleop, sdk = self.make_teleop()
        teleop._check_live_feedback(10.0)
        teleop._check_live_feedback(11.0)
        self.assertIsNone(teleop.last_tracking_fault)
        self.assertEqual(teleop.control_profile()["tracking_error_limit_deg"], 15.0)
        self.assertFalse(teleop.control_profile()["automatic_disable_on_exit"])
        teleop.close()
        self.assertEqual(sdk.calls, ["disconnect"])

    def test_sustained_error_records_joint_and_never_disables(self):
        teleop, sdk = self.make_teleop()
        self.actual[0] = 16.0
        teleop._check_live_feedback(10.0)
        teleop._check_live_feedback(10.3)
        with self.assertRaisesRegex(RuntimeError, "J1.*16.0.*15"):
            teleop._check_live_feedback(10.5)
        detail = teleop.last_tracking_fault
        self.assertEqual(detail["joint"], 1)
        self.assertAlmostEqual(detail["actual_joint_deg"][0], 16.0)
        self.assertAlmostEqual(detail["target_joint_deg"][0], 0.0)
        self.assertAlmostEqual(detail["duration_s"], 0.5)
        teleop.close()
        self.assertEqual(sdk.calls, ["disconnect"])

    def test_transient_error_timer_resets_after_recovery(self):
        teleop, sdk = self.make_teleop()
        self.actual[0] = 16.0
        teleop._check_live_feedback(10.0)
        self.actual[0] = 14.3
        teleop._check_live_feedback(10.1)
        self.actual[0] = 16.0
        teleop._check_live_feedback(10.2)
        teleop._check_live_feedback(10.5)
        self.assertIsNone(teleop.last_tracking_fault)
        teleop.close()
        self.assertEqual(sdk.calls, ["disconnect"])
