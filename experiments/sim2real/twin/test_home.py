"""No arm, camera, controller process or physical command in these tests."""
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import numpy as np

import protections
from viewer import JointBridge
from . import commission, home


Q = np.deg2rad([-.54,-.386,-.656,-6.754,-1.633,.647,.545])


def passive_rows():
    return [dict(arrival_ns=(120+i)*100_000_000,mode=1,q=Q.tolist()) for i in range(8)]


class HomeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.arm = commission.model()

    def setUp(self):
        patcher = patch.object(protections,"ENFORCE_COLLISION_AND_LIMITS",True)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_only_independent_stable_passive_samples(self):
        np.testing.assert_array_equal(commission.stationary(passive_rows()),Q)
        for change in (dict(mode=2),dict(q=[0.]*7),dict(q=[0.]*6),dict(q=[np.nan]*7),
                       dict(arrival_ns=12_600_000_000),dict(arrival_ns=None)):
            records = passive_rows()
            records[-1].update(change)
            with self.subTest(change=change), self.assertRaises(ValueError):
                commission.stationary(records)
        rows = passive_rows()
        rows[-1]["arrival_ns"]+=100_000_000
        with self.assertRaises(ValueError):
            commission.stationary(rows)
        np.testing.assert_array_equal(commission.stationary(rows,camera_replay=True),Q)

    def test_measured_offsets_are_not_silently_zeroed(self):
        report = commission.startup_report(self.arm,Q)
        np.testing.assert_allclose(report["measured_deg"],np.rad2deg(Q))
        self.assertIsNone(report["arm_version"])
        self.assertFalse(report["control_valid"])
        self.assertEqual(report["hardware_commands"],0)
        for target in report["targets"].values():
            self.assertEqual(target["delta_deg"][6],0.)
            self.assertIn("link02",target["blocked_reason"])
        np.testing.assert_allclose(report["targets"]["startFlat"]["target_deg"][:6],
                                   np.rad2deg([0,0,-.005,-.074,0,0]))
        invalid = Q.copy()
        invalid[1] = -.04
        with self.assertRaises(ValueError):
            commission.startup_report(self.arm,invalid)

    def test_gripper_only_preflight_remains_separate(self):
        target,report = commission.preflight(self.arm,Q)
        np.testing.assert_array_equal(target[:6],Q[:6])
        self.assertAlmostEqual(np.rad2deg(target[6]-Q[6]),-5.)
        self.assertEqual(report["dense_samples"],
                         int(round(np.max(np.abs(target-Q))/commission.RATE/.004))+1)
        self.assertTrue(report["initial_qpos_exact"])
        self.assertEqual(report["hardware_commands"],0)

    def test_invalid_state_file(self):
        with TemporaryDirectory() as temp:
            path = Path(temp)/"states.csv"
            for text in ("","startFlat,0,0,0,0,0,\n","startFlat,0,0,,0,0,0\n",
                         "startFlat,0,0,0,nan,0,0\n","startFlat,0,0,0,0,0,0,\n"*2):
                path.write_text(text)
                with self.assertRaises(ValueError):
                    commission.start_flat(path)

    def test_archive_does_not_fall_back_to_hardware_or_overwrite(self):
        with TemporaryDirectory() as root, patch.object(home,"receive") as receive:
            src,dest = Path(root)/"feedback.json",Path(root)/"result"
            src.write_text(json.dumps(passive_rows()))
            args = ["--input",str(src),"--out",str(dest)]
            with redirect_stdout(io.StringIO()):
                home.main(args)
            report = json.loads((dest/"startup.json").read_text())
            self.assertEqual(report["samples"],8)
            self.assertEqual(report["hardware_commands"],0)
            with patch("sys.stderr",io.StringIO()), self.assertRaises(SystemExit):
                home.main(args)
            receive.assert_not_called()

    def test_first_connection_and_reconnect_do_not_apply(self):
        link = Mock(demo=False)
        bridge = JointBridge(hardware_guard=True)
        bridge.link = link
        link.target_from_feedback.side_effect = lambda q: np.clip(q,*bridge.model.actuator_ctrlrange.T)
        changed = Q.copy()
        changed[6] = -.04
        link.snapshot.side_effect = [(Q,"ready",None),(None,"offline",None),
                                     (changed,"ready",None)]
        with redirect_stdout(io.StringIO()):
            self.assertTrue(bridge.wait_for_feedback())
            np.testing.assert_array_equal(bridge.data.qpos,Q)
            bridge.update()
            bridge.update()
        np.testing.assert_array_equal(bridge.data.qpos,changed)
        np.testing.assert_allclose(bridge.startup_check["measured_deg"],np.rad2deg(changed))
        link.apply.assert_not_called()
        link.hold.assert_not_called()

    def test_triangle_check_is_not_the_convex_hull(self):
        try:
            mesh = home.FoldMeshes(self.arm)
        except ImportError:
            self.skipTest("install python-fcl with qwen_twin.sh --setup")
        self.assertGreater(min(mesh.gaps(Q)),1.)
        self.assertEqual(min(mesh.gaps(np.zeros(7))),0.)
        flat = np.r_[commission.start_flat(),0.]
        self.assertGreater(min(mesh.gaps(flat)),1.)
        p = flat.copy()
        p[2] += np.deg2rad(.28)
        self.assertLess(p[2],0.)
        self.assertEqual(min(mesh.gaps(p)),0.)
        q0 = Q.copy()
        q0[6] = 0.
        result = home.analyze(self.arm,np.array([q0,flat]),np.array([0.,1.]),mesh,Q)
        self.assertTrue(result["first_reference_mismatch"])
        self.assertAlmostEqual(result["gripper_change_deg"],-.545)
