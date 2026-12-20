"""Path-clock and encoder-log regressions. No hardware, viewer or physics steps."""
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

import protections
from twin.path_mpc import JointLead, HARD_MM, LEAD_MM, PathMPC
from twin.payload import tcp_from_encoders


class Guarded(unittest.TestCase):
    def setUp(self):
        patcher = patch.object(protections,"ENFORCE_STALL_STOP",True)
        patcher.start()
        self.addCleanup(patcher.stop)


class LagBounds(Guarded):
    def test_intermediate_axes_do_not_escape_bound(self):
        # Check exact forward kinematics against the box over corner and
        # interior points, including the 18:58 third approach (J2/J3 cancel).
        measured = np.deg2rad([-.1362,3.1766,-2.7415,-5.506,-4.1454,.2532,-.8069])
        cmd = np.deg2rad([-.1604,3.8448,-3.5136,-5.5238,-4.1104,.2511,-.8069])
        rng = np.random.default_rng(20261220)
        for i in range(12):
            if i:
                measured = np.deg2rad(rng.uniform([-45.,0.,-110.,-35.,-45.,-45.,-67.],
                                                   [45.,110.,0.,50.,45.,45.,0.]))
                cmd = measured+np.deg2rad(rng.uniform(-1.5,1.5,size=7))
            lead = JointLead(measured)
            self.assertAlmostEqual(lead.bound_mm(measured),0.)
            bound = lead.bound_mm(cmd)
            xyz = tcp_from_encoders(cmd)[:3,3]
            if not i:
                self.assertAlmostEqual(bound,7.39,places=2)
                self.assertAlmostEqual(np.linalg.norm(tcp_from_encoders(measured)[:3,3]-xyz)*1000.,
                                       5.11,places=2)
            corners = ((np.arange(64)[:,None]>>np.arange(6))&1)
            for frac in np.vstack([corners,rng.random((32,6))]):
                q = measured.copy()
                q[:6] += frac*(cmd-measured)[:6]
                dist = np.linalg.norm(tcp_from_encoders(q)[:3,3]-xyz)*1000.
                self.assertLessEqual(dist,bound+1.e-9)

    def test_one_step_backtracks_on_the_same_curve(self):
        # Choose a slope whose single-step lead bound exceeds LEAD_MM.
        q = np.deg2rad([.0226,5.157,-2.4684,-2.4116,-4.1417,.2549,-.8018])
        sent = np.deg2rad([-.0168,5.2404,-2.9635,-2.524,-4.027,.2467,-.8028])
        scale = LEAD_MM*2.
        stage = SimpleNamespace(at=lambda t:sent+np.deg2rad([0.,2.,-2.,0.,0.,0.,0.])*scale*t)
        mpc,lead = PathMPC(),JointLead(q)
        advance = mpc.limit_advance(stage,0.,.05,.02,lead)
        self.assertTrue(0.<advance<.02)
        self.assertAlmostEqual(mpc.rate,advance/.05)
        self.assertLessEqual(lead.bound_mm(stage.at(advance)),LEAD_MM)
        self.assertGreater(lead.bound_mm(stage.at(advance+1.e-5)),LEAD_MM)


class PathControl(Guarded):
    def setUp(self):
        super().setUp()
        self.mpc = PathMPC()
        # A path in metres with a nominal 8 mm/s tangent in +Z.
        self.stage = SimpleNamespace(duration=4.,timing=np.array([0.,4.]),
                                     xyz=np.array([[0.,0.,0.],[0.,0.,.032]]))

    def step(self, elapsed, error=(0.,0.,0.), dt=.05):
        ref = np.array([0.,0.,elapsed*8.])
        return self.mpc.solve(self.stage,elapsed,dt,ref-error,ref,ref,.3)

    def test_lateral_and_longitudinal_error_are_distinct(self):
        advance,info = self.step(1.,[1.,0.,4.8])
        self.assertAlmostEqual(info["along_mm"],4.8)
        self.assertAlmostEqual(info["cross_mm"],1.)
        self.assertGreater(advance,0.)
        self.assertLessEqual(advance*8.+np.hypot(1.,4.8),LEAD_MM+1.e-9)
        self.assertEqual(len(self.mpc.previous),12)
        self.assertAlmostEqual(self.mpc.previous[-1],0.,places=5)
        self.assertAlmostEqual(advance,.05*self.mpc.previous[0],places=6)

    def test_braking_and_reacquisition(self):
        for i in range(12):
            self.step(.03*i)
        self.assertGreater(self.mpc.rate,.3)
        advance,_ = self.step(.36,[0.,0.,LEAD_MM+.1])
        self.assertEqual(advance,0.)
        self.mpc.reset()
        self.assertIsNone(self.mpc.previous)
        _,info = self.step(.36,dt=.022)
        self.assertLessEqual(info["rate"],.022*self.mpc.slew+1.e-4)
        self.assertEqual(info["observed_mm_s"],0.)

    def test_predicted_lag_waits_and_recovers_without_reset(self):
        self.step(.2)
        advance,info = self.mpc.solve(self.stage,.2,.05,[0.,0.,-3.5],[0.,0.,1.6],
                                      [0.,0.,1.6],.77,envelope_mm=LEAD_MM+5.)
        self.assertEqual(advance,0.)
        self.assertEqual(info["envelope_mm"],LEAD_MM+5.)
        self.assertIsNotNone(self.mpc.previous)
        advance,info = self.step(.2,[0.,0.,3.4])
        self.assertGreater(advance,0.)
        self.assertLessEqual(advance,self.mpc.slew*.05**2+1.e-8)

    def test_terminal_braking_on_variable_intervals(self):
        # Check the algebraic rate constraints all the way to the last point.
        for intervals in ((.05,),(.022,.041,.018,.029,.05)):
            self.mpc.reset()
            elapsed = 3.45
            for i in range(120):
                dt = intervals[i%len(intervals)]
                previous = self.mpc.rate
                advance,info = self.step(elapsed,dt=dt)
                self.assertGreaterEqual(advance,0.)
                self.assertLessEqual(advance,dt*min(self.mpc.cruise,previous+self.mpc.slew*dt)+1.e-5)
                self.assertLessEqual(info["horizon_advance_s"],4.-elapsed+1.e-5)
                elapsed += advance
                self.assertLessEqual(elapsed,4.)
                if elapsed==4.:
                    break
            self.assertEqual(elapsed,4.)

    def test_no_partial_solution_or_stale_input(self):
        for gap in (HARD_MM+0.1,np.nan):
            with self.assertRaises(ValueError):
                self.step(1.,[gap,0.,0.])
        with self.assertRaises(ValueError):
            self.step(1.,dt=0.)
        fail = Mock()
        fail.solve.return_value.info.status = "primal infeasible"
        with patch.object(self.mpc.backend,"OSQP",return_value=fail):
            with self.assertRaisesRegex(RuntimeError,"未收敛"):
                self.step(1.)
        self.assertIsNone(self.mpc.previous)
        self.assertEqual(self.mpc.rate,0.)

    def test_unexpected_solver_error_becomes_a_stop(self):
        backend = self.mpc.backend
        with patch.object(backend,"OSQP",side_effect=backend.interface.OSQPException("invalid")):
            with self.assertRaisesRegex(RuntimeError,"求解器异常"):
                self.step(1.)


if __name__ == "__main__":
    unittest.main()
