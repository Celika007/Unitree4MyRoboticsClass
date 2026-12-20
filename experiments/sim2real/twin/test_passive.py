"""No device or actuator is opened by these tests."""
from contextlib import contextmanager
from pathlib import Path
import socket
import struct
from tempfile import TemporaryDirectory
from threading import Event
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from . import passive
from .field import DEFAULT, wrist_check
from .geometry import Camera, apply, transform
from .monitor import Mirror, recording
from .rig import LAYOUT, REFERENCE, estimate_camera, grid_points, read, table_pnp
from .tabletop import Tabletop, UNIT, cuboid_pose


class FeedbackTests(unittest.TestCase):
    def setUp(self):
        factory = patch.object(passive.socket,"socket")
        self.port = factory.start().return_value
        self.addCleanup(factory.stop)
        self.receiver = passive.Feedback()
        self.addCleanup(self.receiver.close)

    @staticmethod
    def packet(t_ms,*,peer=passive.CONTROLLER,valid=True):
        ancillary = [(socket.SOL_SOCKET,passive.STAMPNS,passive.TIMESPEC.pack(32,t_ms*10**6))]
        head = struct.pack("<2si",b"\xfe\xff" if valid else b"__",1)
        q = b"".join(struct.pack("<4fbBBbBB",0.,0.,0.,i/10,0,0,0,0,0,0) for i in range(7))
        return head+q+struct.pack("<6d",0,0,0,.1,.2,.3),ancillary,0,peer

    def test_nearest_both_sides_and_no_transmit(self):
        self.port.recvmsg.side_effect = [self.packet(100),self.packet(200),BlockingIOError()]
        self.receiver.drain()
        q = self.receiver.nearest(32_160_000_000)
        self.assertAlmostEqual(q.age_ms,-40.)
        self.assertAlmostEqual(q.q[-1],.6)
        self.assertAlmostEqual(q.posture[4],.2)
        self.assertAlmostEqual(self.receiver.nearest(32_120_000_000).age_ms,20)
        self.assertIsNone(self.receiver.nearest(32_260_000_000))
        for operation in ("connect","send","sendto","sendmsg"):
            getattr(self.port,operation).assert_not_called()

    def test_invalid_packet_cannot_refresh_state(self):
        self.port.recvmsg.side_effect = [self.packet(1),self.packet(2,peer=("127.0.0.1",9000)),
                                         self.packet(30,valid=False),self.packet(25),BlockingIOError()]
        self.receiver.drain()
        self.assertIsNone(self.receiver.nearest(32_031_000_000))
        self.assertEqual(self.receiver.counts["valid"],1)
        self.assertEqual(self.receiver.counts["invalid"],1)
        self.assertEqual(self.receiver.counts["outside_interval"],1)

    def test_current_stream_reused_and_files_not_overwritten(self):
        camera = Mock()
        camera.version.return_value = (4,6,0)
        image = np.zeros((480,640,3),np.uint8)
        image[-1,-1] = (1,2,3)
        camera.frame.return_value = image
        with TemporaryDirectory() as tmp:
            @contextmanager
            def slot():
                yield Path(tmp)/"request"
            out = Path(tmp)/"captured"
            with patch.object(passive,"observation_slot",slot),patch.object(
                    passive,"OpenMVCamera",return_value=camera):
                result = passive.capture(out,2,camera_only=True)
            self.assertEqual(result["paired"],0)
            camera.start.assert_not_called()
            camera.close.assert_called_once()
            rgb,row = next(recording(out))
            self.assertIsNone(row["q"])
            np.testing.assert_array_equal(rgb[0,0],[1,2,3])
            with self.assertRaises(FileExistsError):
                list(passive.logged([],{},out))

    def test_slow_viewer_does_not_erase_camera_samples(self):
        complete = Event()
        rgb = np.zeros((7,8,3),np.uint8)
        def capture():
            for i in range(9):
                yield rgb,dict(t=float(i),read_ms=9.,q=None)
            complete.set()
        with TemporaryDirectory() as tmp:
            dest = Path(tmp)/"run"
            meta = {}
            with passive.latest(passive.logged(capture(),meta,dest),meta) as frames:
                self.assertTrue(complete.wait(3.))
                self.assertEqual([row["t"] for _,row in frames],[8.])
            self.assertEqual(meta["superseded"],8)
            self.assertEqual(len(list(dest.glob("*.png"))),9)
            self.assertEqual(read(dest/"frames.json")["meta"]["frames"],9)

    def test_capture_error_reaches_observer(self):
        def bad_camera():
            raise TimeoutError("OpenMV offline")
            yield
        with passive.latest(bad_camera(),{}) as frames:
            with self.assertRaisesRegex(TimeoutError,"OpenMV offline"):
                next(frames)


class LabTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cv2.setNumThreads(1)
        cls.mirror = Mirror(LAYOUT)
        cls.layout = read(LAYOUT)
        cls.ref = read(REFERENCE)

    def test_all_seven_encoder_values_and_fk(self):
        q = np.deg2rad([-.54,-.34,-.656,-6.75,-1.6,.65,.545])
        row = dict(q=q)
        self.mirror.update(row)
        d = self.mirror.data
        angles = Rotation.from_matrix(d.body("gripperStator").xmat.reshape(3,3)).as_euler("xyz")
        row["posture"] = np.r_[angles,d.body("gripperMover").xpos]
        err = self.mirror.update(row)
        self.assertLess(err["hinge_mm"],1.e-6)
        self.assertLess(err["orientation_deg"],1.e-6)
        np.testing.assert_equal(d.qpos,q)
        self.assertIsNone(self.mirror.update(dict(q=None)))
        self.assertTrue(self.mirror.arm_ids)
        np.testing.assert_equal(self.mirror.model.geom_rgba[self.mirror.arm_ids,3],0.)
        self.mirror.update(row)
        np.testing.assert_equal(self.mirror.model.geom_rgba[self.mirror.arm_ids,3],
                                self.mirror.default_alpha)
        with self.assertRaises(ValueError):
            self.mirror.update(dict(q=[np.nan]*7))

    def test_hole_pitch_and_synthetic_pose(self):
        xyz,obs = grid_points(self.ref)
        self.assertEqual(len(xyz),21)
        self.assertAlmostEqual(np.linalg.norm(xyz[1]-xyz[0]),.0254)
        K = np.array([[575.,0,319.5],[0,575.,239.5],[0,0,1.]])
        T = transform([-.10,.25,.25],Rotation.from_euler("x",2.7))
        camera = Camera(K,np.zeros(5),T,640,480,"synthetic")
        uv = camera.project(xyz)
        _,C,err = table_pnp(xyz,uv,K,np.zeros(5))
        self.assertLess(err,.001)
        np.testing.assert_allclose(C,T[:3,3],atol=1.e-5)
        with self.assertRaises(ValueError):
            table_pnp(xyz,obs[::-1].copy(),K,np.zeros(5))

    def test_camera_estimate_excludes_mat_and_objects(self):
        camera,r = estimate_camera(self.mirror.model,self.ref,self.layout)
        self.assertFalse(r["control_valid"])
        self.assertLess(r["rms_px"]["grid"],2.)
        changed = dict(self.ref,edges={},objects={},wrist_check={"manual_uv":[0,0]})
        other,_ = estimate_camera(self.mirror.model,changed,dict(self.layout,board_pixels=[]))
        np.testing.assert_allclose(other.T_base_camera,camera.T_base_camera)

    @unittest.skipUnless((DEFAULT/"0000.png").is_file(),"需要原始标注照片")
    def test_wrist_residual_only_for_original_exposure(self):
        _,row = next(recording(DEFAULT))
        camera,_ = estimate_camera(self.mirror.model,self.ref,self.layout)
        self.mirror.update(row)
        result = wrist_check(DEFAULT/row["file"],self.mirror,camera,self.ref)
        self.assertFalse(result["used_for_fit"])
        self.assertAlmostEqual(result["error_px"],32.21,delta=.2)
        with TemporaryDirectory() as tmp:
            other = Path(tmp)/row["file"]
            other.write_bytes(b"unrelated image")
            self.assertIsNone(wrist_check(other,self.mirror,camera,self.ref))

    def test_untagged_pnp_rejects_bad_observations(self):
        camera,_ = estimate_camera(self.mirror.model,self.ref,self.layout)
        size = np.array([.05,.05,.05])
        pose = transform([.36,-.03,-.065],Rotation.from_euler("z",.19))
        uv = camera.project(apply(pose,UNIT*size))
        result = cuboid_pose(camera,uv,size,-.09)
        self.assertIsNotNone(result)
        np.testing.assert_allclose(result.resting.T_base_object,pose,atol=1.e-6)
        self.assertIsNone(cuboid_pose(camera,uv[:5],size,-.09))
        self.assertIsNone(cuboid_pose(camera,uv,size,-.09,visible=[True]*5+[False]*2))
        self.assertIsNone(cuboid_pose(camera,uv,size,.1))
        uv[0] = np.nan
        self.assertIsNone(cuboid_pose(camera,uv,size,-.09))

    @unittest.skipUnless((DEFAULT/"frames.json").is_file(),"需要本地实拍样本")
    def test_real_recording_local_tracking_and_invalid_mount(self):
        engine = Tabletop(self.mirror.model)
        rgb,row = next(recording(DEFAULT))
        s = engine.update(rgb,0.)
        self.assertFalse(s["control_valid"])
        self.assertEqual(len(s["objects"]),2)
        self.assertEqual(set(s["edges"]),{"arm","camera"})
        s = engine.update(rgb,.13)
        self.assertTrue(all(o["scope"]=="local" for o in s["observations"].values()))
        with self.assertRaises(ValueError):
            engine.update(rgb,.13)
        bad = engine.update(np.roll(rgb,6,axis=1),.26)
        self.assertFalse(bad["fixed_reference"])
        self.assertFalse(bad["objects"])
        new = engine.update(rgb,.8)
        self.assertEqual([o["generation"] for o in new["objects"]],[2,2])
