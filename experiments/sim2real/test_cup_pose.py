import unittest

from cup_twin import pose, cv2, np, silhouette, display, build, mj, Rotation

K=np.array([[650.,0,320],[0,650.,240],[0,0,1.]])
D=np.zeros(5)


class TestCup(unittest.TestCase):
    def test_rendered_faces(self):
        dictionary=cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
        draw = getattr(cv2.aruco,"generateImageMarker",None) or cv2.aruco.drawMarker
        for i in pose.FACES:
            for roll in (0,55,110):
                camera_marker=pose.transform(Rotation.from_euler('xyz',[150,12,roll],degrees=True).as_matrix(),(.01,-.015,.32))
                expected=camera_marker@np.linalg.inv(pose.FACES[i])
                uv=cv2.projectPoints(pose.square(.035),cv2.Rodrigues(camera_marker[:3,:3])[0],camera_marker[:3,3],K,D)[0].reshape(4,2)
                marker=draw(dictionary,i,180)
                H=cv2.getPerspectiveTransform(np.float32([[0,0],[179,0],[179,179],[0,179]]),uv.astype(np.float32))
                gray=cv2.warpPerspective(marker,H,(640,480),borderValue=255)
                corners=pose.observe(cv2.cvtColor(gray,cv2.COLOR_GRAY2BGR))
                actual=pose.estimate(corners,K,D)
                self.assertIsNotNone(actual,(i,roll))
                self.assertLess(np.linalg.norm(actual[:3,3]-expected[:3,3]),.008)
                self.assertLess(pose.rotation_gap(actual,expected),.12)

    def test_combined_faces_and_controls(self):
        T=pose.transform(Rotation.from_euler('xyz',[135,15,50],degrees=True).as_matrix(),(.01,0,.5))
        obs={}
        for i in (1,3):
            M=T@pose.FACES[i]
            obs[i]=cv2.projectPoints(pose.square(.035),cv2.Rodrigues(M[:3,:3])[0],M[:3,3],K,D)[0].reshape(4,2)
        np.testing.assert_allclose(pose.estimate(obs,K,D),T,atol=1e-6)
        m=build(cup=True); d=mj.MjData(m);d.ctrl[:]=[.2,1,-1,0,.2,.1,-.3]
        for t in (T,None):
            display(m,d,t)
            np.testing.assert_allclose(d.qpos,d.ctrl)
            self.assertEqual(bool(m.geom('thermos_shell').rgba[3]),t is not None)

    def test_colour_and_outlier(self):
        for angle in (0,30,60,90):
            frame=np.zeros((480,640,3),np.uint8)
            cv2.fillConvexPoly(frame,cv2.boxPoints(((320,240),(60,140),angle)).astype('int32'),(50,130,75))
            self.assertIsNotNone(silhouette(frame,K,None))
        track=pose.StablePose()
        T=pose.transform(t=(0,0,.4))
        for n in range(3):
            result=track.update(T,1+n*.03)
        self.assertIsNotNone(result)
        self.assertIsNone(track.update(pose.transform(t=(.3,0,.5)),1.1))
        self.assertIsNone(track.update(None,1.2))
