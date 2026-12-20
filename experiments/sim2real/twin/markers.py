"""Multi-face fiducials and a cropped RGB frontend. No model or simulator state is read."""
from dataclasses import dataclass
from functools import lru_cache

import cv2
import numpy as np

from .geometry import apply, difference, solve_pose


# outward face normal, image-right, image-down, in object coordinates.
FACES = np.array([
    [[-1,0,0],[0,-1,0],[0,0,-1]], [[0,1,0],[-1,0,0],[0,0,-1]],
    [[1,0,0],[0,1,0],[0,0,-1]], [[0,-1,0],[1,0,0],[0,0,-1]],
    [[0,0,1],[1,0,0],[0,-1,0]],
],dtype=float)
PANEL_GAP = .00024


@dataclass(frozen=True)
class Panel:
    id: int
    dimensions: tuple
    face: int

    @property
    def cell(self):
        return float(min(np.abs(FACES[self.face,1:]) @ self.dimensions)*.119)

    def local(self, col, row, extra=0.):
        n, right, down = FACES[self.face]
        center = n*np.array(self.dimensions)*.5 + n*(PANEL_GAP+extra)
        return center + self.cell * (right*col + down*row)

    @property
    def vertices(self):
        return np.array([self.local(u,v) for u,v in ((-3,-3),(3,-3),(3,3),(-3,3))])


def dictionary():
    if not hasattr(cv2,"aruco") or not hasattr(cv2.aruco,"ArucoDetector"):
        raise RuntimeError("离线孪生需要 OpenCV contrib，使用项目根目录的 ./qwen_twin.sh")
    return cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)


def panels(code, size):
    return [Panel(code*5+i,tuple(size),i) for i in range(len(FACES))]


@dataclass(frozen=True)
class Observation:
    fix: object = None
    roi: object = None
    ids: tuple = ()
    points: int = 0
    inconsistent: bool = False
    search_roi: object = None
    source: str = "missing"
    template_id: object = None


@lru_cache(maxsize=50)
def interior(marker):
    """Known marker model in a fronto-parallel 8 by 8 patch including the quiet zone."""
    pattern = np.full((128,128),255,np.uint8)
    pattern[16:112,16:112] = cv2.aruco.generateImageMarker(dictionary(),marker,96)
    mask = np.zeros_like(pattern)
    mask[26:102,26:102] = 255
    points = cv2.goodFeaturesToTrack(pattern,24,.03,9,mask=mask,blockSize=5)
    if points is None:
        return pattern,None
    points = cv2.cornerSubPix(pattern,points,(4,4),(-1,-1),(3,15,.02))
    return cv2.GaussianBlur(pattern,(9,9),1.8),points


def local_corners(gray,uv,panel):
    """Match real interior features when fingers cover part of the outer border.

    The prior only rectifies the search patch. Require an exact ID in the observed
    bit cells and forward/backward flow matches before computing correspondences.
    """
    dst = np.float32([[0,0],[96,0],[96,96],[0,96]])+15.5
    H = cv2.getPerspectiveTransform(np.float32(uv),dst)
    warped = cv2.warpPerspective(gray,H,(128,128))
    cells = warped.reshape(8,16,8,16).transpose(0,2,1,3)[:,:,5:11,5:11].mean(axis=(2,3))
    bits = cells[2:6,2:6]
    if np.min(np.abs(bits-128))<18:
        return None
    ok,marker,turn = dictionary().identify(np.uint8(bits>128),0.)
    if not ok or marker!=panel.id or turn!=0:
        return None
    template,pts = interior(panel.id)
    if pts is None or len(pts)<6:
        return None
    opts = dict(winSize=(15,15),maxLevel=1)
    xy,good,err = cv2.calcOpticalFlowPyrLK(template,warped,pts,None,**opts)
    back,rev,_ = cv2.calcOpticalFlowPyrLK(warped,template,xy,None,**opts)
    use = ((good.ravel()>0)&(rev.ravel()>0)&(err.ravel()<30)
           &(np.linalg.norm((xy-pts)[:,0],axis=1)<7)
           &(np.linalg.norm((back-pts)[:,0],axis=1)<1.2))
    if use.sum()<6 or cv2.contourArea(cv2.convexHull(pts[use]))<950:
        return None
    coords = (pts[use,0]-63.5)/16.
    xyz = np.array([panel.local(*q) for q in coords])
    pixels = cv2.perspectiveTransform(xy[use],np.linalg.inv(H))[:,0]
    return xyz,pixels


class RgbFrontend:
    """Detect markers inside the supplied ROI only. Different marker families never get merged."""
    def __init__(self, camera):
        self.camera = camera
        params = cv2.aruco.DetectorParameters() if hasattr(cv2,'aruco') else None
        codebook = dictionary()
        params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        params.cornerRefinementWinSize = 3
        params.minMarkerPerimeterRate = .017
        params.adaptiveThreshWinSizeMin = 3
        params.adaptiveThreshWinSizeMax = 31
        params.minDistanceToBorder = 2
        self.detector = cv2.aruco.ArucoDetector(codebook,params)
        self.full_scans = self.local_scans = 0
        self.scale_retries = self.scale_recoveries = 0
        self.interior_recoveries = 0

    def detect(self, rgb, roi=None, *, registration=False):
        h,w = rgb.shape[:2]
        if (w,h) != (self.camera.width,self.camera.height) or rgb.ndim != 3 or rgb.shape[2] != 3:
            raise ValueError("图像尺寸或格式与标定不一致")
        if registration:
            self.full_scans += 1
            region = np.array([0,0,w,h])
        else:
            self.local_scans += 1
            if roi is None:
                return {},None
            region = self.camera.clip(roi)
            if region is None:
                return {},None
        x,y = np.floor(region[:2]).astype(int)
        u,v = np.ceil(region[2:]).astype(int)
        if min(v-y,u-x)<12:
            return {},region
        gray = cv2.cvtColor(rgb[y:v,x:u],cv2.COLOR_RGB2GRAY)
        # Upsampling helps the marker decoder at VGA. Correct for pixel centres.
        factor = 2 if w < 960 else 1
        scaled = cv2.resize(gray,None,fx=factor,fy=factor,interpolation=cv2.INTER_CUBIC) if factor>1 else gray
        pts,ids,_ = self.detector.detectMarkers(scaled)
        if not registration and ids is None and factor>1:
            # A partially visible edge can be lost to interpolation. Retry the
            # same crop at sensor resolution, preserving all ID and PnP checks.
            self.scale_retries += 1
            factor = 1
            pts,ids,_ = self.detector.detectMarkers(gray)
            self.scale_recoveries += int(ids is not None)
        hits = {}
        if ids is not None:
            for marker,p in zip(ids.ravel(),pts):
                xy = (p.reshape(4,2)+.5)/factor-.5 + [x,y]
                hits.setdefault(int(marker),[]).append(xy)
        return hits,region

    def observe(self, rgb, code, size, search_roi=None, *, prior=None, registration=False,
                support_z=None, detections=None, resting=False):
        if detections is not None and not registration:
            raise ValueError("仅注册阶段允许重用全图检测")
        hits,window = detections if detections is not None else self.detect(rgb,search_roi,registration=registration)
        obs = self.from_detections(hits,window,code,size,prior=prior,support_z=support_z,resting=resting)
        if registration or prior is None or window is None or obs.inconsistent:
            return obs
        if obs.fix is not None:
            distance,turn = difference(obs.fix.T_base_object,prior)
            if not obs.fix.planar or (distance<.028 and turn<.4):
                return obs
        # Independent, local image check. Never use the fallback for initial registration.
        x,y,u,v = np.rint(window).astype(int)
        if u-x<16 or v-y<16:
            return obs
        gray = cv2.cvtColor(rgb[y:v,x:u],cv2.COLOR_RGB2GRAY)
        for panel in panels(code,size):
            if obs.ids and panel.id not in obs.ids:
                continue
            vertices = apply(prior,panel.vertices)
            direction = self.camera.T_base_camera[:3,3]-vertices.mean(axis=0)
            normal = prior[:3,:3] @ FACES[panel.face,0]
            if normal@direction < .48*np.linalg.norm(direction):
                continue
            uv = self.camera.project(vertices)-[x,y]
            if ((uv<0).any() or (uv>=[u-x,v-y]).any() or
                    cv2.contourArea(np.float32(uv))<120):
                continue
            matches = local_corners(gray,uv,panel)
            if matches is None:
                continue
            xyz,pixels = matches
            pixels = pixels+[x,y]
            fix = solve_pose(self.camera,xyz,pixels,prior,max_rms=.95,
                             support_z=support_z,size=size,resting=resting)
            if fix is None:
                continue
            offset = pixels-self.camera.project(apply(prior,xyz))
            delta = np.median(offset,axis=0)
            if np.max(np.linalg.norm(offset-delta,axis=1))>1.8:
                continue
            self.interior_recoveries += 1
            roi = self.camera.roi(prior,size)
            if roi is not None:
                return Observation(fix,self.camera.clip(roi+np.tile(delta,2)),(panel.id,),
                                   len(xyz),False,window,"interior_pnp")
        return obs

    def from_detections(self, hits, window, code, size, *, prior=None, support_z=None, resting=False):
        current = [p for p in panels(code,size) if p.id in hits]
        ids = tuple(p.id for p in current)
        if not current:
            return Observation(inconsistent=bool(hits),search_roi=window)
        if any(len(hits[p.id]) != 1 for p in current):
            return Observation(ids=ids,inconsistent=True,search_roi=window,source="duplicate_id")
        pixels = np.vstack([hits[p.id][0] for p in current])
        xyz = np.vstack([p.vertices for p in current])
        fix = solve_pose(self.camera,xyz,pixels,prior,support_z=support_z,size=size,resting=resting)
        if fix is not None:
            # The marker faces must point toward the observing camera.
            eye = self.camera.T_base_camera[:3,3]
            for panel in current:
                normal = fix.T_base_object[:3,:3] @ FACES[panel.face,0]
                if normal @ (eye - apply(fix.T_base_object,panel.vertices.mean(0))) <= 0:
                    fix = None
                    break
        # Estimate the observed silhouette by shifting the prior with measured
        # panel-centre residuals. Never derive this check from the new PnP result alone.
        observed = None
        if prior is not None:
            footprint = self.camera.roi(prior,size)
            if footprint is not None:
                offsets = pixels-self.camera.project(apply(prior,xyz))
                delta = np.median(offsets,axis=0)
                if np.median(np.linalg.norm(offsets-delta,axis=1)) < 5:
                    observed = self.camera.clip(footprint + np.tile(delta,2))
        if observed is None and fix is not None:
            observed = self.camera.roi(fix.T_base_object,size)
        return Observation(fix,observed,ids,len(pixels),False,window,
                           "pnp" if fix is not None else "panel_only")
