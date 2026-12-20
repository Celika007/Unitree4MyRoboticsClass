"""Untagged, upright tabletop observations. No actuator path or control authorization."""
from dataclasses import dataclass
import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from .geometry import Fix, apply, pad, rect, transform
from .cube_view import VISIBLE, candidates, cube_vertices, measure_vertices
from .markers import Observation
from .rig import HERE, LAYOUT, REFERENCE, estimate_camera, find_edges, locate_mat, read, rms
from .tracking import Tracker, Visibility


# Three visible lower corners, then four top corners, in the annotated reference view.
UNIT = .5*np.array([[-1,1,-1],[1,1,-1],[-1,-1,-1],[-1,1,1],[1,1,1],[1,-1,1],[-1,-1,1]])
PATCHES = HERE/"lab_patches.npz"


@dataclass(frozen=True)
class Cuboid:
    camera_pose: np.ndarray
    raw_rms: float
    resting: Fix


def cuboid_pose(camera, pixels, size, z, *, visible=None, max_raw=3.5, max_supported=5.):
    """Use free 6D PnP when z is unknown. A support fit is only for legacy replay."""
    uv = np.asarray(pixels,np.float64)
    size = np.asarray(size,float)
    if (uv.shape!=(7,2) or size.shape!=(3,) or not np.isfinite(size).all()
            or min(size)<=0 or (z is not None and not np.isfinite(z))):
        return None
    xyz = UNIT*size
    if visible is not None:
        use = np.asarray(visible,bool)
        if use.shape!=(7,) or use.sum()<6:
            return None
        xyz,uv = xyz[use],uv[use]
    if (not np.isfinite(uv).all() or (uv<0).any() or (uv>=[camera.width,camera.height]).any()
            or len(np.unique(uv,axis=0))!=len(uv) or min(np.ptp(uv,axis=0))<12):
        return None
    try:
        ok,r,t = cv2.solvePnP(xyz,uv,camera.K,camera.dist,flags=cv2.SOLVEPNP_SQPNP)
        if not ok:
            return None
        r,t = cv2.solvePnPRefineLM(xyz,uv,camera.K,camera.dist,r,t)
        T = transform(t.ravel(),cv2.Rodrigues(r)[0])
        raw = camera.T_base_camera @ T
        raw_error = rms(camera.project(apply(raw,xyz))-uv)
        if (not np.isfinite(raw_error) or raw_error>max_raw or raw[2,2]<.94 or
                min(apply(T,xyz)[:,2])<=.02):
            return None
        if z is None:
            return Cuboid(T,raw_error,Fix(raw,raw_error,len(uv),7,False))
        height = z+size[2]/2
        if abs(raw[2,3]-height)>.045:
            return None
        def supported(p):
            return transform([p[0],p[1],height],Rotation.from_euler("z",p[2]))

        def residual(p):
            return (camera.project(apply(supported(p),xyz))-uv).ravel()

        init = [*raw[:2,3],np.arctan2(raw[1,0],raw[0,0])]
        fit = least_squares(residual,init,loss="soft_l1",f_scale=2,max_nfev=25)
        error = rms(fit.fun.reshape(-1,2))
        if not fit.success or not 0<=error<=max_supported:
            return None
        return Cuboid(T,raw_error,Fix(supported(fit.x),error,len(uv),7,False))
    except (cv2.error,ValueError,np.linalg.LinAlgError):
        return None


class TableTrack(Tracker):
    """Keep the less accurate natural landmarks separate from tagged simulation evidence."""
    def check_measurement(self, obs):
        wrong = obs.inconsistent or bool(obs.ids) or obs.template_id not in (None,self.instance_id)
        f = obs.fix
        return wrong,(not wrong and f is not None and obs.template_id==self.instance_id and
                      0<=f.rms_px<=5. and 6<=f.inliers<=f.total==7 and obs.source=="corners")


def _score(rgb, patch):
    return cv2.matchTemplate(rgb,patch,cv2.TM_CCOEFF_NORMED)


def _intensity(rgb):
    # Exact R+G+B projection without clipping or rounding to 8-bit grey.
    return cv2.transform(rgb.astype(np.float32),np.ones((1,3),np.float32))


def _possible_match(intensity,patch):
    """Reject impossible full-frame RGB matches with one channel at full resolution.

    After channel-wise centering, let f be the fraction of template energy in
    the intensity direction. For maximum intensity correlation s, Cauchy-Schwarz
    bounds the RGB score by sqrt(f * max(s,0)^2 + 1-f). Allow numerical margin
    below the .74 entry threshold. All surviving views still use RGB scoring.
    """
    centered = patch-patch.mean(axis=(0,1))
    energy = np.sum(centered**2)
    if not energy:
        return True
    fraction = np.sum(centered.sum(axis=2)**2)/(3*energy)
    if fraction<=1.-.73**2:
        return True
    peak = cv2.minMaxLoc(_score(intensity,_intensity(patch)))[1]
    return 1.-fraction+fraction*max(peak,0.)**2 >= .73**2


def _align(patch, image, points, window=13):
    """Resolve actual corner locations with forward/backward optical flow, in this crop only."""
    gray = lambda img:cv2.cvtColor(img,cv2.COLOR_RGB2GRAY)
    a,b = gray(patch),gray(image)
    pts = np.float32(points).reshape(-1,1,2)
    opts = dict(winSize=(window,window),maxLevel=1,minEigThreshold=.00001)
    new,ok,err = cv2.calcOpticalFlowPyrLK(a,b,pts,None,**opts)
    back,rev,_ = cv2.calcOpticalFlowPyrLK(b,a,new,None,**opts)
    visible = (ok & rev).ravel().astype(bool)
    visible &= np.isfinite(new).all(axis=(1,2)) & (err.ravel()<=22)
    visible &= np.linalg.norm(back-pts,axis=2).ravel()<=1.35
    visible &= np.linalg.norm(new-pts,axis=2).ravel()<=(window+1)/2
    uv = points.astype(float,copy=True)
    uv[visible] = new.reshape(-1,2)[visible]
    # One occluded or flexible corner should not invalidate the others.
    # Re-test only the failed patches under an exposure change.
    for i in np.flatnonzero(~visible):
        x,y = np.rint(points[i]).astype(int)
        left,top = max(0,x-6),max(0,y-6)
        local = patch[top:y+7,left:x+7]
        x0,y0 = max(0,left-4),max(0,top-4)
        scores = _score(image[y0:y+11,x0:x+11],local)
        py,px = np.indices(scores.shape)
        penalty = .008*((px+x0-left)**2+(py+y0-top)**2)
        _,_,_,pos = cv2.minMaxLoc(scores-penalty)
        peak = scores[pos[1],pos[0]]
        delta = np.array(pos)+[x0-left,y0-top]
        if peak>.72 and np.max(np.abs(delta))<=3:
            visible[i] = True
            uv[i] += delta
    return uv,visible


def _refine(entry, patch, crop, a, b, start, scale):
    """Refine within the local search ROI, including context only where available."""
    h,w = patch.shape[:2]
    context = entry.get("flow_context")
    if context is not None:
        border = (np.array(context.shape[1::-1])-np.rint([w,h]/scale))/2
        dx,dy = np.rint(border*scale).astype(int)
        if a>=dx and b>=dy and a+w+dx<=crop.shape[1] and b+h+dy<=crop.shape[0]:
            ref = cv2.resize(context,(w+2*dx,h+2*dy))
            current = crop[b-dy:b+h+dy,a-dx:a+w+dx]
            points,visible = _align(ref,current,start+[dx,dy],window=21)
            return points-[dx,dy],visible
    return _align(patch,crop[b:b+h,a:a+w],start)


class NaturalFeatures:
    """Small-viewpoint template proposals plus geometric checks. No class search in tracking."""
    def __init__(self,camera,reference,patches):
        self.camera = camera
        self.ref = reference
        self.patches = patches
        self.current = {}
        self.guides = {}
        self.extra_views = {}
        self.checks = []

    def begin_frame(self,tracks,previous_stamp,stamp):
        """Only a measurement accepted on the immediately preceding frame can seed LK."""
        self.guides = {}
        if 0 < stamp-previous_stamp <= .35:
            for key,info in self.current.items():
                track = tracks[key]
                if (info.get("corner_status")=="six_vertices" and track.state is not None
                        and track.state.visibility==Visibility.HIGH
                        and track.strong_stamp==previous_stamp and track.flow.prev is not None):
                    self.guides[key] = (track.flow.prev,info["uv"])
        self.current = {}

    def fixed(self,rgb):
        # A displaced camera must not silently inherit a cached base transform.
        checks = []
        self.checks = []
        for i,(x,y,u,v) in enumerate(self.ref["fixture_rois"]):
            roi = rgb[y-8:v+8,x-8:u+8]
            _,score,_,pos = cv2.minMaxLoc(_score(roi,self.patches[f"fixed{i}"]))
            shift = np.array(pos)-8
            checks.append(score>.80 and np.linalg.norm(shift)<=2.)
            self.checks.append(dict(score=score,shift_px=shift.tolist(),accepted=bool(checks[-1])))
        return sum(checks)>=2

    def observe(self,rgb,code,size,window=None,*,prior=None,support_z=None,resting=False):
        if resting != (support_z is not None):
            raise ValueError("支撑平面参数不一致")
        if self.ref["objects"][code]["candidate"]!="yellow_cube":
            return self._template(rgb,code,size,window,support_z)
        if resting:
            obs = self._template(rgb,code,size,window,support_z)
            if obs.fix is not None or obs.inconsistent:
                return obs
        else:
            # The old template includes the surroundings at a previous pose.
            # Its location and the colour of the surface do not constrain PnP.
            self.current[code] = dict(scope="registration" if window is None else "local")
            obs = Observation(search_roi=window)
        # A different yaw or background can defeat the texture match. Use
        # independent observed 2D corners with the same PnP and residual tests.
        log = self.current[code]
        guide = self.guides.get(code) if window is not None and not resting else None
        outlines = list(candidates(rgb,window,separate=not resting))
        wide = False
        if not outlines and guide is not None:
            # The normal ROI can cut off a fast-moving cube at its border.
            # One local retry is allowed only with bidirectional flow support.
            extra = .35*max(np.ptp(guide[1][VISIBLE],axis=0))
            larger = self.camera.clip(pad(window,extra))
            if larger is not None:
                outlines = list(candidates(rgb,larger,separate=True))
                wide = True
                window = larger
        if len(outlines)!=1:
            log["corner_status"] = "ambiguous" if outlines else "no_outline"
            return obs
        hull = outlines[0][1]
        if resting:
            match = cube_vertices(hull)
            if match is None:
                log["corner_status"] = "insufficient_vertices"
                return obs
            uv,visible = match
        else:
            uv,source = measure_vertices(rgb,hull,guide,wide=wide)
            if uv is None:
                log["corner_status"] = source
                return obs
            visible = VISIBLE.copy()
            log["edge_source"] = source
        pose = cuboid_pose(self.camera,uv,size,support_z,visible=visible)
        if pose is None:
            log["corner_status"] = "pose_rejected"
            return obs
        log.update(uv=uv,visible=visible,corner_status="six_vertices",T_camera_object=pose.camera_pose,
                   rms_pnp_px=pose.raw_rms)
        if resting:
            log["rms_supported_px"] = pose.resting.rms_px
        return Observation(fix=pose.resting,roi=rect(uv[visible]),template_id=code,
                           points=int(visible.sum()),search_roi=window,source="corners")

    def _template(self,rgb,code,size,window,support_z):
        views = [(self.ref["objects"][code],self.patches[code]),*self.extra_views.get(code,())]
        x,y,u,v = [0,0,self.camera.width,self.camera.height] if window is None else np.rint(window).astype(int)
        crop = rgb[y:v,x:u]
        self.current[code] = log = dict(scope="registration" if window is None else "local")
        # A missing parcel otherwise blocks the camera for six large colour
        # correlations on each registration retry. Never prune the local ROI.
        intensity = _intensity(crop) if window is None and support_z is None else None
        best = None
        alternatives = []
        for entry,template in views:
            for scale in (1.,.87,1.14):
                patch = template if scale==1. else cv2.resize(template,None,fx=scale,fy=scale)
                h,w = patch.shape[:2]
                if h>v-y or w>u-x:
                    continue
                if intensity is not None and not _possible_match(intensity,patch):
                    continue
                scores = _score(crop,patch)
                _,peak,_,loc = cv2.minMaxLoc(scores)
                alternatives.append((peak,np.array(loc)+[w/2,h/2]))
                if best is None or peak>best[0]:
                    best = peak,loc,patch,scores,entry,template
        if best is None:
            return Observation(search_roi=window)
        peak,(a,b),patch,scores,entry,template = best
        h,w = patch.shape[:2]
        log["correlation"] = peak
        log["view"] = entry.get("view","original")
        scores[max(0,b-h//2):b+h//2+1,max(0,a-w//2):a+w//2+1] = -1.
        ambiguous = any(score>max(.78,peak-.1) and np.linalg.norm(center-[a+w/2,b+h/2])>min(h,w)/2
                        for score,center in alternatives)
        if ambiguous or (scores.max()>.78 and scores.max()>peak-.1):
            log["ambiguous"] = True
            return Observation(search_roi=window,inconsistent=True)
        if peak<.74:
            return Observation(search_roi=window)
        offset = np.array([x+a,y+b])
        s = np.array([w,h])/np.array(template.shape[1::-1])
        centers = np.asarray(entry["uv"])-entry["bbox"][:2]
        start = (centers+.5)*s-.5
        weak = Observation(roi=rect(start+offset),search_roi=window,source="local_template")
        if peak<.80:
            return weak
        points,visible = _refine(entry,patch,crop,a,b,start,s)
        if "rigid" in entry:
            visible &= np.asarray(entry["rigid"],bool)
        uv = points+offset
        pose = cuboid_pose(self.camera,uv,size,support_z,visible=visible)
        log.update(uv=uv,visible=visible)
        if pose is None:
            return weak
        log.update(T_camera_object=pose.camera_pose,rms_pnp_px=pose.raw_rms)
        if support_z is not None:
            log["rms_supported_px"] = pose.resting.rms_px
        return Observation(fix=pose.resting,roi=rect(uv),template_id=code,
                           points=int(visible.sum()),search_roi=window,source="corners")


class Tabletop:
    """Read-only state for the two annotated objects. Qwen confirmation is kept separately."""
    def __init__(self,model,layout=LAYOUT,*,reference=REFERENCE,patches=PATCHES,intrinsics=None,
                 align_fixture=False,grid_only=False):
        self.layout = read(layout)
        self.ref = read(reference)
        self.grid_only = grid_only
        self.camera,self.rig = estimate_camera(model,self.ref,self.layout,
                                             read(intrinsics) if intrinsics is not None else None,
                                             fixed_only=grid_only)
        with np.load(patches,allow_pickle=False) as archive:
            self.sensor = NaturalFeatures(self.camera,self.ref,dict(archive))
        self.alignment = None
        if align_fixture or grid_only:
            from .fixture import FixtureAlignment, parcel_view
            self.alignment = FixtureAlignment(self.camera,self.ref,self.rig,partial_view=grid_only)
            self.sensor.extra_views["I2"] = [parcel_view()]
        self.floor = None if grid_only else self.layout["operation_surface_z_m"]
        self.tracks = {}
        self.retry = {}
        for key,entry in self.ref["objects"].items():
            size = self.layout["object_sizes_m"][entry["candidate"]]
            self.tracks[key] = TableTrack(self.camera,key,key,size)
            self.retry[key] = -np.inf
        self.mat = None
        self.stamp = -np.inf

    def update(self,rgb,stamp):
        if (rgb.shape!=(self.camera.height,self.camera.width,3) or rgb.dtype!=np.uint8
                or not np.isfinite(stamp) or stamp<=self.stamp):
            raise ValueError("OpenMV 图像规格或时间戳异常")
        self.sensor.begin_frame(self.tracks,self.stamp,stamp)
        self.stamp = stamp
        raw_valid = valid = False if self.grid_only else self.sensor.fixed(rgb)
        evidence = None
        if self.alignment is not None:
            aligned,evidence = self.alignment.estimate(rgb,stamp)
            valid = aligned is not None
            self.camera = self.sensor.camera = aligned or self.alignment.base
            for track in self.tracks.values():
                track.camera = self.camera
        self.mat = None
        edges = find_edges(rgb) if valid and not self.grid_only else {}
        if len(edges)==2:
            try:
                self.mat = locate_mat(self.camera,edges,self.layout)
            except ValueError:
                pass
        objects = []
        states = {}
        for key,t in self.tracks.items():
            active = t.state is not None and t.state.visibility!=Visibility.LOST
            if not valid:
                # A short acquisition gap can restart the fixture's three-frame
                # check. Keep only the local search window. Publish no object
                # until both the reference and the measured vertices return.
                retry_local = (self.grid_only and active and
                               (evidence or {}).get("reason")=="waiting_for_stable_landmarks"
                               and stamp-t.strong_stamp<=t.free_timeout)
                if active and not retry_local:
                    t._lose(stamp,"camera_reference_invalid")
                states[key] = dict(visibility="severe" if retry_local else "lost",
                                   alarm="camera_reference_invalid")
                continue
            if active:
                state,obs = t.observe(self.sensor,rgb,stamp,resting=not self.grid_only,support_z=self.floor)
                if state.visibility==Visibility.LOST:
                    self.retry[key] = stamp+.35
            elif stamp>=self.retry[key]:
                self.retry[key] = stamp+.6
                obs = self.sensor.observe(rgb,key,t.size,resting=not self.grid_only,support_z=self.floor)
                if obs.fix is not None:
                    t.register(stamp,obs,semantic_id=key,rgb=rgb)
            state = t.state
            if state is None:
                states[key] = dict(visibility="lost",alarm="await_registration")
                continue
            states[key] = state.record()
            if state.visibility==Visibility.LOST or state.roi is None:
                continue
            T = state.T_base_object
            seen = state.rms_px is not None and state.visibility==Visibility.HIGH
            obj = dict(id=key,generation=state.generation,candidate=self.ref["objects"][key]["candidate"],
                       center_m=T[:3,3].tolist(),size_m=t.size.tolist(),bbox_xyxy=state.roi.tolist(),
                       yaw_deg=float(np.rad2deg(np.arctan2(T[1,0],T[0,0]))),
                       visibility=state.visibility.value,held=not seen,measured=seen,
                       semantic_confirmed=False,is_grasped=None,control_valid=False)
            if self.mat is not None and seen:
                obj["edge_mm"] = self.mat.offsets_mm(obj["center_m"])
            objects.append(obj)
        return dict(timestamp=stamp,frame="z1_base",source="grid_base_pnp" if self.grid_only else "untagged_resting_estimate",
                    raw_reference=raw_valid,fixture_checks=self.sensor.checks,alignment=evidence,
                    fixed_reference=valid,edges=edges,mat_skew_deg=self.mat.skew_deg if self.mat else None,
                    objects=objects,states=states,observations=self.sensor.current,
                    calibrated=False,control_valid=False)
