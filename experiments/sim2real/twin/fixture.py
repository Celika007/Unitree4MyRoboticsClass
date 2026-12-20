"""Mounting plate registration and optical table PnP for preview. No hand-eye calibration."""
from dataclasses import replace
import hashlib

import cv2
import numpy as np

from .geometry import apply, difference, invert, transform
from .rig import HERE, grid_points, rms


LOGS = HERE.parent/"logs/explicit"
# Only the fixed mounting plate locates the search region. No moving joints.
WINDOWS = ((451,349,604,391),(451,360,498,387),(536,348,608,388))


def reference_photo(path, digest):
    raw = (LOGS/path).read_bytes()
    if hashlib.sha256(raw).hexdigest()!=digest:
        raise ValueError("参考帧内容已更改，请重新核对像素标注")
    return cv2.imdecode(np.frombuffer(raw,np.uint8),cv2.IMREAD_COLOR)[:,:,::-1].copy()


def parcel_view():
    """The back flap is a real image feature but not a rigid top corner."""
    rgb = reference_photo("live-20261218/first/0000.png",
        "fc96f23236fb375de67c93916cc2e53072ffee5168151659cf01cbd2eac98c8d")
    entry = dict(bbox=[96,348,208,430],view="label_side",
        uv=[[150,425.4],[100,400.6],[205,411.1],[149.2,389.6],[100,365.5],[125,352.5],[205.3,376]],
        rigid=[True,True,True,True,True,False,True])
    x,y,u,v = entry["bbox"]
    # Keep neighbours for LK at the edge of the parcel. Background pixels
    # must not take part in scoring a candidate after it has moved.
    border = 14
    entry["flow_context"] = rgb[y-border:v+border,x-border:u+border].copy()
    return entry,rgb[y:v,x:u].copy()


def contrast(rgb):
    gray = cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY).astype(np.float32)
    return gray-cv2.GaussianBlur(gray,(0,0),2.8)


class FixtureAlignment:
    def __init__(self, camera, ref, rig, *, partial_view=False):
        self.base = camera
        rgb = reference_photo("live-20261217/measured/0000.png",ref["wrist_check"]["sha256"])
        self.parts = [rgb[y:v,x:u].copy() for x,y,u,v in WINDOWS]
        xyz,self.uv = grid_points(ref)
        self.xyz = apply(rig["T_base_grid"],xyz)
        self.base_points = np.asarray(ref["base_mm"][:2])*.001
        self.projected = camera.project(self.xyz)
        self.templates = {}
        image = contrast(rgb)
        for i,(x,y) in enumerate(np.rint(self.uv).astype(int)):
            patch = image[y-3:y+4,x-5:x+6]
            if patch.shape==(7,11):
                self.templates[i] = (x,y,patch.copy())
        self.candidate = None
        self.last = None
        self.count = 0
        self.partial_view = partial_view
        self.anchor_time = -np.inf
        self.anchor_shift = None

    def holes(self, rgb, dx, dy):
        """Match individual hole rims around the unique base plate, skipping occlusions."""
        gray = contrast(rgb)
        ids,locations = [],[]
        for i,(x,y,patch) in self.templates.items():
            u,v = x+dx,y+dy
            if u<10 or v<7 or v+8>gray.shape[0] or u+11>gray.shape[1]:
                continue
            region = gray[v-7:v+8,u-10:u+11]
            scores = cv2.matchTemplate(region,patch,cv2.TM_CCOEFF_NORMED)
            _,value,_,(a,b) = cv2.minMaxLoc(scores)
            if (value<.80 or abs(a-5)>=5 or abs(b-4)>=4
                    or np.std(region[b:b+7,a:a+11])<.50*np.std(patch)):
                continue
            ids.append(i)
            locations.append(self.uv[i]+[dx+a-5,dy+b-4])
        return ids,np.array(locations)

    def fit(self, ids, uv, shift, evidence):
        # Transfer measured displacements, compensating the fixed annotation
        # residual of each hole so a partially masked grid cannot redefine zero.
        pts = self.xyz[ids]
        if len(ids)<6 or np.linalg.matrix_rank(pts-pts.mean(axis=0))<2:
            raise ValueError("insufficient_holes")
        base = self.base
        previous = invert(base.T_base_camera)
        target = self.projected[ids]+(uv-self.uv[ids])
        ok,rv,t = cv2.solvePnP(pts,target,base.K,base.dist,
            cv2.Rodrigues(previous[:3,:3])[0],previous[:3,3].copy(),True,
            flags=cv2.SOLVEPNP_ITERATIVE)
        if not ok:
            raise ValueError("pnp_failed")
        T = invert(transform(t.ravel(),cv2.Rodrigues(rv)[0]))
        camera = replace(base,T_base_camera=T,source="mount_and_hole_pnp")
        pos,angle = difference(T,base.T_base_camera)
        raw = rms(camera.project(pts)-uv)
        residual = rms(camera.project(pts)-target)
        mount = camera.project(self.base_points)-base.project(self.base_points)
        disagreement = rms(mount-shift)
        evidence.update(grid_rms_px=raw,relative_rms_px=residual,
                        base_disagreement_px=disagreement,translation_m=pos,angle_deg=np.rad2deg(angle))
        if (raw>2.5 or residual>1.25 or disagreement>3. or pos>.05 or
                angle>np.deg2rad(10.) or T[2,3]<=0.):
            raise ValueError("base_grid_disagreement")
        return camera

    def estimate(self, rgb, stamp):
        scores,shifts = [],[]
        for i,((x,y,u,v),part) in enumerate(zip(WINDOWS,self.parts)):
            dx,dy = (0,0) if not i else shifts[0]
            span = 64 if not i else 7
            left,top = max(0,x+dx-span),max(0,y+dy-span)
            search = rgb[top:v+dy+span,left:u+dx+span]
            if any(s<p for s,p in zip(search.shape,part.shape)):
                # If a secondary plate crop falls outside the image, withhold the fit.
                scores.append(0.)
                shifts.append([dx,dy])
                continue
            _,score,_,(a,b) = cv2.minMaxLoc(cv2.matchTemplate(search,part,cv2.TM_CCOEFF_NORMED))
            scores.append(score)
            shifts.append([a+left-x,b+top-y])
        shift = np.median(shifts,axis=0).astype(int)
        evidence = dict(method="mount_and_hole_pnp",shift_px=shift.tolist(),matches_px=shifts,
                        scores=scores,control_valid=False,accepted=False,hole_ids=[])
        try:
            partial = min(scores)<.82 or max(np.linalg.norm(shifts-shift,axis=1))>3
            if partial:
                if not self.partial_view:
                    raise ValueError("inconsistent_mount")
                # Only the fixed mounting plate can seed an absolute grid index.
                # The periodic hole pattern alone cannot determine which hole is 0.
                strong = np.asarray(shifts)[np.asarray(scores)>=.90]
                if len(strong):
                    shift = np.rint(np.median(strong,axis=0)).astype(int)
                    if np.max(np.linalg.norm(strong-shift,axis=1))>2:
                        raise ValueError("inconsistent_mount")
                elif self.anchor_shift is not None and 0<stamp-self.anchor_time<.8:
                    # Use the last complete match as a search origin, never its pose.
                    shift = self.anchor_shift
                else:
                    raise ValueError("inconsistent_mount")
                evidence.update(shift_px=shift.tolist(),partial_mount=True)
            ids,locations = self.holes(rgb,*shift)
            evidence.update(hole_ids=ids,holes_uv=locations.tolist())
            if partial and (len(ids)<10 or np.ptp(self.uv[ids],axis=0).min()<35):
                raise ValueError("insufficient_holes")
            aligned = self.fit(ids,locations,shift,evidence)
            if partial and (evidence["grid_rms_px"]>1.75 or evidence["relative_rms_px"]>.9):
                raise ValueError("partial_grid_disagreement")
        except (ValueError,cv2.error) as exc:
            self.candidate = None
            self.count = 0
            evidence["reason"] = str(exc)
            return None,evidence
        if (self.candidate is None or np.linalg.norm(self.candidate-shift)>2. or
                not 0.<stamp-self.last<.45):
            self.candidate = shift
            self.count = 0
            self.since = stamp
        self.last = stamp
        self.count += 1
        if self.count<3 or stamp-self.since<.15:
            evidence["reason"] = "waiting_for_stable_landmarks"
            return None,evidence
        if not partial:
            self.anchor_time,self.anchor_shift = stamp,shift.copy()
        # Keep this separate from the full-mount reference used by the arm.
        evidence.update(accepted=True,reason="partial_mount_pnp" if partial else "optical_table_pnp",
                        T_base_camera=aligned.T_base_camera.tolist())
        return aligned,evidence
