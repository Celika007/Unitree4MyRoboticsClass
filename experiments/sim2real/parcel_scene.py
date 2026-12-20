"""Observe a parcel and cube. Live observations use the optical grid and fixed Z1 base."""
import json
from pathlib import Path

import cv2
import numpy as np
from collections import deque

if __package__:
    from .lab_layout import board_corners
else:
    from lab_layout import board_corners


class Board:
    """Plane homography plus a level-camera height constraint."""
    def __init__(self, layout):
        cfg = json.loads(Path(layout).read_text(encoding="utf-8"))
        self.sizes = cfg["object_sizes_m"]
        self.width, self.height = cfg["camera_resolution"]
        self.pixels = np.float32(cfg["board_pixels"])
        self.xy = board_corners(cfg)
        self.floor = cfg["operation_surface_z_m"]
        self.camera = np.array(cfg["camera_position_m"])
        self.H = cv2.getPerspectiveTransform(self.xy, self.pixels)
        self.inverse = np.linalg.inv(self.H)
        angles = np.arange(32)*np.pi/16
        self.normals = np.stack([np.cos(angles), np.sin(angles)], axis=0)

    def project(self, params):
        x, y, yaw, length, width, height = params
        c, s = np.cos(yaw), np.sin(yaw)
        base = np.array([[-1,-1],[1,-1],[1,1],[-1,1]])*[length/2, width/2]
        base = base @ np.array([[c,s],[-s,c]]) + [x,y]
        bottom = cv2.perspectiveTransform(base[None], self.H)[0]
        # For a level pinhole camera vertical lines remain vertical. Estimate
        # height from the ratio of face height to distance below the horizon.
        top = bottom.copy()
        top[:,1] -= (bottom[:,1]-self.height/2)*height/(self.camera[2]-self.floor)
        return np.vstack([bottom, top])

    def fit(self, hull, kind, prior_yaw):
        """Compare silhouettes across yaw angles, anchored on the board contact edge."""
        size = self.sizes[kind]
        period = np.pi/2 if kind == "yellow_cube" else np.pi
        angles = np.arange(0, period, np.deg2rad(3))
        c, s = np.cos(angles), np.sin(angles)
        rotations = np.stack([c,s,-s,c],axis=1).reshape(-1,2,2)
        corners = np.array([[-1,-1],[1,-1],[1,1],[-1,1]])*np.array(size[:2])/2
        offsets = corners @ rotations
        lo, hi = hull.min(axis=0), hull.max(axis=0)
        anchor = np.array([(lo[0]+hi[0])/2,hi[1]])
        center = cv2.perspectiveTransform(anchor.reshape(1,1,2),self.inverse)[0]
        # Align the frontmost corner with the observed bottom, not the lid.
        for _ in range(3):
            base = center[:,None,:]+offsets
            bottom = cv2.perspectiveTransform(base,self.H)
            left, right = bottom[:,:,0].min(1), bottom[:,:,0].max(1)
            shift = np.stack([(left+right)/2,bottom[:,:,1].max(1)],axis=1)-anchor
            uv = cv2.perspectiveTransform(center[None],self.H)[0]-shift
            center = cv2.perspectiveTransform(uv[None],self.inverse)[0]
        top = bottom.copy()
        top[:,:,1] -= (bottom[:,:,1]-self.height/2)*size[2]/(self.camera[2]-self.floor)
        projected = np.concatenate([bottom,top],axis=1)
        # Score normalised contour shape separately from absolute scale. Approximate
        # calibration can bias pixel size, but must never resize a measured object.
        extent = np.ptp(projected,axis=1)
        ratios = extent/(hi-lo)
        normalised = (projected-projected.min(axis=1)[:,None,:])/ratios[:,None,:]+lo
        err = (normalised @ self.normals).max(axis=1)-(hull @ self.normals).max(axis=0)
        loss = (err**2).mean(axis=1)+12*np.sum(np.log(ratios)**2,axis=1)
        if prior_yaw is not None:
            delta = (angles-prior_yaw+period/2)%period-period/2
            loss += 2*delta**2
        best = loss.argmin()
        if (np.min(ratios[best]) < .45 or np.max(ratios[best]) > 1.85
                or np.any(center[best]<self.xy.min(0)) or np.any(center[best]>self.xy.max(0))):
            return None
        raw = (projected[best] @ self.normals).max(axis=0)-(hull @ self.normals).max(axis=0)
        return np.r_[center[best],angles[best]], float(np.sqrt(np.mean(raw**2)))


HOLD_SECONDS = .32
KINDS = {"cardboard_box": ("parcel","parcel_box"), "yellow_cube": ("cube","yellow_cube")}


class ParcelTracker:
    """Keep the colour candidates separate. Publish detections only, never filled frames."""
    def __init__(self, layout):
        self.board = Board(layout)
        self.tracks = {}
        self.ids = dict.fromkeys(KINDS,0)

    def detect(self, rgb):
        board = self.board
        h,w = rgb.shape[:2]
        scale = w/board.width
        if h != round(scale*board.height):
            raise ValueError("相机长宽比与桌板参考图不符")
        poly = np.rint(board.pixels*scale).astype(np.int32)
        x0,y0,bw,bh = cv2.boundingRect(poly)
        y0 = max(0,y0-round(80*scale))
        roi = rgb[y0:poly[:,1].max()+1,x0:x0+bw]
        mask = cv2.fillConvexPoly(np.zeros(roi.shape[:2],np.uint8),poly-[x0,y0],1)
        r,g,b = roi.astype(np.int16).transpose(2,0,1)
        blue = (b>r+15)&(b>g+6)
        if blue[mask>0].mean() < .24:
            return {}, "board_missing"
        yellow = (r>b+40)&(g>b+42)&(r>80)&(g>80)&(abs(r-g)<42)
        brown = (r>b+8)&(g>b+5)&(r>=g-7)&(r>26)
        kernel = np.ones((max(2,round(scale*3)),)*2,np.uint8)
        hits = {}
        for contour in cv2.findContours(cv2.morphologyEx(brown.astype(np.uint8),cv2.MORPH_OPEN,kernel),
                                        cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]:
            x,y,dx,dy = cv2.boundingRect(contour)
            if not (18*scale<dx<205*scale and 15*scale<dy<140*scale and
                    mask[y+dy-1,x+dx//2] and cv2.contourArea(contour)>.36*dx*dy):
                continue
            patch = np.s_[y:y+dy,x:x+dx]
            if yellow[patch].mean()>.32 and .55 < dx/dy < 1.8:
                kind = "yellow_cube"
            elif dx>34*scale and 1.05<dx/dy<4.5 and ((r[patch]>85)&(r[patch]>b[patch]+18)).mean()>.04:
                kind = "cardboard_box"
            else:
                continue
            hull = (cv2.convexHull(contour).reshape(-1,2)+[x0,y0])/scale
            prev = self.tracks.get(kind)
            result = board.fit(hull, kind, None if prev is None else prev["pose"][2])
            if result is not None:
                hits.setdefault(kind,[]).append((*result,[x+x0,y+y0,dx,dy]))
        return {k:v[0] for k,v in hits.items() if len(v)==1}, (
            "ambiguous" if any(len(v)>1 for v in hits.values()) else "not_detected")

    def update(self, rgb, stamp):
        self.tracks = {k:v for k,v in self.tracks.items() if stamp-v["stamp"]<=HOLD_SECONDS}
        detections, status = self.detect(rgb)
        objects = []
        for kind,(pose,rms,bbox) in detections.items():
            previous = self.tracks.get(kind)
            period = np.pi/2 if kind=="yellow_cube" else np.pi
            hits = 1
            if previous is None or np.linalg.norm(pose[:2]-previous["pose"][:2])>.065:
                self.ids[kind] += 1
            else:
                last = previous["pose"]
                pose[2] += period*round((last[2]-pose[2])/period)
                weight = .8 if np.linalg.norm(pose[:2]-last[:2])>.008 else .45
                pose = weight*pose+(1-weight)*last
                hits = previous["hits"]+1
            self.tracks[kind] = dict(pose=pose,stamp=stamp,hits=hits)
            if hits<3:
                status = "acquiring"
                continue
            size = self.board.sizes[kind]
            objects.append({"id":f"{KINDS[kind][0]}-{self.ids[kind]}", "candidate":kind,
                "bbox_xywh_px":bbox,"center_m":[*pose[:2],self.board.floor+size[2]/2],
                "size_m":size,"size_source":"user_measured","yaw_deg":float(np.rad2deg(pose[2]%period)),
                "fit_rms_vga_px":rms,"geometry":"estimated_pose_known_size",
                "mass_kg":None,"friction":None})
        return {"frame":"z1_base","calibrated":False,"control_valid":False,
                "detection_status":status, "raw_kinds":sorted(detections),
                "timestamp_monotonic":stamp,"objects":objects,
                "status":"observed" if objects else status}


class RealParcelTracker:
    """Fixed-base observations for chat. The plane mode reproduces older recordings."""
    def __init__(self, layout, feedback=None, *, grid_only=True, intrinsics=None):
        if __package__:
            from .twin.cube_view import observe_cube
            from .twin.payload import PayloadObserver
            from .twin.tabletop import Tabletop
        else:
            from twin.cube_view import observe_cube
            from twin.payload import PayloadObserver
            from twin.tabletop import Tabletop
        self.observer = PayloadObserver()
        self.observe_cube = observe_cube
        self.feedback = feedback
        try:
            self.table = Tabletop(None, layout=layout, align_fixture=True,grid_only=grid_only,
                                  intrinsics=intrinsics)
        except (OSError, ValueError, cv2.error) as exc:
            # The reference photos are local lab assets. A missing reference must
            # not freeze the camera or fall back to yesterday's board coordinates.
            self.table = None
            self.error = str(exc)
            print(f"定位参考不可用，保留原始画面。{exc}", flush=True)

    def update(self, rgb, stamp):
        try:
            frame = self.table.update(rgb, stamp) if self.table is not None else None
        except (ValueError, cv2.error, np.linalg.LinAlgError) as exc:
            self.error = str(exc)
            frame = None
        if frame is None:
            self.observer.reset()
            return dict(frame="z1_base", calibrated=False, control_valid=False,
                        fixed_reference=False, reference_reason=self.error, objects=[],
                        cube_view=self.observe_cube(rgb, self.table, aligned=False, registered=False),
                        timestamp_monotonic=stamp, status="reference_missing", raw_kinds=[])
        try:
            row = self.feedback(stamp) if self.feedback is not None else None
            evidence = self.observer.update(rgb, frame, self.table.camera, row)
        except (OSError, ValueError, cv2.error, np.linalg.LinAlgError) as exc:
            self.observer.reset()
            evidence = dict(state="unknown", reason=str(exc), is_grasped=None, control_valid=False)
        reference = frame["alignment"] or {}
        valid = bool(frame["fixed_reference"] and reference.get("accepted"))
        objects = []
        height, width = rgb.shape[:2]
        for obj in frame["objects"]:
            if not valid or not obj["measured"] or obj["held"] or obj["visibility"] != "high":
                continue
            bounds = np.asarray(obj["bbox_xyxy"])
            x, y = np.clip(np.floor(bounds[:2]), 0, [width, height]).astype(int).tolist()
            u, v = np.clip(np.ceil(bounds[2:]), 0, [width, height]).astype(int).tolist()
            if x >= u or y >= v:
                continue
            kind, key = obj["candidate"], obj["id"]
            objects.append(dict(
                id=f"{KINDS[kind][0]}-{obj['generation']}", instance_id=key,
                generation=obj["generation"], candidate=kind, bbox_xywh_px=[x,y,u-x,v-y],
                center_m=obj["center_m"], size_m=obj["size_m"],
                size_source="nominal_model" if self.table.grid_only else "user_measured",
                yaw_deg=obj["yaw_deg"], fit_rms_vga_px=frame["states"][key]["rms_px"],
                geometry=frame["source"], is_grasped=None, control_valid=False,
                mass_kg=None, friction=None))
        status = "reference_missing" if not valid else "observed" if objects else "acquiring"
        cube_view = self.observe_cube(rgb, self.table, aligned=valid,
                                      registered=any(o["candidate"]=="yellow_cube" for o in objects))
        measure = frame["observations"].get("I1", {})
        if "edge_source" in measure:
            cube_view["edge_source"] = measure["edge_source"]
        cube_view["track_alarm"] = frame["states"].get("I1",{}).get("alarm","")
        if "rms_pnp_px" in measure:
            cube_view.update(corner_status=measure.get("corner_status","template"),
                             points=int(measure["visible"].sum()),
                             rms_pnp_px=float(measure["rms_pnp_px"]),
                             vertices_px=measure["uv"][measure["visible"]].round(2).tolist())
            if "rms_supported_px" in measure:
                cube_view["rms_supported_px"] = float(measure["rms_supported_px"])
            # A small reprojection residual does not imply metric agreement.
            cube = next((o for o in objects if o["candidate"]=="yellow_cube"),None)
            if not self.table.grid_only and cube is not None and measure.get("T_camera_object") is not None:
                raw = self.table.camera.T_base_camera @ measure["T_camera_object"]
                delta = raw[:3,3]-cube["center_m"]
                cube_view["pnp_vs_surface_mm"] = np.round(1000*delta,2).tolist()
        else:
            cube_view["corner_status"] = measure.get("corner_status", "waiting")
        return dict(frame="z1_base", calibrated=False, control_valid=False,
                    geometry_source="mount_and_hole_pnp", fixed_reference=valid, payload=evidence,
                    cube_view=cube_view,position_source=frame["source"],
                    reference_pitch_mm=self.table.rig["pitch_mm"],
                    reference_pixels=reference.get("holes_uv",[]) if valid else [],
                    reference_rms_px=reference.get("grid_rms_px") if valid else None,
                    reference_reason=reference.get("reason"), reference_holes=len(reference.get("hole_ids", [])),
                    timestamp_monotonic=stamp, status=status, detection_status=status,
                    raw_kinds=sorted(o["candidate"] for o in objects), objects=objects)


class DisplayBuffer:
    """Delayed interpolation and a short faded hold, exclusively for the viewer."""
    def __init__(self, delay=.13):
        self.delay = delay
        self.history = {kind:deque(maxlen=8) for kind in KINDS}
        self.latest = -np.inf

    def sample(self, scene, now):
        if scene and scene["timestamp_monotonic"]>self.latest:
            self.latest = scene["timestamp_monotonic"]
            if scene.get("fixed_reference") is False:
                for history in self.history.values():
                    history.clear()
            visible = list(scene["objects"])
            view = scene.get("cube_view") or {}
            if len(view.get("boxes", [])) > 1:
                self.history["yellow_cube"].clear()
            if scene.get("fixed_reference") and view.get("proxy"):
                visible.append(view["proxy"])
            for obj in visible:
                history = self.history[obj["candidate"]]
                if history and history[-1][1]["id"]!=obj["id"]:
                    history.clear()
                history.append((self.latest,obj))
        objects = []
        for kind,history in self.history.items():
            if not history or now-history[-1][0]>HOLD_SECONDS:
                continue
            target = now-self.delay
            while len(history)>1 and history[1][0]<=target:
                history.popleft()
            start,a = history[0]
            obj = a.copy()
            if len(history)>1:
                end,b = history[1]
                fraction = float(np.clip((target-start)/(end-start),0,1))
                obj["center_m"] = (np.array(a["center_m"])*(1-fraction)+
                                   np.array(b["center_m"])*fraction).tolist()
                period = 90 if kind=="yellow_cube" else 180
                delta = (b["yaw_deg"]-a["yaw_deg"]+period/2)%period-period/2
                obj["yaw_deg"] = (a["yaw_deg"]+fraction*delta)%period
            obj["held"] = history[-1][0]<self.latest or now-history[-1][0]>.2
            objects.append(obj)
        return {"objects":objects,"control_valid":False}


def show_parcel(model, data, scene):
    """Write only observation proxies. Predicted or held poses cannot actuate the Z1."""
    by_kind = {o["candidate"]:o for o in scene["objects"]} if scene else {}
    for kind,(prefix,geom_name) in KINDS.items():
        geom = model.geom(geom_name)
        obj = by_kind.get(kind)
        geom.rgba[3] = (0. if obj is None else .38 if obj.get("held") else
                        .68 if obj.get("display_only") else 1.)
        if obj is not None:
            idx = model.body(prefix+"_proxy").mocapid[0]
            data.mocap_pos[idx] = obj["center_m"]
            half = np.deg2rad(obj["yaw_deg"])/2
            data.mocap_quat[idx] = obj.get("quat_wxyz", [np.cos(half),0,0,np.sin(half)])
            geom.size[:] = np.array(obj["size_m"])/2
