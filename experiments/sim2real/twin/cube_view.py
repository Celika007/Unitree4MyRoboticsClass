"""Yellow silhouettes and measured vertices. The background is never a landmark."""
import cv2
import numpy as np

from .geometry import corners
from .rig import on_plane


EDGE_ORDER = [6, 2, 0, 1, 4, 5]
VISIBLE = np.arange(7) != 3


def candidates(rgb, window=None, *, separate=False):
    """The same cube may move across different backgrounds and heights."""
    h, w = rgb.shape[:2]
    scale = w / 640
    x0, y0, x1, y1 = (0,0,w,h) if window is None else np.rint(window).astype(int)
    if x1-x0 < 5 or y1-y0 < 5:
        return
    r, g, b = rgb[y0:y1,x0:x1].astype(np.int16).transpose(2, 0, 1)
    # Hysteresis on brightness only. The shaded face can dip below 80 while
    # retaining yellow chroma. Require a connected, well-lit core in this frame.
    chroma = (r > b+40) & (g > b+42) & (abs(r-g) < 42)
    bright = chroma & (r > 80) & (g > 80)
    yellow = chroma & (r > 50) & (g > 50)
    # A narrow band on the neighbouring carton can join the shadow mask.
    # Split thin bridges before extracting components. Keep legacy crops intact.
    kernel = np.ones((max(2, round((7 if separate else 3)*scale)),)*2, np.uint8)
    mask = cv2.morphologyEx(yellow.astype(np.uint8), cv2.MORPH_OPEN, kernel)
    for c in cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
        x, y, dx, dy = cv2.boundingRect(c)
        if not (18*scale < min(dx,dy) and max(dx,dy) < 130*scale and .62 < dx/dy < 1.65):
            continue
        if (cv2.contourArea(c) < .54*dx*dy or not x or not y
                or x+dx >= mask.shape[1] or y+dy >= mask.shape[0]):
            continue
        region = np.zeros((dy,dx),np.uint8)
        cv2.drawContours(region,[c],-1,1,cv2.FILLED,offset=(-x,-y))
        inside = region & mask[y:y+dy,x:x+dx]
        if separate:
            # Keep the wide mask for dark faces and specular edges, but an
            # ochre background sign must not replace a hidden yellow target.
            rr,gg,bb = (channel[y:y+dy,x:x+dx] for channel in (r,g,b))
            yellow_hue = 4*abs(rr-gg) <= np.minimum(rr,gg)-bb
            if 2*np.count_nonzero(inside & yellow_hue) < np.count_nonzero(inside):
                continue
        core = inside & bright[y:y+dy,x:x+dx]
        n,_,stats,_ = cv2.connectedComponentsWithStats(core)
        if n<2 or np.max(stats[1:,cv2.CC_STAT_AREA]) < .24*dx*dy:
            continue
        yield [x+x0,y+y0,dx,dy], cv2.convexHull(c).reshape(-1,2)+[x0,y0]


def cube_vertices(hull):
    """Match six measured silhouette vertices to tabletop.UNIT for this side camera."""
    w,h = np.ptp(hull,axis=0)
    if min(w,h) < 12:
        return None
    for fraction in (.025,.032,.04,.05,.06,.07,.08):
        p = cv2.approxPolyDP(hull.astype(np.float32), fraction*min(w,h), True).reshape(-1,2)
        if len(p) <= 6:
            break
    if len(p) != 6 or cv2.contourArea(p,oriented=True) <= 0:
        return None
    # Start at the right edge going down. A frontal rectangle cannot supply
    # both side faces. Never infer the absent vertices from the rendered box.
    edge = np.roll(p,-1,axis=0)-p
    rt,rb,front,lb,lt,back = np.roll(p,-np.argmax(edge[:,1]),axis=0)
    if (min(rb[1]-rt[1],lb[1]-lt[1]) < .52*h or
            max(abs(rb[0]-rt[0]),abs(lb[0]-lt[0])) > .14*w or
            min(front[0]-lb[0],rb[0]-front[0],back[0]-lt[0],rt[0]-back[0]) < .17*w or
            min(front[1]-lb[1],front[1]-rb[1],lt[1]-back[1],rt[1]-back[1]) < .035*h):
        return None
    # The upper front corner lies inside the silhouette and is explicitly masked.
    return np.array([front,lb,rb,[-1,-1],lt,back,rt],float), VISIBLE.copy()


def _support_seed(hull):
    """Initial search lines from the current hull, even if it has >6 vertices.

    For the side view, sample two vertical sides and four shallow slopes
    in normalized box coordinates. These intersections only locate search
    strips. No coordinates from this polygon go directly to the pose solver.
    """
    lo = hull.min(axis=0)
    span = np.ptp(hull,axis=0)
    if span.min()<12:
        return None
    normals = np.array([[1.,0.],[.28,1.],[-.32,1.],[-1.,0.],[-.28,-1.],[.32,-1.]])
    support = (((hull-lo)/span) @ normals.T).max(axis=0)
    lines = np.c_[normals,-support]
    c = np.cross(np.roll(lines,1,axis=0),lines)
    uv = np.full((7,2),-1.)
    uv[EDGE_ORDER] = lo+c[:,:2]/c[:,2:]*span
    return uv


def _flow_seed(previous, rgb, uv, hull, *, wide=False):
    """Guide normal searches by bidirectional LK over the last six intersections."""
    if previous is None or previous.shape!=rgb.shape:
        return None
    pts = uv[EDGE_ORDER].astype(np.float32)
    span = np.ptp(pts,axis=0)
    margin = min(80,max(40,round(1.1*max(span)))) if wide else 26
    x,y = np.maximum(0,np.floor(pts.min(0)-margin)).astype(int)
    u,v = np.minimum(rgb.shape[1::-1],np.ceil(pts.max(0)+margin)).astype(int)
    a,b = [cv2.cvtColor(img[y:v,x:u],cv2.COLOR_RGB2GRAY) for img in (previous,rgb)]
    pts -= (x,y)
    opts = dict(winSize=(19,19),maxLevel=3) if wide else dict(winSize=(15,15),maxLevel=1)
    new,ok,err = cv2.calcOpticalFlowPyrLK(a,b,pts,None,**opts)
    back,rev,_ = cv2.calcOpticalFlowPyrLK(b,a,new,None,**opts)
    use = (ok.ravel()>0)&(rev.ravel()>0)&(err.ravel()<18)
    use &= np.linalg.norm(back-pts,axis=1)<1.1
    if use.sum()<4:
        return None
    delta = new-pts
    shift = np.median(delta[use],axis=0)
    good = use & (np.linalg.norm(delta-shift,axis=1)<2.)
    if (good.sum()<4 or np.any(np.ptp(pts[good],axis=0)<.55*span)
            or np.any(abs(shift)>.65*span)):
        return None
    predicted = pts+[x,y]+shift
    if (np.max(abs(predicted.min(0)-hull.min(0)))>5.
            or np.max(abs(predicted.max(0)-hull.max(0)))>5.):
        return None
    guess = uv.copy()
    guess[EDGE_ORDER] = predicted
    return guess


def measure_vertices(rgb, hull, previous=None, *, wide=False):
    """Return six remeasured intersections or nothing, never a predicted fix."""
    if previous is not None:
        image,uv = previous
        guess = _flow_seed(image,rgb,uv,hull,wide=wide)
        if guess is not None:
            measured = refine_vertices(rgb,guess)
            if measured is not None and cube_vertices(measured[EDGE_ORDER]) is not None:
                return measured,"wide_lk_edges" if wide else "lk_edges"
    if wide:
        # Never adopt another component just because it entered a larger crop.
        return None,"flow_mismatch"
    guess = _support_seed(hull)
    if guess is not None:
        for inset,radius in ((.16,4.8),(.24,5.),(.10,3.8)):
            measured = _edge_intersections(rgb,guess,inset,radius)
            if measured is not None and cube_vertices(measured[EDGE_ORDER]) is not None:
                return measured,"support_edges"
    # Keep the polygon route for oblique views poorly covered by the support
    # directions. A box with just four real sides must still fail.
    match = cube_vertices(hull)
    if match is None:
        return None,"insufficient_vertices"
    measured = refine_vertices(rgb,match[0])
    if measured is None or cube_vertices(measured[EDGE_ORDER]) is None:
        return None,"weak_edges"
    return measured,"polygon_edges"


def refine_vertices(rgb, uv):
    """Fit six colour edges independently of the binary mask's inside corners.

    Thresholding shrinks a small silhouette. Locate the yellow transition along
    inward normals, exclude the corners, then intersect adjacent robust lines.
    No board, camera pose or expected object position enters the fit.
    """
    # The corner mask can stop inside a shadowed edge, or include bright
    # pixels from a nearby object. Retry the same six lines on this image at
    # a different span, retaining all support, residual and convexity checks.
    for inset,radius in ((.16,3.8),(.24,5.),(.10,3.8)):
        refined = _edge_intersections(rgb,uv,inset,radius)
        if refined is not None:
            return refined
    return None


def _normal_offsets(rgb,starts,normals,radius,density=5):
    """Sample the yellow transition across one pixel at subpixel intervals."""
    across = np.linspace(-radius,radius,round(2*density*radius)+1)
    samples = starts[:,:,None,:]+normals[:,None,None,:]*across[None,None,:,None]
    if (samples.min()<0 or np.any(samples>=[rgb.shape[1]-1,rgb.shape[0]-1])):
        return None
    coords = samples.reshape(-1,len(across),2).astype(np.float32)
    colour = cv2.remap(rgb,coords,None,cv2.INTER_LINEAR).reshape(*samples.shape[:3],3).astype(float)
    yellow = np.minimum(colour[...,0],colour[...,1])-colour[...,2]
    gradient = yellow[:,:,density:]-yellow[:,:,:-density]
    centers = .5*(across[density:]+across[:-density])
    peak = centers[gradient.argmax(axis=2)]
    weights = np.maximum(gradient,0.)*(abs(centers-peak[:,:,None])<=1.)
    shift = (weights@centers)/np.maximum(1.e-6,weights.sum(axis=2))
    return shift,gradient.max(axis=2)>18


def _edge_intersections(rgb, uv, inset, radius):
    polygon = np.asarray(uv,float)[EDGE_ORDER]
    edges = np.roll(polygon,-1,axis=0)-polygon
    lengths = np.linalg.norm(edges,axis=1)
    if lengths.min()<6:
        return None
    normals = np.c_[-edges[:,1],edges[:,0]]/lengths[:,None]
    along = np.linspace(inset,1-inset,17)
    starts = polygon[:,None,:]+edges[:,None,:]*along[None,:,None]
    found = _normal_offsets(rgb,starts,normals,radius)
    if found is None:
        return None
    shift,supported = found
    edge_points = starts+shift[...,None]*normals[:,None,:]
    lines = []
    for points,good in zip(edge_points,supported):
        if good.sum()<9:
            return None
        pts = points[good].astype(np.float32)
        dx,dy,x,y = cv2.fitLine(pts,cv2.DIST_HUBER,.4,.01,.01).ravel()
        line = [dy,-dx,dx*y-dy*x]
        if np.median(abs(pts@line[:2]+line[2]))>.85:
            return None
        lines.append(line)
    crossing = np.cross(np.roll(lines,1,axis=0),lines)
    if np.min(abs(crossing[:,2]))<.16:
        return None
    corners = crossing[:,:2]/crossing[:,2:]
    if (np.max(np.linalg.norm(corners-polygon,axis=1))>5.
            or not cv2.isContourConvex(corners.astype(np.float32))):
        return None
    refined = np.array(uv,float)
    refined[EDGE_ORDER] = corners
    return refined


def silhouette_3d(camera, size, hull):
    """A display-only, upright cuboid fit, with depth free along the viewing ray.

    A frontal cube often lacks six distinguishable corners. Match silhouette
    support functions instead. A yaw or occlusion ambiguity is not a PnP fix.
    """
    lo,hi = hull.min(0),hull.max(0)
    extent = hi-lo
    if extent.min()<18 or extent.max()>1.5*extent.min():
        return None
    a = np.arange(0.,90.,2.)
    c,s = np.cos(np.deg2rad(a)),np.sin(np.deg2rad(a))
    offsets = np.broadcast_to(corners(size),(len(a),8,3)).copy()
    offsets[:,:,:2] = offsets[:,:,:2] @ np.stack([c,s,-s,c],axis=1).reshape(-1,2,2)
    start = camera.T_base_camera[:3,3]
    rotation = camera.T_base_camera[:3,:3]
    anchor = np.tile((lo+hi)*.5,(len(a),1))
    depth = np.full(len(a),camera.K[1,1]*size[2]/extent[1])
    for _ in range(4):
        xy = cv2.undistortPoints(anchor[:,None,:],camera.K,camera.dist).reshape(-1,2)
        centers = start+(np.c_[xy,np.ones(len(a))]@rotation.T)*depth[:,None]
        projected = camera.project((centers[:,None]+offsets).reshape(-1,3)).reshape(-1,8,2)
        anchor += (lo+hi-projected.min(1)-projected.max(1))*.5
        depth *= np.mean(np.ptp(projected,axis=1)/extent,axis=1)
    angles = np.arange(32)*np.pi/16
    normals = np.stack([np.cos(angles),np.sin(angles)])
    residual = (projected@normals).max(1)-(hull@normals).max(0)
    error = np.sqrt(np.mean(residual**2,axis=1))
    k = int(error.argmin())
    if not np.isfinite(error[k]) or error[k]>.06*extent.min():
        return None
    return dict(id="yellow-outline",candidate="yellow_cube",size_m=list(size),
                center_m=centers[k].tolist(),yaw_deg=float(a[k]),fit_rms_px=float(error[k]),
                geometry="silhouette_free_depth",display_only=True,control_valid=False)


def contour_pose(rgb, camera, size, outline):
    """Fit 6D pose to signed silhouette displacements, without object PnP.

    The upright mask fit seeds a direct, local optimisation. Recompute visible
    edges each iteration. A constant-image or underdetermined fit is rejected.
    Like the initial fit, this is exclusively an observation for the viewer.
    """
    from scipy.spatial.transform import Rotation
    if outline is None:
        return None
    # Units are mm and degrees for a well-scaled numerical Jacobian.
    x = np.r_[np.array(outline["center_m"])*1000,outline["yaw_deg"],0.,0.]
    initial = x.copy()
    model = corners(size)
    alpha = np.linspace(.12,.88,13)[None,:,None]
    increments = np.vstack([np.zeros((1,6)),np.eye(6)*.2])
    for iteration in range(8):
        steps = x+increments
        rotations = Rotation.from_euler("zyx",steps[:,3:],degrees=True)
        offsets = model @ rotations.as_matrix().transpose(0,2,1)
        xyz = steps[:,None,:3]*.001+offsets
        try:
            uv = camera.project(xyz.reshape(-1,3)).reshape(-1,8,2)
        except ValueError:
            return None
        indices = cv2.convexHull(uv[0].astype(np.float32),returnPoints=False).ravel()
        poly = uv[:,indices]
        sides = np.roll(poly,-1,axis=1)-poly
        lengths = np.linalg.norm(sides[0],axis=1)
        keep = lengths>4
        if keep.sum()<4:
            return None
        edge = sides[0,keep]
        normals = np.c_[-edge[:,1],edge[:,0]]/lengths[keep,None]
        points = poly[:,keep,None]+sides[:,keep,None]*alpha
        found = _normal_offsets(rgb,points[0],normals,5 if iteration<2 else 3,density=4)
        if found is None:
            return None
        shift,good = found
        if (good.sum(axis=1)>=7).sum()<4 or good.sum()<.65*good.size:
            return None
        error = shift[good]
        rmse = float(np.sqrt(np.mean(error**2)))
        # Project the perturbed samples onto the original edge normals.
        jac = np.einsum("keni,ei->enk",(points[1:]-points[0])/.2,normals)[good]
        weights = np.sqrt(1./(1.+(error/(1.3 if not iteration else .9))**2))
        try:
            delta,_,rank,_ = np.linalg.lstsq(jac*weights[:,None],error*weights,rcond=.0001)
        except np.linalg.LinAlgError:
            return None
        if rank<6 or not np.isfinite(delta).all():
            return None
        if iteration==7 or np.linalg.norm(delta)<.05:
            break
        # Scale the entire step. Independent clipping would bend the camera ray.
        x += delta*min(1.,35./max(1.,np.linalg.norm(delta[:3])),
                       7./max(1.,np.linalg.norm(delta[3:])))
        if np.linalg.norm(x[:3]-initial[:3])>85. or np.linalg.norm(x[4:])>20.:
            return None
    if rmse>1.5:
        return None
    return dict(outline,geometry="silhouette_normals_6d",center_m=(x[:3]*.001).tolist(),
                yaw_deg=float(x[3]),quat_wxyz=rotations[0].as_quat()[[3,0,1,2]].tolist(),
                fit_rms_px=rmse,edge_support=float(good.mean()),display_only=True,control_valid=False)


def tilted_proxy(camera, size, hull):
    """Only an outline cue. Fit the 3-D box in camera space when it is tilted."""
    from scipy.optimize import least_squares
    from scipy.spatial.transform import Rotation
    from .geometry import apply
    vertex = corners(size)
    lo,hi = hull.min(0),hull.max(0)
    span = hi-lo
    if span.min()<25 or span.max()>1.7*span.min():
        return None
    # The cube's identical faces allow coarse starts over a quarter turn.
    angles = np.mgrid[-40:41:20,-40:41:20,-40:41:10].reshape(3,-1).T
    rotations = Rotation.from_euler("xyz",angles,degrees=True)
    points = vertex @ rotations.as_matrix().transpose(0,2,1)
    ray = cv2.undistortPoints(((hi+lo)/2.).reshape(1,1,2),camera.K,camera.dist).ravel()
    center = np.r_[ray,1.]*camera.K[0,0]*size[0]/span.max()
    origins = np.tile(center,(len(angles),1))
    for _ in range(3):
        xyz = points+origins[:,None]
        if xyz[:,:,2].min()<=.01:
            return None
        uv = cv2.projectPoints(xyz.reshape(-1,3),np.zeros(3),np.zeros(3),camera.K,camera.dist)[0].reshape(-1,8,2)
        shift = .5*(hi+lo-uv.min(axis=1)-uv.max(axis=1))
        origins[:,:2] += shift*origins[:,2:3]/camera.K.diagonal()[:2]
        origins *= np.mean(np.ptp(uv,axis=1)/span,axis=1)[:,None]
    t = np.arange(36)*np.pi/18
    normals = np.stack([np.cos(t),np.sin(t)])
    measured = (hull@normals).max(axis=0)
    differences = (uv@normals).max(axis=1)-measured
    seed = int(np.argmin(np.mean(differences**2,axis=1)))

    def residual(params):
        image = cv2.projectPoints(vertex,params[:3],params[3:],camera.K,camera.dist)[0][:,0,:]
        return (image@normals).max(axis=0)-measured

    initial = np.r_[rotations[seed].as_rotvec(),origins[seed]]
    fit = least_squares(residual,initial,max_nfev=28,loss="soft_l1",f_scale=1.5)
    err = float(np.sqrt(np.mean(fit.fun**2)))
    if (not np.isfinite(fit.x).all() or fit.x[5]<.10 or err>min(3.,.04*span.min())
            or abs(fit.fun).max()>.10*span.min()):
        return None
    T = camera.T_base_camera
    R = Rotation.from_matrix(T[:3,:3]) * Rotation.from_rotvec(fit.x[:3])
    pos = apply(T,fit.x[3:])
    return dict(id="yellow-outline",candidate="yellow_cube",size_m=list(size),center_m=pos.tolist(),
                yaw_deg=float(R.as_euler("xyz",degrees=True)[2]),fit_rms_px=err,
                quat_wxyz=R.as_quat()[[3,0,1,2]].tolist(),geometry="silhouette_tilted",
                display_only=True,control_valid=False)


def silhouette_proxy(camera, floor, size, hull):
    """Fit projected cuboid outlines on the measured plane for display only."""
    # Match the support function of the observed hull. Search one quarter turn
    # because all four vertical faces of an unmarked cube are indistinguishable.
    a = np.arange(0.,90.,3.)
    c, s = np.cos(np.deg2rad(a)), np.sin(np.deg2rad(a))
    offsets = np.broadcast_to(corners(size), (len(a),8,3)).copy()
    offsets[:,:,:2] = offsets[:,:,:2] @ np.stack([c,s,-s,c],axis=1).reshape(-1,2,2)
    z = floor + size[2]/2
    uv = (hull.min(0)+hull.max(0))*.5
    anchor = np.repeat(uv[None], len(a), axis=0)
    for _ in range(3):
        centers = on_plane(camera, anchor, z)
        projected = camera.project((centers[:,None]+offsets).reshape(-1,3)).reshape(-1,8,2)
        anchor += uv - .5*(projected.min(1)+projected.max(1))
    angles = np.arange(32)*np.pi/16
    normals = np.stack([np.cos(angles),np.sin(angles)])
    residual = (projected @ normals).max(1) - (hull @ normals).max(0)
    error = np.sqrt(np.mean(residual**2,axis=1))
    k = int(error.argmin())
    if not np.isfinite(error[k]) or error[k] > .09*min(np.ptp(hull,axis=0)):
        return None
    return dict(id="yellow-outline", candidate="yellow_cube", size_m=list(size),
                center_m=centers[k].tolist(), yaw_deg=float(a[k]), fit_rms_px=float(error[k]),
                geometry="silhouette_on_plane", display_only=True, control_valid=False)


def observe_cube(rgb, table, *, aligned, registered):
    boxes = list(candidates(rgb,separate=table is not None and table.grid_only))
    view = dict(boxes=[b for b,_ in boxes], proxy=None, control_valid=False)
    if len(boxes)==1 and aligned and not registered:
        try:
            size = table.layout["object_sizes_m"]["yellow_cube"]
            if table.grid_only:
                hull = boxes[0][1]
                view["proxy"] = silhouette_3d(table.camera,size,hull) or tilted_proxy(table.camera,size,hull)
            else:
                view["proxy"] = silhouette_proxy(table.camera,table.floor,size,boxes[0][1])
        except (ValueError, cv2.error, np.linalg.LinAlgError):
            pass  # The pixels remain visible even if the plane cannot be projected.
    return view
