"""Fit known T geometry to two calibrated RGB silhouettes without fiducials."""
import cv2
import numpy as np

from run import SHAPES


class SilhouettePose:
    def __init__(self,camera):
        self.camera=camera
        self.last={}

    def observe(self,d,kind):
        is_goal=kind=="goal"
        top=.3008 if is_goal else .316
        bottom=.3004 if is_goal else .300
        corners=[]
        for c,h,w in SHAPES:
            corners.append([[x,y,z] for z in (bottom,top) for x in (c-h,c+h) for y in (-w,w)])
        corners=np.asarray(corners).reshape(-1,3)
        views=[]
        centers=[]
        for name in ("observer","front_observer"):
            self.camera.renderer.update_scene(d,camera=name)
            r,g,b=self.camera.renderer.render().astype(float).transpose(2,0,1)
            mask=((r>55)&(g>.55*r)&(g<1.05*r)&(b<.3*g) if is_goal else
                  (g>48)&(g>2*r)&(g>2*b))
            if mask.sum()<8:
                continue
            v,u=np.nonzero(mask)
            h,w=mask.shape
            index=self.camera.model.camera(name).id
            f=.5*h/np.tan(np.deg2rad(self.camera.model.cam_fovy[index]/2))
            rotation=d.cam_xmat[index].reshape(3,3)
            position=d.cam_xpos[index]
            rays=np.column_stack(((u-(w-1)/2)/f,((h-1)/2-v)/f,-np.ones(len(u))))@rotation.T
            world=position+rays*((top-position[2])/rays[:,2])[:,None]
            centers.append(np.mean(world[:,:2],axis=0))
            lo=np.maximum([u.min()-12,v.min()-12],0)
            hi=np.minimum([u.max()+13,v.max()+13],[w,h])
            crop=mask[lo[1]:hi[1],lo[0]:hi[0]]
            views.append((rotation,position,f,np.array([(w-1)/2,(h-1)/2])-lo,crop))
        if not views:
            return None
        def loss(p):
            x,y,a=p
            c,s=np.cos(a),np.sin(a)
            verts=corners.copy()
            verts[:,:2]=corners[:,:2]@np.array([[c,s],[-s,c]])+[x,y]
            cost=0.
            for rotation,position,f,center,observed in views:
                local=(verts-position)@rotation
                uv=center+local[:,:2]/(-local[:,2:])*[f,-f]
                canvas=np.zeros(observed.shape,np.uint8)
                for rect in uv.reshape(2,8,2):
                    # Subpixel rasterisation of the projected eight cuboid vertices.
                    hull=cv2.convexHull(np.round(rect*16).astype(np.int32))
                    cv2.fillConvexPoly(canvas,hull,1,shift=4)
                inter=np.count_nonzero(observed&canvas)
                cost+=1-inter/max(1,np.count_nonzero(observed|canvas))
            return cost/len(views)
        center=np.mean(centers,axis=0)
        a=np.arange(36)*np.pi/18
        candidates=[np.r_[center-.0072*np.array([np.cos(v),np.sin(v)]),v] for v in a]
        if kind in self.last:
            candidates.append(self.last[kind])
        pose=min(candidates,key=loss)
        for dist,angle in [(.004,.14),(.002,.07),(.001,.035)]:
            candidates=[pose+[i*dist,j*dist,k*angle] for i in (-1,0,1)
                        for j in (-1,0,1) for k in (-1,0,1)]
            pose=min(candidates,key=loss)
        self.last[kind]=pose
        return pose
