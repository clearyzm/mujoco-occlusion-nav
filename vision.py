"""Controlled RGB-D colour-target perception. No simulator or object-state access.
This is NOT a general human detector: the cyan garment is an explicit assumption.
Depth is optical-axis depth in metres, camera axes are OpenGL (+x right,+y up,-z forward).
"""
from dataclasses import dataclass
import numpy as np
from scipy.ndimage import label

@dataclass(frozen=True)
class Calibration:
    width:int
    height:int
    fovy:float
    position:np.ndarray
    rotation:np.ndarray

def unproject(u,v,z,cal):
    fy=cal.height/(2*np.tan(np.deg2rad(cal.fovy)/2))
    local=np.stack(((u+.5-cal.width/2)*z/fy,-(v+.5-cal.height/2)*z/fy,-z),axis=-1)
    return local@cal.rotation.T+cal.position

def detect(rgb,depth,cal):
    r,g,b=np.moveaxis(rgb.astype(float),-1,0)
    mask=(g>35)&(b/g.clip(1)>.94)&(b/g.clip(1)<1.09)&(r/g.clip(1)<.87)&(r/g.clip(1)>.50)&(depth>.15)&(depth<9)
    components,n=label(mask)
    if not n:return None,{'bbox':None,'pixels':0,'status':'no_colour_target'}
    sizes=np.bincount(components.ravel());sizes[0]=0;k=sizes.argmax()
    if sizes[k]<8:return None,{'bbox':None,'pixels':int(sizes[k]),'status':'too_few_pixels'}
    v,u=np.nonzero(components==k);pts=unproject(u,v,depth[v,u],cal)
    # Prefer the cylindrical torso. The declared body-size prior corrects front-surface depth.
    torso=pts[(pts[:,2]>.55)&(pts[:,2]<1.25)]
    if len(torso)<4:torso=pts
    xy=np.median(torso[:,:2],axis=0);direction=xy-cal.position[:2];direction/=max(np.linalg.norm(direction),1e-8)
    xy=xy+.22*direction
    return tuple(xy),{'bbox':[int(u.min()),int(v.min()),int(u.max()+1),int(v.max()+1)],'pixels':len(u),'median_depth_m':float(np.median(depth[v,u])),'status':'colour_target','position':xy.tolist()}
