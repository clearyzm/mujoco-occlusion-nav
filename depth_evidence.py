"""Current-frame geometric negative evidence from optical depth, never world bodies.
Three torso-height rays with min-depth patches and clearance margins. Ideal calibrated
RGB-D approximation, not proof that an entire volume is empty in a real camera.
"""
import numpy as np
from scipy.ndimage import minimum_filter
PITCH=.30
GRID=np.array([(i,j) for i in range(-2,36) for j in range(-12,25)],int)

def free_cells(depth,cal,detections=()):
 xy=GRID*PITCH;heights=np.array([.65,1.0,1.35])
 xyz=np.concatenate([np.repeat(xy[:,None,:],3,axis=1),np.broadcast_to(heights[None,:,None],(len(xy),3,1))],axis=2)
 camera=(xyz-cal.position)@cal.rotation;z=-camera[:,:,2];fy=cal.height/(2*np.tan(np.deg2rad(cal.fovy)/2))
 u=np.rint(cal.width/2-.5+camera[:,:,0]*fy/np.maximum(z,1e-5)).astype(int)
 v=np.rint(cal.height/2-.5-camera[:,:,1]*fy/np.maximum(z,1e-5)).astype(int)
 valid=(z>.35)&(z<8.5)&(u>=4)&(u<cal.width-4)&(v>=4)&(v<cal.height-4)
 # Invalid/no-return pixels do not become free-space evidence.
 observed=np.asarray(depth,float);observed=np.where(np.isfinite(observed)&(observed>.15),observed,0.)
 conservative=minimum_filter(observed,size=7,mode='constant',cval=0.)
 measured=conservative[np.clip(v,0,cal.height-1),np.clip(u,0,cal.width-1)]
 clear=np.all(valid&(measured>z+.45),axis=1)
 for det in detections:clear &= np.linalg.norm(xy-np.asarray(det),axis=1)>.65
 return tuple(tuple(map(int,p)) for p in GRID[clear])

def lookup_free(points,cells):
 known=set(cells)
 return np.array([tuple(p) in known for p in np.rint(np.asarray(points)/PITCH).astype(int)],bool)
