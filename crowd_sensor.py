"""Multiple RGB connected components, metric depth, no simulator identities.
Controlled cyan garments; touching silhouettes can merge. Not a general detector.
"""
import time,io,base64
import numpy as np
from scipy.ndimage import label
from PIL import Image,ImageDraw
from camera import RGBDCamera
from vision import unproject
from depth_evidence import free_cells

def detect_many(rgb,depth,cal):
 r,g,b=np.moveaxis(rgb.astype(float),-1,0)
 mask=(g>35)&(b/g.clip(1)>.94)&(b/g.clip(1)<1.09)&(r/g.clip(1)<.87)&(r/g.clip(1)>.50)&(depth>.15)&(depth<9)
 components,n=label(mask);rows=[]
 for k in range(1,n+1):
  v,u=np.nonzero(components==k)
  if len(u)<8:continue
  pts=unproject(u,v,depth[v,u],cal);torso=pts[(pts[:,2]>.55)&(pts[:,2]<1.25)]
  if len(torso)<4:continue
  xy=np.median(torso[:,:2],axis=0);direction=xy-cal.position[:2];direction/=max(np.linalg.norm(direction),1e-8);xy+=.22*direction
  rows.append({'position':xy.tolist(),'bbox':[int(u.min()),int(v.min()),int(u.max()+1),int(v.max()+1)],'pixels':len(u)})
 # Deduplicate fragmented components using only depth-derived positions.
 result=[]
 for r in sorted(rows,key=lambda r:-r['pixels']):
  if all(np.linalg.norm(np.array(r['position'])-q['position'])>.40 for q in result):result.append(r)
 return sorted(result,key=lambda r:r['bbox'][0])

class CrowdSensor:
 def __init__(self,model):self.camera=RGBDCamera(model,width=480,height=360);self.images=[];self.raw=[];self.last={};self.free_cells=()
 def observe(self,data):
  start=time.perf_counter();rgb,depth,cal=self.camera.capture(data);rows=detect_many(rgb,depth,cal)
  self.free_cells=free_cells(depth,cal,[r['position'] for r in rows])
  self.last={'detections':rows,'pipeline_ms':(time.perf_counter()-start)*1000,'calibration':{'width':cal.width,'height':cal.height,'fovy':cal.fovy,'position':cal.position.tolist(),'rotation':cal.rotation.tolist()}}
  im=Image.fromarray(rgb);draw=ImageDraw.Draw(im)
  for j,r in enumerate(rows):draw.rectangle(r['bbox'],outline='#31e3ae',width=2);draw.text((r['bbox'][0],max(0,r['bbox'][1]-12)),f'OBS {j+1}',fill='#31e3ae')
  b=io.BytesIO();im.save(b,format='JPEG',quality=85)
  self.images.append({'time':float(data.time),'image':'data:image/jpeg;base64,'+base64.b64encode(b.getvalue()).decode(),'bbox':rows[0]['bbox'] if rows else None,'position':rows[0]['position'] if rows else None,'detections':rows})
  self.raw.append((rgb,depth,cal));return tuple(tuple(r['position']) for r in rows)
 def close(self):self.camera.close()
