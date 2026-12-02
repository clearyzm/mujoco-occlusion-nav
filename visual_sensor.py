"""Pixel-only detector adapter; records the very frames used for control."""
import io,base64,time
import numpy as np
from PIL import Image,ImageDraw
from camera import RGBDCamera
from vision import detect
class VisualSensor:
 def __init__(self,model):self.camera=RGBDCamera(model);self.last=None;self.images=[];self.raw=[]
 def observe(self,data):
  start=time.perf_counter();rgb,depth,cal=self.camera.capture(data);xy,info=detect(rgb,depth,cal)
  info['pipeline_ms']=(time.perf_counter()-start)*1000
  info['calibration']={'width':cal.width,'height':cal.height,'fovy':cal.fovy,'position':cal.position.tolist(),'rotation':cal.rotation.tolist()}
  im=Image.fromarray(rgb);draw=ImageDraw.Draw(im)
  if info['bbox']:draw.rectangle(info['bbox'],outline='#31e3ae',width=2);draw.text((info['bbox'][0],max(0,info['bbox'][1]-12)),'RGB-D TARGET',fill='#31e3ae')
  buf=io.BytesIO();im.save(buf,format='JPEG',quality=90)
  self.images.append({'time':float(data.time),'image':'data:image/jpeg;base64,'+base64.b64encode(buf.getvalue()).decode(),'bbox':info['bbox'],'position':None if xy is None else list(xy)})
  self.raw.append((rgb,depth,cal));self.last=info
  return xy
 def close(self):self.camera.close()
