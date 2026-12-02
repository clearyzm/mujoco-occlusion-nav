"""Sensor adapter: exposes pixels, depth and calibrated ego camera pose only."""
import mujoco
from vision import Calibration
class RGBDCamera:
 def __init__(self,model,width=320,height=240):
  self.renderer=mujoco.Renderer(model,height=height,width=width);self.id=model.camera('robot_rgb').id
  self.width=width;self.height=height;self.fovy=float(model.cam_fovy[self.id]);self.opt=mujoco.MjvOption();self.opt.geomgroup[:]=1
 def capture(self,data):
  r=self.renderer;r.disable_depth_rendering();r.update_scene(data,camera=self.id,scene_option=self.opt);rgb=r.render().copy()
  r.enable_depth_rendering();depth=r.render().copy();r.disable_depth_rendering()
  cal=Calibration(self.width,self.height,self.fovy,data.cam_xpos[self.id].copy(),data.cam_xmat[self.id].reshape(3,3).copy())
  return rgb,depth,cal
 def close(self):self.renderer.close()
