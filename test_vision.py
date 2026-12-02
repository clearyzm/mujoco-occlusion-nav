import unittest,ast
from pathlib import Path
import numpy as np
from vision import Calibration,detect,unproject
from camera import RGBDCamera
from physics import PhysicalWorld,simulate,CONFIG
from visual_sensor import VisualSensor
from ocnav.scenarios import make_scenario

class BlackSensor(VisualSensor):
 def __init__(self,model):
  super().__init__(model);original=self.camera.capture
  def black(data):
   rgb,depth,cal=original(data);return np.zeros_like(rgb),depth,cal
  self.camera.capture=black

class VisionTests(unittest.TestCase):
 def test_projection_uses_optical_depth(self):
  cal=Calibration(320,240,90,np.array([1,2,3]),np.eye(3))
  np.testing.assert_allclose(unproject(np.array([159.5]),np.array([119.5]),np.array([2.]),cal),[[1,2,1]])
 def test_no_image_no_detection(self):
  cal=Calibration(320,240,90,np.zeros(3),np.eye(3))
  for rgb in [np.zeros((240,320,3),np.uint8),np.full((240,320,3),255,np.uint8)]:
   self.assertIsNone(detect(rgb,np.ones((240,320)),cal)[0])
 def test_perception_has_no_simulator_import(self):
  tree=ast.parse(Path(__file__).with_name('vision.py').read_text())
  imports=[]
  for node in ast.walk(tree):
   if isinstance(node,ast.Import):imports += [a.name for a in node.names]
   if isinstance(node,ast.ImportFrom):imports.append(node.module)
  self.assertEqual(set(imports),{'dataclasses','numpy','scipy.ndimage'})
 def test_initial_rgbd_localization(self):
  w=PhysicalWorld(make_scenario('corner','continue',300,'development'));cam=RGBDCamera(w.model)
  try:
   rgb,depth,cal=cam.capture(w.data);xy,info=detect(rgb,depth,cal)
   self.assertIsNotNone(xy);self.assertLess(np.linalg.norm(np.array(xy)-w.data.xpos[w.person,:2]),.15)
   # Fixed image/calibration must remain independent of an altered hidden world state.
   old=xy;w.data.mocap_pos[0,:2]=[100,100]
   self.assertEqual(old,detect(rgb,depth,cal)[0]);self.assertIsNone(detect(np.zeros_like(rgb),depth,cal)[0])
  finally:cam.close()
 def test_pixels_change_closed_loop_actions(self):
  s=make_scenario('corner','continue',300,'development')
  a,_=simulate(s,'C',max_time=6,sensor_factory=VisualSensor);b,_=simulate(s,'C',max_time=6,sensor_factory=BlackSensor)
  self.assertTrue(a['metrics']['seen']);self.assertFalse(b['metrics']['seen'])
  self.assertTrue(any(abs(x['policy']['target_speed']-y['policy']['target_speed'])>.05 for x,y in zip(a['frames'],b['frames'])))
 def test_uncalibrated_absence_not_used_as_free_space(self):
  self.assertFalse(CONFIG['use_negative_visibility'])

if __name__=='__main__':unittest.main(verbosity=2)
