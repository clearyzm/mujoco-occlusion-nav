import unittest,dataclasses,inspect,ast
from physics import *
from ocnav.scenarios import make_scenario
class PhysicsChecks(unittest.TestCase):
 def test_wheel_motion(self):
  w=PhysicalWorld(make_scenario(seed=300));start=w.state()[0][0]
  for _ in range(1500):w.step(.6)
  self.assertGreater(w.state()[0][0]-start,1.2);self.assertGreater(abs(w.data.qpos[7]),8);self.assertLess(abs(w.state()[0][1]),.02)
 def test_physical_wall_blocks(self):
  w=PhysicalWorld(make_scenario(seed=300),True);hits=0
  for _ in range(3500):w.step(.6);hits+=bool(w.contacts())
  self.assertGreater(hits,0);self.assertLess(w.state()[0][0],1.7)
 def test_schema(self):
  self.assertEqual({f.name for f in dataclasses.fields(PolicyObservation)},{'time','robot_xy','robot_speed','goal_xy','obstacles','detection'})
 def test_no_physics_import_in_planner(self):
  import ocnav.policies as p
  for n in ast.walk(ast.parse(inspect.getsource(p))):
   if isinstance(n,ast.Import):self.assertFalse(any(x.name=='mujoco' for x in n.names))
   if isinstance(n,ast.ImportFrom):self.assertNotIn(n.module,['physics','mujoco','scenarios'])
 def test_hidden_counterfactual(self):
  a,b=Planner('C',CONFIG),Planner('C',CONFIG)
  for i in range(20):
   o=PolicyObservation(i*.15,(1.,0.),.3,(9.2,0.),((3.7,.72,4.42,2.8),),(5.,4.-i*.1) if i<5 else None);self.assertEqual(a.act(o),b.act(o))
 def test_ray_and_miss(self):
  w=PhysicalWorld(make_scenario(seed=300));self.assertEqual(w.sense()[1],'visible');self.assertEqual(w.sense(drop=True)[1],'random_miss')
  w.data.mocap_pos[0]=[5.2,2.,0];mujoco.mj_forward(w.model,w.data);self.assertEqual(w.sense()[1],'geometric_occlusion')
 def test_repeatability(self):
  a,_=simulate(make_scenario(seed=300),'B',2.1);b,_=simulate(make_scenario(seed=300),'B',2.1);self.assertEqual(a['frames'],b['frames'])
if __name__=='__main__':unittest.main(verbosity=2)
