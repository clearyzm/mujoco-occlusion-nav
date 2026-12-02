import ast,dataclasses,unittest
from pathlib import Path
import numpy as np
from crowd_policy import CrowdObservation
from conservative_policy import ConservativePlanner
from local_motion import MotionObservation,LocalPlanner,rollouts,terminal_rollouts
from crowd_world import CFG,make_crowd
from motion_physics import ServoWorld

class V10Checks(unittest.TestCase):
 def test_long_gap_does_not_authorize_distant_identity(self):
  p=ConservativePlanner(CFG);p.act(CrowdObservation(0,(.55,0),0,(9.2,0),(),((4.,4.),)))
  _,d=p.act(CrowdObservation(3,(.55,0),0,(9.2,0),(),((5.5,4.),)))
  self.assertEqual(len(p.tracks),2);self.assertFalse(d['tracks'][0]['detected']);self.assertTrue(d['tracks'][1]['detected'])
 def test_overlap_does_not_create_duplicate_each_frame(self):
  p=ConservativePlanner(CFG);p.act(CrowdObservation(0,(.55,0),0,(9.2,0),(),((4.,4.),(4.3,4.))))
  for i in range(1,16):p.act(CrowdObservation(i*.15,(.55,0),0,(9.2,0),(),((4.1,4.),)))
  self.assertEqual(len(p.tracks),2)
 def test_motion_interface_contains_only_public_state(self):
  self.assertEqual({f.name for f in dataclasses.fields(MotionObservation)},{'time','robot_xy','robot_speed','goal_xy','obstacles','detections','free_space_cells','yaw','yaw_rate'})
  for name in ['conservative_policy.py','local_motion.py']:
   tree=ast.parse(Path(__file__).with_name(name).read_text())
   for n in ast.walk(tree):
    if isinstance(n,ast.ImportFrom):self.assertNotIn(n.module,['mujoco','crowd_world','physics','run_motion_pilot'])
 def test_rollout_uses_heading_and_turn_rate(self):
  o=MotionObservation(0,(.5,0),.4,(9.2,0),(),(),(),np.pi/2,0.)
  paths,_=rollouts(o,np.array([[.4,0.],[.4,.5]]),np.linspace(.15,1.5,10))
  self.assertAlmostEqual(paths[0,-1,0],.5,places=6);self.assertGreater(paths[0,-1,1],.5);self.assertLess(paths[1,-1,0],.4)
 def test_local_commands_obey_limits(self):
  p=LocalPlanner(CFG);o=MotionObservation(0,(.55,0),0,(9.2,0),((2,-.3,2.4,.3),),(),(),0,0)
  (v,w),d=p.act(o);self.assertGreaterEqual(v,0);self.assertLessEqual(v,.85);self.assertLessEqual(abs(w),.8);self.assertLessEqual(d['risk'],.12)
 def test_identical_public_motion_input_same_action(self):
  a,b=LocalPlanner(CFG),LocalPlanner(CFG)
  for i in range(5):
   o=MotionObservation(i*.15,(.55,0),.1,(9.2,0),(),((4.,3.-i*.1),),(),.05,.02)
   self.assertEqual(a.act(o)[0],b.act(o)[0])
 def test_terminal_rollout_stops_before_passing_goal(self):
  o=MotionObservation(0,(1.,0),0,(1.25,0),(),(),(),0.,0.)
  commands=np.array([[.25,0.]])
  path,_=terminal_rollouts(o,commands,np.linspace(.15,3.,20))
  self.assertLessEqual(path[0,:,0].max(),1.25);self.assertLess(abs(path[0,-1,0]-1.25),.12)
 def test_terminal_has_creep_candidates(self):
  p=LocalPlanner(CFG);o=MotionObservation(0,(8.85,0),0,(9.2,0),(),(),(),0.,0.)
  _,d=p.act(o);self.assertTrue(d['rollout_stops_at_goal']);self.assertTrue(any(0<v<.1 for v in d['action_speeds']));self.assertEqual(d['risk_threshold'],.12)
 def test_physical_turn_uses_wheels(self):
  w=ServoWorld(make_crowd(seed=810));start=w.state()[0].copy()
  for _ in range(1000):w.step((.35,.3))
  xy,_,yaw=w.state();self.assertGreater(yaw,.2);self.assertGreater(xy[1]-start[1],.05)
if __name__=='__main__':unittest.main(verbosity=2)
