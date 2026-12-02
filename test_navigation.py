import unittest
import numpy as np
from physics import CONFIG,simulate
from ocnav.observation import PolicyObservation
from ocnav.policies import Planner
from ocnav.scenarios import make_scenario
from ocnav.belief import MotionBelief
from ocnav.geometry import segment_rect

class NavigationChecks(unittest.TestCase):
 def obs(self,t,z):return PolicyObservation(t,(.55,0),.4,(9.2,0),(),z)
 def initialized(self):
  p=Planner('C',CONFIG)
  for i in range(8):p.act(self.obs(i*.15,(5.,5.-i*.15)))
  return p
 def test_persistent_speed_bounded_motion(self):
  p=self.initialized();old=p.belief.states[:,:2].copy()
  for i in range(8,35):
   p.act(self.obs(i*.15,None));new=p.belief.states[:,:2].copy()
   self.assertLessEqual(np.linalg.norm(new-old,axis=1).max(),1.6*.15+1e-8);old=new
  self.assertGreater(p.belief.debug()['mode_counts']['reverse'],0)
 def test_long_gap_retains_all_hypotheses(self):
  p=self.initialized()
  for i in range(8,100):p.act(self.obs(i*.15,None))
  self.assertEqual(len(p.belief.states),CONFIG['hypotheses']);self.assertIsNotNone(p.track.x)
 def test_forecast_does_not_move_current_belief(self):
  p=self.initialized();old=p.belief.states.copy();p.belief.forecast(p.ts,());np.testing.assert_array_equal(old,p.belief.states)
 def test_wall_constraint_applies_to_future(self):
  b=MotionBelief(CONFIG);b.states=np.tile([0.,0.,1.,0.],(96,1));b.mode=np.zeros(96,int)
  f,_=b.forecast(np.arange(.15,3,.15),((1.,-2.,1.5,2.),));self.assertLess(f[:,:,0].max(),.751)
 def test_command_and_scored_candidate_are_identical(self):
  p=Planner('C',CONFIG)
  for i in range(35):
   target,d=p.act(self.obs(i*.15,(5.,5.-i*.15) if i<8 else None))
   self.assertEqual(target,d['action_speeds'][d['selected_action']]);self.assertEqual(d['risk'],d['risk_by_action'][d['selected_action']])
 def test_same_observation_same_decision(self):
  a,b=Planner('C',CONFIG),Planner('C',CONFIG)
  for i in range(20):
   obs=self.obs(i*.15,(5,5-i*.15) if i<8 else None);self.assertEqual(a.act(obs),b.act(obs))
 def test_physics_goal_requires_settling(self):
  r,_=simulate(make_scenario('corner','continue',410,'validation'),'C')
  self.assertTrue(r['metrics']['success']);self.assertLess(r['metrics']['terminal_speed_mps'],.04);self.assertGreaterEqual(r['metrics']['settled_duration_s'],.45-1e-8)
if __name__=='__main__':unittest.main(verbosity=2)
