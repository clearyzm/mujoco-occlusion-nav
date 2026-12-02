import unittest,inspect
import numpy as np
from crowd_policy import CrowdObservation,CrowdPlanner
from refined_policy import RefinedPlanner,ReacquisitionTracker,gated_assignment
from depth_evidence import free_cells,lookup_free
from vision import Calibration
from ocnav.observation import PolicyObservation
from crowd_world import CFG

class RefinementChecks(unittest.TestCase):
 def obs(self,t,z=(),cells=()):return CrowdObservation(t,(.55,0.),.4,(9.2,0.),((2.,.8,2.5,2.),),tuple(z),tuple(cells))
 def test_gate_before_global_assignment(self):
  # Old raw minimum assignment chooses diagonal then drops forbidden row 1 / col 1.
  cost=np.array([[.1,.2],[.2,.1]]);allowed=np.array([[1,1],[1,0]],bool)
  self.assertEqual(set(gated_assignment(cost,allowed)),{(0,1),(1,0)})
 def test_dummy_allows_unmatched(self):
  self.assertEqual(gated_assignment(np.array([[.1,1.]]),np.array([[0,0]],bool)),[])
 def test_depth_requires_valid_farther_surface(self):
  cal=Calibration(160,120,90,np.array([0.,0.,1.14]),np.array([[0,0,-1],[-1,0,0],[0,1,0]]))
  near=free_cells(np.full((120,160),2.),cal);far=free_cells(np.full((120,160),8.),cal)
  self.assertFalse(lookup_free([[3,0]],near)[0]);self.assertTrue(lookup_free([[3,0]],far)[0]);self.assertEqual(free_cells(np.zeros((120,160)),cal),())
  excluded=free_cells(np.full((120,160),8.),cal,[(3.,0.)]);self.assertFalse(lookup_free([[3,0]],excluded)[0])
 def test_missing_tracks_never_age_expire(self):
  p=RefinedPlanner('D',CFG);p.act(self.obs(0,((4.,2.),)))
  for k in range(1,70):_,d=p.act(self.obs(k*.15))
  self.assertEqual(len(p.tracks),1);self.assertGreater(d['tracks'][0]['miss_age'],10)
 def test_depth_weight_only_current_frame(self):
  p=RefinedPlanner('D',CFG);p.act(self.obs(0,((4.,2.),)))
  cells=tuple((i,j) for i in range(-100,101) for j in range(-100,101))
  _,d=p.act(self.obs(.15,cells=cells));self.assertAlmostEqual(d['tracks'][0]['retained_risk_mass'],.05)
  _,d=p.act(self.obs(.3));self.assertAlmostEqual(d['tracks'][0]['retained_risk_mass'],1.)
 def test_no_depth_ablation(self):
  p=RefinedPlanner('D_no_depth',CFG);p.act(self.obs(0,((4.,2.),)))
  _,d=p.act(self.obs(.15,cells=tuple((i,j) for i in range(30) for j in range(30))))
  self.assertAlmostEqual(d['tracks'][0]['retained_risk_mass'],1.)
 def test_reacquisition_rebuilds_history(self):
  tr=ReacquisitionTracker(CFG)
  for t,z in [(0,(4.,3.)),(.15,(4.,2.85)),(.3,None),(2.,(4.,2.6))]:tr.update(PolicyObservation(t,(0,0),0,(9,0),(),z))
  self.assertTrue(tr.just_reacquired);self.assertEqual(len(tr.history),1);self.assertAlmostEqual(tr.P[2,2],.25)
 def test_identical_public_input_identical_actions(self):
  a=RefinedPlanner('D',CFG);b=RefinedPlanner('D',CFG)
  for k in range(30):
   o=self.obs(k*.15,((4.,3.-k*.1),(7.,-2.+k*.1)) if k<8 else ())
   u,d=a.act(o);v,e=b.act(o);self.assertEqual(d,e);self.assertEqual(u,v);self.assertEqual(u,d['action_speeds'][d['selected_action']])
 def test_interface_no_truth(self):
  import refined_policy,depth_evidence
  self.assertEqual(set(CrowdObservation.__dataclass_fields__),{'time','robot_xy','robot_speed','goal_xy','obstacles','detections','free_space_cells'})
  for mod in [refined_policy,depth_evidence]:self.assertNotIn('import mujoco',inspect.getsource(mod));self.assertNotIn('truth[',inspect.getsource(mod))
if __name__=='__main__':unittest.main(verbosity=2)
