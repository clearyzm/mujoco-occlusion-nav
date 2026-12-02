"""Conservative observation-only association; uncertainty is not identity evidence."""
import numpy as np
from refined_policy import RefinedPlanner,gated_assignment

class ConservativePlanner(RefinedPlanner):
 def __init__(self,cfg):super().__init__('E',cfg);self.rejected_ambiguous=0
 def associate(self,obs):
  ids=list(self.tracks);zs=np.array(obs.detections).reshape(-1,2);matches={};used=set();self.assignment_log=[]
  if ids and len(zs):
   cost=np.full((len(ids),len(zs)),1e6);allowed=np.zeros_like(cost,bool)
   for row,i in enumerate(ids):
    tr=self.tracks[i].track;dt=max(0.,obs.time-tr.last_t);age=tr.age(obs.time)
    mu=tr.x[:2]+dt*tr.x[2:];F=np.eye(4);F[0,2]=F[1,3]=dt;S=(F@tr.P@F.T)[:2,:2]+np.eye(2)*.0325
    delta=zs-mu;distance=np.linalg.norm(delta,axis=1);mahal=np.einsum('ni,ij,nj->n',delta,np.linalg.inv(S),delta)
    # Growing uncertainty must not allow arbitrary distant identity reassignment.
    # No shortcut across the entire last-observation-to-prediction segment.
    gate=min(1.10,.65+.15*age)
    cost[row]=np.sqrt(np.maximum(mahal,0))+.35*distance+.10*min(age,10)
    allowed[row]=(mahal<9)&(distance<gate)
   # Global assignment retains a recent consistent match even if broad, stale
   # tracks overlap it. Rejecting every ambiguity would create a duplicate on
   # every subsequent frame. The fixed distance cap blocks weak long-gap links.
   for row,col in gated_assignment(cost,allowed,unmatched=3.5):
    i=ids[row];matches[i]=tuple(zs[col]);used.add(col);self.assignment_log.append({'track':i,'detection_index':col,'cost':float(cost[row,col])})
  for j,z in enumerate(zs):
   if j not in used:
    i=self.next_id;self.next_id+=1;self.tracks[i]=self.new_track();matches[i]=tuple(z);self.assignment_log.append({'track':i,'detection_index':j,'cost':None,'new':True})
  return matches
 def act(self,obs):
  action,debug=super().act(obs);debug['ambiguous_rejections_total']=self.rejected_ambiguous;return action,debug
