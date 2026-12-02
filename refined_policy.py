"""B-derived observation-conditioned predictor. Pure public observation interface.
Gate BEFORE assignment; retain unmatched alternatives; never delete hidden tracks
by age. A current depth observation can discount contradicted position samples.
"""
import numpy as np
from scipy.optimize import linear_sum_assignment
from crowd_policy import CrowdPlanner
from ocnav.policies import Planner
from ocnav.tracking import Tracker
from depth_evidence import lookup_free

def gated_assignment(cost,allowed,unmatched=4.5):
 if not cost.size:return []
 n,m=cost.shape
 # Each existing track may choose its own dummy instead of consuming a detection.
 matrix=np.full((n,m+n),1e6);matrix[:,:m]=np.where(allowed,cost,1e6)
 for i in range(n):matrix[i,m+i]=unmatched
 row,col=linear_sum_assignment(matrix)
 return [(int(i),int(j)) for i,j in zip(row,col) if j<m and allowed[i,j] and matrix[i,j]<unmatched]

class ReacquisitionTracker(Tracker):
 def __init__(self,cfg):super().__init__(cfg);self.reacquisitions=0;self.just_reacquired=False
 def update(self,obs):
  gap=0 if self.last_seen is None else obs.time-self.last_seen
  old=None if not self.history else np.array(self.history[-1][1:]);self.just_reacquired=False
  super().update(obs)
  if obs.detection is not None and old is not None and gap>1.0:
   # Long-gap displacement is only an average velocity. Reset overconfident
   # velocity and cross covariance; fresh observations then rebuild local motion.
   v=(np.array(obs.detection)-old)/gap;speed=np.linalg.norm(v)
   self.x[2:]=v*min(1.,1.6/max(speed,1e-9));self.P[2:,2:]=np.eye(2)*.5**2
   self.P[:2,2:]=0;self.P[2:,:2]=0;self.history=self.history[-1:]
   self.reacquisitions+=1;self.just_reacquired=True

class RefinedPlanner(CrowdPlanner):
 def __init__(self,method,cfg):
  super().__init__('B',cfg);self.variant=method;self.assignment_log=[]
 def new_track(self):
  p=Planner('B',self.cfg)
  if self.variant!='D_old_assoc':p.track=ReacquisitionTracker(self.cfg)
  return p
 def associate(self,obs):
  if self.variant=='D_old_assoc':return super().associate(obs)
  ids=list(self.tracks);zs=np.array(obs.detections).reshape(-1,2);matches={};used=set();self.assignment_log=[]
  if ids and len(zs):
   cost=np.full((len(ids),len(zs)),1e6);allowed=np.zeros_like(cost,bool)
   for row,i in enumerate(ids):
    tr=self.tracks[i].track;dt=max(0.,obs.time-tr.last_t);age=tr.age(obs.time)
    mu=tr.x[:2]+dt*tr.x[2:];F=np.eye(4);F[0,2]=F[1,3]=dt;S=(F@tr.P@F.T)[:2,:2]+np.eye(2)*(.1**2+.15**2)
    delta=zs-mu;mahal=np.einsum('ni,ij,nj->n',delta,np.linalg.inv(S),delta)
    # Age increases positional alternatives, but does not expire a track.
    distance=np.linalg.norm(delta,axis=1);gate=min(2.2,.65+.35*age)
    cost[row]=np.sqrt(np.maximum(mahal,0))+.08*min(age,10)
    allowed[row]=(mahal<16)&(distance<gate)
    if age>1.:
     anchor=np.array(tr.history[-1][1:]);anchors=anchor[None,:]+np.linspace(0,1,5)[:,None]*(mu-anchor)
     stopped=np.linalg.norm(zs[:,None,:]-anchors[None,:,:],axis=-1).min(axis=1)
     anchor_cost=1.5+stopped/(.25+.08*min(age,5))+.08*min(age,10)
     allowed[row] |= stopped<.65
     cost[row]=np.minimum(cost[row],anchor_cost)
   for row,col in gated_assignment(cost,allowed):
    i=ids[row];matches[i]=tuple(zs[col]);used.add(col);self.assignment_log.append({'track':i,'detection_index':col,'cost':float(cost[row,col])})
  for j,z in enumerate(zs):
   if j not in used:
    i=self.next_id;self.next_id+=1;self.tracks[i]=self.new_track();matches[i]=tuple(z)
    self.assignment_log.append({'track':i,'detection_index':j,'cost':None,'new':True})
  return matches
 def prediction(self,p,single,obs):
  # Same CV model, quadrature samples and planner horizon as B.
  future,weights=p.predict(single);now=future[:,0,:]-p.ts[0]*p.track.x[2:]
  # Exact current Gaussian samples, before future process noise.
  L=np.linalg.cholesky(p.track.P+np.eye(4)*1e-9);states=p.track.x+p.z@L.T;now=states[:,:2]
  clear=lookup_free(now,obs.free_space_cells) if single.detection is None else np.zeros(len(now),bool)
  raw=weights.copy()
  if self.variant!='D_no_depth':weights=weights*np.where(clear,.05,1.)
  # Non-normalized risk quadrature intentionally discounts contradicted samples;
  # this is a modelling score, NOT calibrated existence/collision probability.
  # Only this frame is used, so correlated frames do not compound the discount.
  diag={'depth_cleared_fraction':float(raw@clear),'depth_conditioning_applied':self.variant!='D_no_depth','retained_risk_mass':float(weights.sum()),'reacquired_now':getattr(p.track,'just_reacquired',False),'reacquisitions':getattr(p.track,'reacquisitions',0),'current_samples':now[::4].tolist()}
  return future,weights,now,diag
 def act(self,obs):
  action,debug=super().act(obs)
  debug['variant']=self.variant;debug['assignment']=self.assignment_log;debug['free_space_cell_count']=len(obs.free_space_cells)
  return action,debug
