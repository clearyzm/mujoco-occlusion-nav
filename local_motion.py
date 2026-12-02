"""Experimental unicycle velocity/turn-rate sampling using public observations only."""
from dataclasses import dataclass
from static_route import astar_route
import numpy as np
from crowd_policy import CrowdObservation
from conservative_policy import ConservativePlanner
from ocnav.observation import PolicyObservation
from ocnav.geometry import segment_rect

@dataclass(frozen=True,slots=True)
class MotionObservation(CrowdObservation):
 yaw:float=0.
 yaw_rate:float=0.

def rollouts(obs,commands,ts,accel=.55,angular_accel=1.2):
 n=len(commands);xy=np.tile(obs.robot_xy,(n,1)).astype(float);theta=np.full(n,obs.yaw,dtype=float);v=np.full(n,obs.robot_speed,dtype=float);w=np.full(n,obs.yaw_rate,dtype=float);out=[];last=0.
 for t in ts:
  for _ in range(3):
   dt=(t-last)/3;v+=np.clip(commands[:,0]-v,-accel*dt,accel*dt);w+=np.clip(commands[:,1]-w,-angular_accel*dt,angular_accel*dt);mid=theta+.5*w*dt;xy+=v[:,None]*np.stack([np.cos(mid),np.sin(mid)],axis=1)*dt;theta+=w*dt
  last=t;out.append(xy.copy())
 return np.stack(out,axis=1),theta

def terminal_rollouts(obs,commands,ts,accel=.8,angular_accel=1.2):
 """First control interval matches the candidate. Later intervals slow/stop at
 the known goal; they do not assume continuing through it for the full horizon.
 No human state or future observation enters this rollout.
 """
 n=len(commands);xy=np.tile(obs.robot_xy,(n,1)).astype(float);theta=np.full(n,obs.yaw,dtype=float);v=np.full(n,obs.robot_speed,dtype=float);w=np.full(n,obs.yaw_rate,dtype=float);goal=np.array(obs.goal_xy);out=[];last=0.
 active=(commands[:,0]>0)|(np.abs(commands[:,1])>1e-8)
 for t in ts:
  for sub in range(3):
   dt=(t-last)/3;elapsed=last+sub*dt;delta=goal-xy;dist=np.linalg.norm(delta,axis=1);angle=(np.arctan2(delta[:,1],delta[:,0])-theta+np.pi)%(2*np.pi)-np.pi
   target_v=np.minimum(commands[:,0],np.maximum(0.,1.2*(dist-.06)));target_v=np.where((np.abs(angle)<.45)&(dist>=.09),target_v,0.)
   target_w=np.where(active&(dist>=.09),np.clip(2.*angle,-.8,.8),0.)
   if elapsed<.15-1e-9:target_v=commands[:,0];target_w=commands[:,1]
   v+=np.clip(target_v-v,-accel*dt,accel*dt);w+=np.clip(target_w-w,-angular_accel*dt,angular_accel*dt)
   mid=theta+.5*w*dt;xy+=v[:,None]*np.stack([np.cos(mid),np.sin(mid)],axis=1)*dt;theta+=w*dt
  last=t;out.append(xy.copy())
 return np.stack(out,axis=1),theta

class LocalPlanner(ConservativePlanner):
 def __init__(self,cfg):super().__init__(cfg);self.previous_omega=0.;self.route=None
 def act(self,obs):
  _,debug=super().act(obs) # measurement association and belief update only
  if self.route is None:self.route=astar_route(obs.robot_xy,obs.goal_xy,obs.obstacles)
  goal=np.array(obs.goal_xy);delta=goal-np.array(obs.robot_xy);distance=np.linalg.norm(delta)
  cap=min(.85,max(0.,1.4*(distance-.035)))
  speeds=np.unique(np.minimum([0.,.18,.35,.55,.72,.85],cap))
  angle=(np.arctan2(delta[1],delta[0])-obs.yaw+np.pi)%(2*np.pi)-np.pi
  omegas=np.unique(np.clip([-.8,-.5,-.25,0.,.25,.5,.8,1.4*angle],-.8,.8))
  commands=np.array([(v,w) for v in speeds for w in omegas])
  if distance<.6:
   desired_w=float(np.clip(2.*angle,-.8,.8));desired_v=min(.25,max(0.,1.2*(distance-.06))) if abs(angle)<.45 else 0.
   if distance<.09:desired_v=desired_w=0.
   approach_speeds=sorted(set(float(min(v,desired_v)) for v in [.25,.20,.15,.10,.06,.03]),reverse=True)
   commands=np.array([(v,desired_w) for v in approach_speeds]+[(0.,desired_w),(0.,0.)])
  paths,headings=(terminal_rollouts if distance<.6 else rollouts)(obs,commands,self.base.ts,accel=self.cfg['max_accel'])
  risks=[];raw=[];mapped=[];reports=debug['tracks'];radius=self.cfg['robot_radius']+self.cfg['ped_radius']+.10
  for q in reports:
   p=self.tracks[q['id']];single=PolicyObservation(obs.time,obs.robot_xy,obs.robot_speed,obs.goal_xy,obs.obstacles,tuple(q['last_observation'][1:]) if q['detected'] else None)
   future,weights,now,_=self.prediction(p,single,obs);hit=np.any(np.linalg.norm(paths[:,None,:,:]-future[None,:,:,:],axis=-1)<radius,axis=-1);rr=hit@weights
   risks.append(rr);raw.append(hit.mean(axis=1))
   mu=np.mean(now,axis=0);a=(np.arctan2(mu[1]-obs.robot_xy[1],mu[0]-obs.robot_xy[0])-obs.yaw+np.pi)%(2*np.pi)-np.pi
   blocked=any(bool(segment_rect(np.array(obs.robot_xy),mu,r)) for r in obs.obstacles)
   q['status']='detected' if q['detected'] else 'map_occluded' if blocked and abs(a)<np.deg2rad(self.cfg['sensor_fov_deg']/2) else 'unobserved';mapped.append(q['status']=='map_occluded');q['risk_by_action']=rr.tolist();q['fast_risk']=float(rr.max())
  static=np.zeros(len(commands));starts=np.concatenate([np.tile(np.array(obs.robot_xy),(len(commands),1,1)),paths[:,:-1,:]],axis=1)
  for rect in obs.obstacles:
   static=np.maximum(static,np.any(segment_rect(starts,paths,rect,self.cfg['robot_radius']+.06),axis=1))
  # Known work area bounds; furniture is explicitly included in the supplied map.
  static=np.maximum(static,np.any((paths[:,:,0]<.1)|(paths[:,:,0]>10.2)|(paths[:,:,1]<-2.0)|(paths[:,:,1]>6.5),axis=1))
  mat=np.array(risks) if risks else np.zeros((0,len(commands)));risk=np.maximum(static,np.minimum(1,mat.sum(axis=0)))
  end=paths[:,-1,:];goal_error=np.linalg.norm(end-goal,axis=1)
  desired=np.arctan2(goal[1]-end[:,1],goal[0]-end[:,0]);heading=np.abs((headings-desired+np.pi)%(2*np.pi)-np.pi)
  distances=np.linalg.norm(end[:,None,:]-self.route[None,:,:],axis=-1);nearest=np.argmin(distances,axis=1);remaining=np.r_[np.cumsum(np.linalg.norm(np.diff(self.route,axis=0),axis=1)[::-1])[::-1],0.]
  tangent=self.route[np.minimum(nearest+2,len(self.route)-1)]-self.route[np.maximum(nearest-1,0)]
  alignment=np.abs((headings-np.arctan2(tangent[:,1],tangent[:,0])+np.pi)%(2*np.pi)-np.pi)
  cost=remaining[nearest]+2.*distances[np.arange(len(end)),nearest]+.16*alignment+.025*np.abs(commands[:,1])+.025*np.abs(commands[:,1]-self.previous_omega)
  if distance<.6:cost=goal_error+.10*heading+.04*np.abs(commands[:,1])
  def choose(scores):
   valid=np.flatnonzero(scores<=self.base.risk)
   if len(valid):return int(valid[0]) if distance<.6 else int(valid[np.argmin(cost[valid])])
   # No feasible candidate: explicitly brake, rather than claim a safe command.
   stops=np.flatnonzero(commands[:,0]==0);return int(stops[np.argmin(scores[stops]+.001*np.abs(commands[stops,1]))])
  idx=choose(risk);target,omega=map(float,commands[idx]);without=np.maximum(static,np.minimum(1,mat[~np.array(mapped,bool)].sum(axis=0))) if risks else static
  no_depth=np.maximum(static,np.minimum(1,np.array(raw).sum(axis=0))) if raw else static
  ci=choose(without);di=choose(no_depth);focus=max([q for q in reports if q['status']=='map_occluded'],key=lambda q:q['fast_risk'],default=max(reports,key=lambda q:q['fast_risk'],default=None))
  debug.update(variant='L',state='WAIT' if target<.05 else 'TURN' if abs(omega)>.15 else 'GO',target_speed=target,target_omega=omega,risk=float(risk[idx]),risk_by_action=risk.tolist(),action_speeds=commands[:,0].tolist(),action_omegas=commands[:,1].tolist(),selected_action=idx,constraint_infeasible=bool(np.all(risk>self.base.risk)),counterfactual_without_map_occluded=float(commands[ci,0]),counterfactual_without_hidden=float(commands[ci,0]),counterfactual_without_future_motion=None,counterfactual_without_depth=float(commands[di,0]),prediction_braking_evidence=bool(target+.08<commands[ci,0]),depth_recovery_evidence=bool(target>commands[di,0]+.08),robot_candidate_selected=paths[idx].tolist(),robot_candidate_fast=paths[ci].tolist(),local_candidate_paths=paths[::max(1,len(paths)//9)].tolist(),focus_track=focus['id'] if focus else None,planner='experimental_unicycle_rollout',terminal_approach=bool(distance<.6),rollout_stops_at_goal=bool(distance<.6),global_route=self.route.tolist(),map_assumption='known partitions, table/chair conservative footprints and work bounds',same_frame_counterfactual_action=commands[ci].tolist())
  self.previous_target=target;self.previous_omega=omega
  return (target,omega),debug
