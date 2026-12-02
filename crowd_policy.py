"""Observation-only multi-target association and shared speed planner.
Counterfactuals use EXACTLY the same candidate actions and current estimates.
No simulator imports, world IDs, hidden coordinates or behavior labels.
"""
from dataclasses import dataclass
import numpy as np
from scipy.optimize import linear_sum_assignment
from ocnav.observation import PolicyObservation
from ocnav.policies import Planner
from ocnav.geometry import segment_rect, visible

@dataclass(frozen=True,slots=True)
class CrowdObservation:
    time:float
    robot_xy:tuple
    robot_speed:float
    goal_xy:tuple
    obstacles:tuple
    detections:tuple
    free_space_cells:tuple=()

class CrowdPlanner:
    def __init__(self,method,cfg):
        self.method=method;self.cfg=cfg;self.tracks={};self.next_id=1
        self.previous_target=0.;self.previous_time=None
        self.base=Planner(method,cfg)
    def new_track(self):return Planner(self.method,self.cfg)
    def prediction(self,p,single,obs):
        future,weights=p.predict(single)
        if self.method=='A':
            future=(p.track.x[:2]+p.ts[:,None]*p.track.x[2:])[None,:,:];weights=np.ones(1)
        now=p.belief.states[:,:2] if p.belief is not None else future[:,0,:]-p.ts[0]*p.track.x[2:]
        return future,weights,now,{}
    def associate(self,obs):
        ids=list(self.tracks);zs=np.asarray(obs.detections).reshape(-1,2);matches={};used=set()
        if ids and len(zs):
            predicted=[]
            for i in ids:
                tr=self.tracks[i].track;dt=max(0.,obs.time-tr.last_t)
                predicted.append(tr.x[:2]+tr.x[2:]*dt)
            cost=np.linalg.norm(np.array(predicted)[:,None,:]-zs[None,:,:],axis=-1)
            # Match a reacquired detection to prediction, not simulator actor identity.
            for row,col in zip(*linear_sum_assignment(cost)):
                tr=self.tracks[ids[row]].track;gate=min(2.,.65+.25*tr.age(obs.time))
                if cost[row,col]<gate:matches[ids[row]]=tuple(zs[col]);used.add(int(col))
        for j,z in enumerate(zs):
            if j not in used:
                i=self.next_id;self.next_id+=1;self.tracks[i]=self.new_track();matches[i]=tuple(z)
        return matches
    def act(self,obs):
        matches=self.associate(obs);remaining=max(0.,obs.goal_xy[0]-obs.robot_xy[0]-.06)
        cap=min(1.6*remaining,np.sqrt(2*.55*remaining))
        dt=self.cfg['dt'] if self.previous_time is None else obs.time-self.previous_time
        # Same candidate acceleration/goal limits for A/B/C, before scoring.
        actions=np.minimum(self.base.speeds,min(cap,self.previous_target+.55*dt))
        self.base.action_speeds=actions;paths=self.base.candidate_paths(obs)
        risks=[];unconditioned=[];instant=[];reports=[];missing=[]
        radius=self.cfg['robot_radius']+self.cfg['ped_radius']+.10
        for i,p in self.tracks.items():
            single=PolicyObservation(obs.time,obs.robot_xy,obs.robot_speed,obs.goal_xy,obs.obstacles,matches.get(i))
            tr=p.track;tr.update(single)
            if p.belief is not None:p.belief.update(single,tr)
            future,weights,now,diagnostics=self.prediction(p,single,obs)
            distance=np.linalg.norm(paths[:,None,:,:]-future[None,:,:,:],axis=-1)
            hit=distance< (radius+self.cfg['fixed_margin']-.10 if self.method=='A' else radius)
            rr=np.any(hit,axis=-1)@weights;risks.append(rr);unconditioned.append(np.any(hit,axis=-1).mean(axis=1))
            # Diagnostic: same inferred current distribution, no FUTURE human motion.
            instant.append(np.any(np.linalg.norm(paths[:,None,:,:]-now[None,:,None,:],axis=-1)<radius,axis=-1)@weights)
            hidden=i not in matches;missing.append(hidden)
            mean=np.average(future,axis=0,weights=weights)
            current_mean=np.mean(now,axis=0)
            blocked=any(bool(segment_rect(np.array(obs.robot_xy),current_mean,r)) for r in obs.obstacles)
            in_view=bool(visible(obs.robot_xy,np.array([current_mean]),(),self.cfg['sensor_range'],self.cfg['sensor_fov_deg'])[0])
            status='detected' if not hidden else ('map_occluded' if blocked and in_view else 'unobserved')
            faststep=np.sum(hit[-1]*weights[:,None],axis=0)
            idx=int(np.argmax(faststep));future_cov=[np.cov(future[:,j,:].T).tolist() if len(future)>1 else [[0,0],[0,0]] for j in range(len(p.ts))]
            report={'id':i,'detected':not hidden,'miss_age':tr.age(obs.time),'last_observation':list(tr.history[-1]),'estimate':tr.x.tolist(),'covariance':tr.P[:2,:2].tolist(),'status':status,'risk_by_action':rr.tolist(),'future_times':p.ts.tolist(),'future_mean':mean.tolist(),'future_covariance':future_cov,'conflict_time':float(p.ts[idx]),'conflict_xy':mean[idx].tolist(),'fast_risk':float(rr[-1])}
            if p.belief is not None:report.update(p.belief.debug())
            report.update(diagnostics);reports.append(report)
        static=np.zeros(len(actions))
        for rect in obs.obstacles:static=np.maximum(static,segment_rect(np.asarray(obs.robot_xy),paths[:,-1,:],rect,self.cfg['robot_radius']).astype(float))
        mat=np.array(risks) if risks else np.zeros((0,len(actions)))
        # Sum of marginal sampled collision scores, clipped; no independence assumption.
        # Still an uncalibrated score because the motion samples are modelling choices.
        aggregate=np.maximum(static,np.minimum(1.,mat.sum(axis=0)))
        def choose(scores):
            valid=np.flatnonzero(scores<=self.base.risk)
            return int(valid[-1]) if len(valid) else int(np.argmin(scores+1e-4*actions))
        selected=choose(aggregate);target=float(actions[selected])
        no_hidden=np.maximum(static,np.minimum(1.,mat[~np.asarray(missing,bool)].sum(axis=0))) if risks else static
        stationary=np.maximum(static,np.minimum(1.,np.array(instant).sum(axis=0))) if risks else static
        without=float(actions[choose(no_hidden)]);without_future=float(actions[choose(stationary)])
        dominant=max(reports,key=lambda r:r['fast_risk'],default=None)
        hidden_risky=[r for r in reports if not r['detected'] and r['fast_risk']>0]
        mapped=[r for r in reports if r['status']=='map_occluded']
        focus=max(mapped,key=lambda r:r['fast_risk'],default=dominant)
        without_map=np.maximum(static,np.minimum(1.,mat[np.array([r['status']!='map_occluded' for r in reports])].sum(axis=0))) if reports else static
        map_counter=float(actions[choose(without_map)])
        # Attribution is not a claim of the hidden person's real whereabouts.
        evidence=target+.08<map_counter and any(r['fast_risk']>0 for r in mapped) and remaining>1.
        no_depth_scores=np.maximum(static,np.minimum(1.,np.array(unconditioned).sum(axis=0))) if unconditioned else static
        no_depth_target=float(actions[choose(no_depth_scores)])
        state='WAIT' if target<.05 else 'SLOW' if target<.72 else 'GO'
        debug={'state':state,'target_speed':target,'risk':float(aggregate[selected]),'risk_by_action':aggregate.tolist(),'action_speeds':actions.tolist(),'selected_action':selected,'risk_threshold':self.base.risk,'constraint_infeasible':bool(np.all(aggregate>self.base.risk)),'tracks':reports,'detection_count':len(obs.detections),'track_count':len(reports),'counterfactual_without_hidden':without,'counterfactual_without_future_motion':without_future,'counterfactual_without_map_occluded':map_counter,'braking_onset':bool(evidence and target<self.previous_target-.05 and obs.robot_speed>.15),'prediction_braking_evidence':bool(evidence),'focus_track':None if focus is None else focus['id'],'miss_age':0. if focus is None else focus['miss_age'],'estimate':None if focus is None else focus['estimate'],'covariance':None if focus is None else focus['covariance'],'detected':bool(matches),'robot_candidate_fast':paths[-1].tolist(),'robot_candidate_selected':paths[selected].tolist(),'prediction_horizon':self.cfg['horizon'],'counterfactual_without_depth':no_depth_target,'depth_recovery_evidence':bool(target>no_depth_target+.08)}
        if focus:
            for k in ['belief_points','belief_modes','mode_counts']: 
                if k in focus:debug[k]=focus[k]
        self.previous_target=target;self.previous_time=obs.time
        return target,debug
