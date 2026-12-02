"""Speed-sampling MPC-like planner. No simulator import is allowed in this module."""
import numpy as np
from .tracking import Tracker
from .belief import MotionBelief
from .geometry import visible, segment_rect

class Planner:
    def __init__(self,method,config,risk=None):
        self.method=method;self.cfg=config;self.risk=config['risk_threshold'] if risk is None else risk
        self.track=Tracker(config);self.belief=MotionBelief(config) if method=='C' else None;self.previous_target=0.;self.previous_time=None
        self.z=np.random.default_rng(713).normal(size=(config['hypotheses'],4))
        # Fixed common quadrature samples across methods, not simulator randomness.
        self.ts=np.linspace(config['horizon']/config['prediction_steps'],config['horizon'],config['prediction_steps'])
        self.speeds=np.array([0.,.15,.30,.45,.60,.72,.85])*config['max_speed']/.85

    def predict(self,obs):
        tr=self.track;cfg=self.cfg;age=tr.age(obs.time)
        if self.belief is not None:return self.belief.forecast(self.ts,obs.obstacles)
        if tr.x is None:return None,None
        L=np.linalg.cholesky(tr.P+np.eye(4)*1e-9)
        states=tr.x+self.z@L.T
        candidate=self.method.startswith('C')
        if candidate and obs.detection is None:
            scale=tr.maneuver_scale(self.method=='C_short_history')
            age_feature=1.0 if self.method=='C_no_age' else age
            # Conservative extra maneuver hypotheses; grows rather than expires with age.
            mix=min(.45,.10+.12*age_feature)
            n=int(len(states)*mix/3)
            if n:
                # Stop/turn alternatives are rooted in the last measured location, not truth.
                last=np.array(tr.history[-1][1:])
                vel=tr.x[2:].copy()
                states[:n,2:]=0.
                states[:n,:2]=last+self.z[:n,:2]*(.12+scale*age)
                k=min(n,len(states)-n)
                rot=np.array([-vel[1],vel[0]])
                states[n:n+k,2:]=rot+self.z[n:n+k,2:]*scale
                states[n:n+k,:2]=last+states[n:n+k,2:]*age+self.z[n:n+k,:2]*.12
                states[n+k:n+2*k,2:]=-rot+self.z[n+k:n+2*k,2:]*scale
                states[n+k:n+2*k,:2]=last+states[n+k:n+2*k,2:]*age+self.z[n+k:n+2*k,:2]*.12
        weights=np.ones(len(states))/len(states)
        if candidate and self.method!='C_no_visibility' and cfg.get('use_negative_visibility',True) and obs.detection is None:
            can_see=visible(obs.robot_xy,states[:,:2],obs.obstacles,cfg['sensor_range'],cfg['sensor_fov_deg'])
            # P(no detection|visible) uses the known synthetic detector miss probability.
            # Only the current negative observation is used; no false independent temporal accumulation.
            weights*=np.where(can_see,max(cfg['miss_probability'],.01),1.)
            weights/=weights.sum()
        future=states[:,:2,None]+states[:,2:,None]*self.ts
        future=np.transpose(future,(0,2,1))
        # Shared uncertainty growth over planning horizon.
        future+=self.z[:,:2,None].transpose(0,2,1)*(.10*self.ts**1.5)[None,:,None]
        return future,weights

    def candidate_paths(self,obs):
        a=self.cfg['max_accel']; v0=obs.robot_speed
        target=self.action_speeds[:,None]; t=self.ts[None,:]
        change=np.clip(target-v0,-a*t,a*t)
        ramp=np.minimum(t,np.abs(target-v0)/a)
        distance=v0*ramp+.5*np.sign(target-v0)*a*ramp*ramp+target*np.maximum(t-ramp,0)
        return np.stack([obs.robot_xy[0]+distance,np.full_like(distance,obs.robot_xy[1])],axis=-1)

    def act(self,obs):
        self.track.update(obs)
        if self.belief is not None:self.belief.update(obs,self.track)
        remaining=max(0.,obs.goal_xy[0]-obs.robot_xy[0]-.06)
        goal_cap=min(1.6*remaining,np.sqrt(2*.55*remaining))
        self.action_speeds=np.minimum(self.speeds,goal_cap)
        if self.belief is not None:
            dt=self.cfg['dt'] if self.previous_time is None else obs.time-self.previous_time
            self.action_speeds=np.minimum(self.action_speeds,self.previous_target+.55*dt)
        paths=self.candidate_paths(obs)
        future,weights=self.predict(obs)
        risks=np.zeros(len(self.speeds))
        if future is not None:
            if self.method=='A':
                # Fixed margin, CV mean, no uncertainty envelope. Never an arbitrary wait timer.
                human=self.track.x[:2]+self.ts[:,None]*self.track.x[2:]
                distance=np.linalg.norm(paths-human[None,:,:],axis=-1)
                risks=np.any(distance<self.cfg['robot_radius']+self.cfg['ped_radius']+self.cfg['fixed_margin'],axis=1).astype(float)
            else:
                distance=np.linalg.norm(paths[:,None,:,:]-future[None,:,:,:],axis=-1)
                hits=np.any(distance<self.cfg['robot_radius']+self.cfg['ped_radius']+.10,axis=-1)
                risks=hits@weights
        for rect in obs.obstacles:
            hits=segment_rect(np.asarray(obs.robot_xy),paths[:,-1,:],rect,self.cfg['robot_radius'])
            risks=np.where(hits,1.,risks)
        permitted=risks<=self.risk
        if permitted.any():idx=np.where(permitted)[0][-1]
        else:idx=int(np.argmin(risks+1e-4*self.speeds))
        # Evaluate the very command to be executed: no unchecked post-planning speed cap.
        target=float(self.action_speeds[idx])
        self.previous_target=target;self.previous_time=obs.time
        state='WAIT' if target<.05 else ('SLOW' if target<self.cfg['max_speed']*.85 else 'GO')
        estimate=None if self.track.x is None else self.track.x.tolist()
        cov=None if self.track.P is None else self.track.P[:2,:2].tolist()
        debug={'state':state,'target_speed':target,'risk':float(risks[idx]),'risk_by_action':risks.tolist(),'action_speeds':self.action_speeds.tolist(),'selected_action':int(idx),
               'estimate':estimate,'covariance':cov,'miss_age':self.track.age(obs.time),
               'detected':obs.detection is not None,'risk_threshold':self.risk,'constraint_infeasible':not bool(permitted.any())}
        if self.belief is not None:debug.update(self.belief.debug())
        if future is not None:
            debug['hypotheses_now']=(future[:,0,:]).tolist()
            debug['weights']=weights.tolist()
        return target,debug
