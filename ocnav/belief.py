"""Persistent, map-constrained motion hypotheses; uses observations only.
Not calibrated probabilities: equal-weight particles encode modelling assumptions.
"""
import numpy as np
from .geometry import segment_rect

class MotionBelief:
    names=('continue','stop','reverse','left','right')
    def __init__(self,cfg):
        self.cfg=cfg;self.rng=np.random.default_rng(713);self.states=None;self.mode=None;self.last_t=None
    def cap_velocity(self,states):
        v=states[:,2:];speed=np.linalg.norm(v,axis=1);v*=np.minimum(1.,1.6/np.maximum(speed,1e-9))[:,None]
    def feasible_start(self,states,obstacles):
        # Project initial noisy hypotheses onto known free space; never query world state.
        for rect in obstacles:
            lo=np.array(rect[:2])-.25;hi=np.array(rect[2:])+.25
            for p in states:
                if np.all(p[:2]>=lo)&np.all(p[:2]<=hi):
                    distances=np.r_[p[:2]-lo,hi-p[:2]];k=int(np.argmin(distances));axis=k%2;p[axis]=(lo[axis]-1e-5) if k<2 else (hi[axis]+1e-5)
    def advance(self,states,mode,dt,obstacles,noise=None):
        old=states[:,:2].copy()
        states[mode==1,2:]*=np.exp(-dt/.20)
        if noise is not None:states[:,2:]+=noise*.22*np.sqrt(dt)
        self.cap_velocity(states);proposed=old+states[:,2:]*dt
        hit=np.zeros(len(states),bool)
        for rect in obstacles:hit|=segment_rect(old,proposed,rect,.25)
        states[:,:2]=np.where(hit[:,None],old,proposed);states[hit,2:]=0
        return states
    def update(self,obs,track):
        dt=0. if self.last_t is None else max(0.,obs.time-self.last_t);self.last_t=obs.time
        if track.x is None:return
        if obs.detection is not None or self.states is None:
            self.states=track.x+self.rng.normal(size=(self.cfg['hypotheses'],4))@np.linalg.cholesky(track.P+np.eye(4)*1e-9).T
            self.mode=np.zeros(len(self.states),int);self.cap_velocity(self.states);self.feasible_start(self.states,obs.obstacles)
            return
        # Hypotheses persist between frames. A motion change can occur once per occlusion,
        # rather than rebuilding imagined positions at the last measurement each frame.
        eligible=self.mode==0
        hazard=1-np.exp(-(.18+track.maneuver_scale())*dt)
        switch=eligible&(self.rng.random(len(self.states))<hazard)
        for i in np.flatnonzero(switch):
            m=int(self.rng.choice([1,2,3,4],p=[.4,.3,.15,.15]));self.mode[i]=m;vx,vy=self.states[i,2:].copy()
            if m==2:self.states[i,2:]=[-vx,-vy]
            elif m==3:self.states[i,2:]=[-vy,vx]
            elif m==4:self.states[i,2:]=[vy,-vx]
        self.advance(self.states,self.mode,dt,obs.obstacles,self.rng.normal(size=(len(self.states),2)))
    def forecast(self,times,obstacles):
        if self.states is None:return None,None
        states=self.states.copy();future=[];previous=0.
        # Fixed quadrature disturbances prevent planner jitter from resampling each action.
        rng=np.random.default_rng(991)
        for t in times:
            self.advance(states,self.mode,t-previous,obstacles,rng.normal(size=(len(states),2)));future.append(states[:,:2].copy());previous=t
        return np.stack(future,axis=1),np.full(len(states),1/len(states))
    def debug(self):
        if self.states is None:return {}
        pts=self.states[:,:2];v=np.mean(self.states[:,2:],axis=0)
        return {'belief_points':pts.tolist(),'belief_modes':self.mode.tolist(),'mode_counts':{name:int(np.sum(self.mode==i)) for i,name in enumerate(self.names)},'estimate':np.r_[pts.mean(axis=0),v].tolist(),'covariance':np.cov(pts.T).tolist(),'belief_type':'persistent_motion_hypotheses','hypothesis_speed_bound':1.6}
