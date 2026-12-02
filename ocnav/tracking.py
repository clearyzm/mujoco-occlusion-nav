"""Shared CV Kalman filter. Occluded tracks are never deleted on a timer."""
import numpy as np

class Tracker:
    def __init__(self,config):
        self.cfg=config;self.x=None;self.P=None;self.last_seen=None;self.history=[];self.last_t=None

    def update(self,obs):
        dt=0 if self.last_t is None else obs.time-self.last_t
        if self.x is not None:
            F=np.eye(4);F[0,2]=F[1,3]=dt
            G=np.array([[dt*dt/2,0],[0,dt*dt/2],[dt,0],[0,dt]])
            self.x=F@self.x; self.P=F@self.P@F.T+G@G.T*.45**2+np.eye(4)*1e-8
        if obs.detection is not None:
            z=np.array(obs.detection)
            if self.x is None:
                self.x=np.r_[z,0.,0.];self.P=np.diag([self.cfg['detection_sigma']**2,self.cfg['detection_sigma']**2,.6**2,.6**2])
            else:
                H=np.eye(4)[:2];R=np.eye(2)*self.cfg['detection_sigma']**2
                S=H@self.P@H.T+R;K=np.linalg.solve(S,H@self.P).T
                self.x+=K@(z-H@self.x)
                J=np.eye(4)-K@H
                self.P=J@self.P@J.T+K@R@K.T
            self.last_seen=obs.time
            self.history.append((obs.time,*z));self.history=self.history[-12:]
        self.last_t=obs.time

    def age(self,time):return 0. if self.last_seen is None else max(0.,time-self.last_seen)

    def maneuver_scale(self,short=False):
        if short or len(self.history)<5:return .10
        h=np.array(self.history);dt=np.diff(h[:,0]);v=np.diff(h[:,1:],axis=0)/dt[:,None]
        # Changes in recent observed velocities; measurement noise is not treated as certain turning.
        return float(np.clip(np.std(v,axis=0).mean()*.25,.05,.25))
