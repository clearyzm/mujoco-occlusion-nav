"""World-only pedestrian scripts. They never enter PolicyObservation."""
from dataclasses import dataclass
import numpy as np

@dataclass
class Scenario:
    layout: str
    behavior: str
    seed: int
    split: str
    obstacles: tuple
    start: tuple
    goal: tuple
    waypoints: np.ndarray
    times: np.ndarray
    sensor_seed: int

    def pedestrian(self,t):
        return np.array([np.interp(t,self.times,self.waypoints[:,k]) for k in (0,1)])

    def public_map(self):
        return tuple(tuple(r) for r in self.obstacles)


def make_scenario(layout='corner',behavior='continue',seed=0,split='development'):
    rng=np.random.default_rng(seed)
    shift={'development':0.,'validation':0.22,'test':0.45}[split]
    cx=3.7+shift+rng.uniform(-.12,.12)
    height={'corner':2.8,'furniture':2.45,'narrow':2.8}[layout]
    obstacles=[(cx,0.72,cx+.72,height)]
    if layout=='corner':obstacles.append((cx,2.55,cx+1.35,2.8))
    if layout=='furniture':obstacles.extend([(7.1,1.4,8.2,2.5),(2.,-2.,3.2,-.9)])
    if layout=='narrow':obstacles.extend([(1.5,-1.35,cx-1.5,-.72),(cx-.4,-1.35,cx+1.1,-.72),(cx+2.2,-1.35,8.,-.72),(6.7,.72,8.,1.35)])
    start=(.55,0.);goal=(9.2,0.)
    # The person starts above the screen's sightline, walks into the geometric
    # shadow and approaches the route. No scheduled visibility toggle is used.
    py=5.3+rng.uniform(-.15,.15)
    exit_x=cx+1.68
    hidden_y=2.7
    speed=rng.uniform(.85,1.15)
    waypoints=[(exit_x,py),(exit_x,hidden_y),(exit_x,-2.8)]
    times=[0.,(py-hidden_y)/speed,(py+2.8)/speed]
    if behavior=='stop':
        hold=.6+rng.uniform(0,1.0)+(0.5 if split=='test' else 0.)
        waypoints.insert(2,waypoints[1]);times.insert(2,times[1]+hold);times[3]+=hold
    if behavior=='reverse':
        hold=1.1 if split=='test' else .001
        waypoints=[(exit_x,py),(exit_x,hidden_y),(exit_x,hidden_y),(exit_x,6.7)]
        times=[0.,(py-hidden_y)/speed,(py-hidden_y)/speed+hold,(py-hidden_y)/speed+hold+(6.7-hidden_y)/speed]
    return Scenario(layout,behavior,seed,split,tuple(obstacles),start,goal,np.array(waypoints,float),np.array(times),seed+50127)
