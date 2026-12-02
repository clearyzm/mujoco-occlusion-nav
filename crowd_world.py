"""MuJoCo world / independent evaluator only. Actor scripts never enter control."""
import math,json,time
from dataclasses import dataclass
from pathlib import Path
import numpy as np
import mujoco
from model import model_xml
from physics import PhysicalWorld,CONFIG as BASE
from ocnav.scenarios import Scenario
from ocnav.geometry import swept_clearance,point_rect_clearance
from crowd_policy import CrowdObservation,CrowdPlanner
from crowd_sensor import CrowdSensor
from refined_policy import RefinedPlanner
from conservative_policy import ConservativePlanner
from local_motion import LocalPlanner,MotionObservation

CFG={**BASE,'horizon':3.,'prediction_steps':20,'max_time':30.,'version':'crowd-v8'}
@dataclass
class CrowdScenario(Scenario):
 paths:list=None
 def people(self,t):return np.array([[np.interp(t,ts,ps[:,k]) for k in (0,1)] for ts,ps in self.paths])
 def pedestrian(self,t):return self.people(t)[0]

def make_crowd(behavior='continue',seed=620,split='development'):
 rng=np.random.default_rng(seed);dx=rng.uniform(-.10,.10)+(0.16 if split=='test' else 0.)
 paths=[]
 def add(ts,pts):paths.append((np.array(ts,float),np.array(pts,float)))
 x=4.95+dx;speed=rng.uniform(.85,.98);t=(5.4-2.6)/speed
 if behavior=='continue':add([0,t,t+5.5/speed],[(x,5.4),(x,2.6),(x,-2.9)])
 elif behavior=='stop':add([0,t,t+2.1,t+2.1+5.5/speed],[(x,5.4),(x,2.6),(x,2.6),(x,-2.9)])
 else:add([0,t,t+.7,t+.7+4/speed],[(x,5.4),(x,2.6),(x,2.6),(x,6.6)])
 # Independent arrivals from both sides and patrons moving around the dining area.
 add([0,1.3,9.3],[(6.0+dx,5.1),(6.0+dx,5.1),(6.0+dx,-2.7)])
 add([0,2.8,10.8],[(7.15+dx,-2.9),(7.15+dx,-2.9),(7.15+dx,5.4)])
 add([0,2.,7.,15.],[(2.0,5.8),(2.0,5.8),(6.9,5.8),(9.1,5.8)])
 add([0,4,12,22],[(9.5,3.2),(9.5,3.2),(8.8,5.8),(3.2,5.8)])
 add([0,3,12,23],[(3.1,-2.6),(3.1,-2.6),(5.7,-2.6),(5.7,-2.6)])
 add([0,2,9,20],[(.6,2.5),(.6,2.5),(2.6,3.0),(2.6,3.0)])
 add([0,3,11,20],[(9.3,1.6),(9.3,1.6),(9.3,4.0),(9.3,4.0)])
 obstacles=((3.35+dx,.78,4.05+dx,2.6),(6.55+dx,1.0,6.95+dx,2.75),(2.,-1.5,3.2,-.9))
 return CrowdScenario('crowd',behavior,seed,split,obstacles,(.55,0.),(9.2,0.),paths[0][1],paths[0][0],seed+50127,paths)

class CrowdWorld(PhysicalWorld):
 def __init__(self,s):
  xml=model_xml(s);extra=[]
  for i,xy in enumerate(s.people(0)[1:],1):
   extra.append(f'<body name="pedestrian_{i}" mocap="true" pos="{xy[0]} {xy[1]} 0"><geom type="capsule" fromto="0 0 .30 0 0 1.35" size=".25" rgba=".43 .60 .60 1" group="2"/><geom type="sphere" pos="0 0 1.65" size=".15" rgba=".78 .61 .45 1" group="2"/></body>')
  self.xml=xml.replace('</worldbody>',''.join(extra)+'</worldbody>');self.scenario=s
  self.model=mujoco.MjModel.from_xml_string(self.xml);self.data=mujoco.MjData(self.model);self.robot=self.model.body('robot').id
  self.people_ids=[self.model.body('pedestrian' if i==0 else f'pedestrian_{i}').id for i in range(8)];self.person=self.people_ids[0]
  self.robot_geoms={i for i in range(self.model.ngeom) if self.model.geom_group[i]==0};self.world_geoms={i for i in range(self.model.ngeom) if self.model.geom_group[i] in [1,2]}
  for _ in range(200):mujoco.mj_step(self.model,self.data)
  self.data.time=0.;self.command_speed=0.;mujoco.mj_forward(self.model,self.data)
 def step(self,target):
  h=self.model.opt.timestep;self.command_speed+=float(np.clip(target-self.command_speed,-CFG['max_accel']*h,CFG['max_accel']*h))
  xy,_,yaw=self.state();omega=float(np.clip(-3*yaw-1.8*xy[1],-.8,.8));self.data.ctrl[:]=[(self.command_speed-.235*omega)/.1,(self.command_speed+.235*omega)/.1]
  self.data.mocap_pos[:,:2]=self.scenario.people(self.data.time+h);mujoco.mj_step(self.model,self.data)
 def reasons(self):
  xy,_,yaw=self.state();out=[]
  for actor in self.people_ids:
   v=self.data.xpos[actor,:2]-xy
   if np.linalg.norm(v)>9:out.append('out_of_range');continue
   angle=(math.atan2(v[1],v[0])-yaw+math.pi)%(2*math.pi)-math.pi
   if abs(angle)>math.radians(CFG['sensor_fov_deg']/2):out.append('out_of_fov');continue
   origin=np.r_[xy,1.14];direction=self.data.xpos[actor].copy()+np.array([0,0,1.14])-origin;direction/=np.linalg.norm(direction);geom=np.array([-1],np.int32)
   mujoco.mj_ray(self.model,self.data,origin,direction,np.array([0,1,1,0,0,0],np.uint8),True,self.robot,geom)
   out.append('visible' if geom[0]>=0 and self.model.geom_bodyid[geom[0]]==actor else 'geometric_occlusion')
  return out

class MovingWorld(CrowdWorld):
 def __init__(self,s):super().__init__(s);self.command_omega=0.
 def state(self):
  xy,_,yaw=super().state();return xy,max(0.,float(self.data.qvel[0]*math.cos(yaw)+self.data.qvel[1]*math.sin(yaw))),yaw
 def step(self,target):
  v,omega=target;h=self.model.opt.timestep
  self.command_speed+=float(np.clip(v-self.command_speed,-CFG['max_accel']*h,CFG['max_accel']*h));self.command_omega+=float(np.clip(omega-self.command_omega,-1.2*h,1.2*h))
  self.data.ctrl[:]=[(self.command_speed-.235*self.command_omega)/.1,(self.command_speed+.235*self.command_omega)/.1]
  self.data.mocap_pos[:,:2]=self.scenario.people(self.data.time+h);mujoco.mj_step(self.model,self.data)

def declared_furniture_map(s):
 rows=list(s.public_map())
 for x,y in [(1.4,4.2),(8.1,4.1),(1.2,-2.8),(8.7,-2.8)]:
  rows.append((x-.66,y-.66,x+.66,y+.66))
  for sign in [-1,1]:
   yy=y+sign*.83;rows.append((x-.24,yy-.24,x+.24,yy+.24))
 return tuple(rows)

def simulate_crowd(s,method='C',max_time=30):
 w=MovingWorld(s) if method=='L' else CrowdWorld(s);sensor=CrowdSensor(w.model);p=LocalPlanner(CFG) if method=='L' else ConservativePlanner(CFG) if method=='E' else (RefinedPlanner(method,CFG) if method.startswith('D') else CrowdPlanner(method,CFG));dt=CFG['dt'];h=w.model.opt.timestep
 frames=[];waiting=path=0.;minimum=10.;near_events=0;was_near=False;settled=0.;collision=success=False;contacts=[];computes=[];seen=np.zeros(8,bool);occluded=np.zeros(8,bool);reacquired=np.zeros(8,bool)
 for k in range(math.ceil(max_time/dt)):
  xy,speed,yaw=w.state();det=sensor.observe(w.data);truth=w.data.xpos[w.people_ids,:2].copy();reasons=w.reasons()
  # Evaluation-only matching of actual pixel detections to truth for observation coverage.
  observed=np.array([any(np.linalg.norm(np.array(z)-point)<.5 for z in det) for point in truth]);reacquired|=observed&occluded;seen|=observed;occluded|=seen&np.array([r=='geometric_occlusion' for r in reasons])
  obs=MotionObservation(float(w.data.time),tuple(xy),speed,s.goal,declared_furniture_map(s),det,sensor.free_cells,yaw,float(w.data.qvel[5])) if method=='L' else CrowdObservation(float(w.data.time),tuple(xy),speed,s.goal,s.public_map(),det,sensor.free_cells)
  tic=time.perf_counter();target,debug=p.act(obs);computes.append(time.perf_counter()-tic)
  f={'time':float(w.data.time),'robot':xy.tolist(),'speed':speed,'detection':list(det[0]) if det else None,'detections':[list(z) for z in det],'free_space_cells':sensor.free_cells,'policy':debug,'physics':{'engine':'MuJoCo','yaw':yaw,'yaw_rate':float(w.data.qvel[5])},'vision':sensor.last,'truth':{'pedestrian':truth[0].tolist(),'pedestrians':truth.tolist(),'visibility_reason':reasons[0],'visibility_reasons':reasons,'observed_by_pixels':observed.tolist()}}
  low=10.
  for _ in range(round(dt/h)):
   old,_,_=w.state();before=w.data.xpos[w.people_ids,:2].copy();w.step(target);new,v,_=w.state();after=w.data.xpos[w.people_ids,:2]
   waiting+=h if v<CFG['wait_speed'] else 0;path+=float(np.linalg.norm(new-old))
   clear=min(swept_clearance(old,new,a,b,CFG['robot_radius']+CFG['ped_radius']) for a,b in zip(before,after))
   for rect in obs.obstacles:clear=min(clear,point_rect_clearance(new,rect,CFG['robot_radius']))
   low=min(low,clear);touch=w.contacts()
   if touch:collision=True;contacts.extend(touch);break
  minimum=min(minimum,low);near_events+=int(low<.2 and not was_near);was_near=low<.2;f['interval_min_clearance']=low;frames.append(f)
  xy,_,_=w.state();settled=settled+dt if np.linalg.norm(xy-np.array(s.goal))<.12 and np.linalg.norm(w.data.qvel[:2])<.04 else 0.
  if settled>=.45-1e-8:success=True;break
  if collision:break
 # Terminal frame retains estimates as last calculated; flag prevents treating it as fresh inference.
 end=json.loads(json.dumps(frames[-1]));end.update(time=float(w.data.time),robot=w.state()[0].tolist(),speed=w.state()[1],terminal=True);end['physics'].update(yaw=w.state()[2],yaw_rate=float(w.data.qvel[5]));end['truth']['pedestrians']=w.data.xpos[w.people_ids,:2].tolist();end['truth']['pedestrian']=end['truth']['pedestrians'][0];frames.append(end)
 sensor.close();w.sensor=sensor
 evidence=[f for f in frames if f['policy']['prediction_braking_evidence'] and not f.get('terminal')]
 metrics={'layout':'crowd','behavior':s.behavior,'seed':s.seed,'split':s.split,'method':method,'engine':'MuJoCo '+mujoco.__version__,'sensor':'multi-component controlled RGB-D','success':success,'collision':collision,'collision_events':int(collision),'timeout':not success and not collision,'near_miss':bool(near_events),'near_encounter_events':near_events,'elapsed_s':round(w.data.time,6),'completion_s':round(w.data.time,6) if success else None,'waiting_s':round(waiting,6),'min_clearance_m':minimum,'path_m':path,'terminal_speed_mps':float(np.linalg.norm(w.data.qvel[:2])),'settled_duration_s':settled,'mean_control_ms':float(np.mean(computes)*1000),'people_count':8,'observed_people_count':int(seen.sum()),'people_seen_then_occluded':int(occluded.sum()),'people_reacquired':int(reacquired.sum()),'primary_observed':bool(seen[0]),'primary_seen_then_occluded':bool(occluded[0]),'primary_reacquired':bool(reacquired[0]),'max_simultaneous_detections':max(len(f['detections']) for f in frames),'created_track_count':len(p.tracks),'prediction_evidence_frames':len(evidence),'first_prediction_evidence_s':evidence[0]['time'] if evidence else None,'physics_contact_pairs':contacts,'depth_recovery_frames':sum(f['policy'].get('depth_recovery_evidence',False) for f in frames if not f.get('terminal'))}
 return {'metrics':metrics,'frames':frames,'scene':{'obstacles':s.obstacles,'start':s.start,'goal':s.goal,'robot_radius':CFG['robot_radius'],'ped_radius':CFG['ped_radius'],'range':9,'fov':CFG['sensor_fov_deg'],'people_count':8,'known_map':declared_furniture_map(s) if method=='L' else s.public_map()}},w

if __name__=='__main__':
 import argparse,gzip
 ap=argparse.ArgumentParser();ap.add_argument('--seed',type=int,default=620);ap.add_argument('--behavior',default='continue');ap.add_argument('--method',default='C');ap.add_argument('--split',default='development');a=ap.parse_args()
 r,w=simulate_crowd(make_crowd(a.behavior,a.seed,a.split),a.method);root=Path(__file__).parent/'results';root.mkdir(exist_ok=True)
 with gzip.open(root/f'dev_{a.behavior}_{a.seed}_{a.method}.json.gz','wt') as f:json.dump(r,f)
 (root/'dev_native.json').write_text(json.dumps(w.sensor.images));print(json.dumps(r['metrics'],indent=2))
