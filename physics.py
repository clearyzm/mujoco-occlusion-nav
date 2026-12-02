"""Actual MuJoCo wheel dynamics plus synthetic range/FOV/3D-ray detections.
The planner never receives MuJoCo state, hidden pedestrian truth or intent.
"""
import json,math,time
from pathlib import Path
import numpy as np
import mujoco
from model import model_xml
from ocnav.observation import PolicyObservation
from ocnav.policies import Planner
from ocnav.geometry import swept_clearance,point_rect_clearance
ROOT=Path(__file__).resolve().parent
CONFIG=json.loads((ROOT/'protocol.json').read_text());CONFIG.update(robot_radius=.34,version='navigation-stage7-v1')
class PhysicalWorld:
 def __init__(self,s,barrier=False):
  self.scenario=s;self.xml=model_xml(s,barrier);self.model=mujoco.MjModel.from_xml_string(self.xml);self.data=mujoco.MjData(self.model)
  self.robot=self.model.body('robot').id;self.person=self.model.body('pedestrian').id
  self.mask=np.array([0,1,1,0,0,0],dtype=np.uint8)
  self.robot_geoms={i for i in range(self.model.ngeom) if self.model.geom_group[i]==0}
  self.world_geoms={i for i in range(self.model.ngeom) if self.model.geom_group[i] in [1,2]}
  for _ in range(200):mujoco.mj_step(self.model,self.data)
  self.data.time=0.;self.command_speed=0.;mujoco.mj_forward(self.model,self.data)
 def state(self):
  d=self.data;q=d.xquat[self.robot];yaw=math.atan2(2*(q[0]*q[3]+q[1]*q[2]),1-2*(q[2]**2+q[3]**2))
  return d.xpos[self.robot,:2].copy(),max(0.,float(d.qvel[0])),yaw
 def sense(self,noise=(0,0),drop=False):
  xy,_,_=self.state();ped=self.data.xpos[self.person,:2].copy();v=ped-xy
  if np.linalg.norm(v)>CONFIG['sensor_range']:reason='out_of_range'
  elif abs(math.atan2(v[1],v[0]))>math.radians(CONFIG['sensor_fov_deg']/2):reason='out_of_fov'
  else:
   origin=np.r_[xy,1.05];direction=np.r_[v,0];direction/=np.linalg.norm(direction);geom=np.array([-1],dtype=np.int32)
   mujoco.mj_ray(self.model,self.data,origin,direction,self.mask,True,self.robot,geom)
   hit=self.model.geom_bodyid[geom[0]] if geom[0]>=0 else -1
   reason='visible' if hit==self.person else 'geometric_occlusion'
  if reason=='visible' and drop:reason='random_miss'
  return (tuple(ped+noise) if reason=='visible' else None),reason
 def step(self,target):
  h=self.model.opt.timestep;self.command_speed+=float(np.clip(target-self.command_speed,-CONFIG['max_accel']*h,CONFIG['max_accel']*h))
  xy,_,yaw=self.state();omega=float(np.clip(-3*yaw-1.8*xy[1],-.8,.8))
  self.data.ctrl[:]=[(self.command_speed-.235*omega)/.1,(self.command_speed+.235*omega)/.1]
  self.data.mocap_pos[0]=[*self.scenario.pedestrian(self.data.time+h),0.];mujoco.mj_step(self.model,self.data)
 def contacts(self):
  return [(int(c.geom1),int(c.geom2),float(c.dist)) for c in self.data.contact if (c.geom1 in self.robot_geoms and c.geom2 in self.world_geoms) or (c.geom2 in self.robot_geoms and c.geom1 in self.world_geoms)]
 def snapshot(self,debug,detection,reason,terminal=False):
  xy,speed,yaw=self.state()
  f={'time':float(self.data.time),'robot':xy.tolist(),'speed':speed,'detection':detection,'policy':debug,
     'physics':{'engine':'MuJoCo','yaw':yaw,'root_z':float(self.data.xpos[self.robot,2]),'qpos':self.data.qpos.tolist(),'qvel':self.data.qvel.tolist()},
     'truth':{'pedestrian':self.data.xpos[self.person,:2].tolist(),'visibility_reason':reason}}
  if terminal:f['terminal']=True
  return f
def simulate(s,method='C',max_time=None,sensor_factory=None):
 w=PhysicalWorld(s);sensor=sensor_factory(w.model) if sensor_factory else None;p=Planner(method,CONFIG);h=w.model.opt.timestep;dt=CONFIG['dt'];nsub=round(dt/h);limit=CONFIG['max_time'] if max_time is None else max_time
 n=math.ceil(limit/dt);rng=np.random.default_rng(s.sensor_seed);noise=rng.normal(0,CONFIG['detection_sigma'],(n+1,2));drop=rng.random(n+1)
 frames=[];waiting=path=0.;minimum=10.;near=in_near=collision=success=seen=occluded=reacquired=False;near_events=0;contacts=[];compute=[];settled=0.
 for k in range(n):
  mujoco.mj_forward(w.model,w.data);xy,speed,yaw=w.state();det,reason=w.sense(noise[k],drop[k]<CONFIG['miss_probability'])
  if sensor:
   _,geometric_reason=w.sense();det=sensor.observe(w.data)
   reason='visible' if det is not None else ('geometric_occlusion' if geometric_reason=='geometric_occlusion' else (geometric_reason if geometric_reason in ['out_of_fov','out_of_range'] else 'image_miss'))
  if det is not None:reacquired|=occluded;seen=True
  occluded|=seen and reason=='geometric_occlusion'
  obs=PolicyObservation(float(w.data.time),tuple(xy),speed,s.goal,s.public_map(),det)
  tic=time.perf_counter();target,debug=p.act(obs);compute.append(time.perf_counter()-tic);frame=w.snapshot(debug,det,reason);low=10.
  if sensor:
   frame['vision']=sensor.last.copy();frame['truth']['geometric_reason']=geometric_reason
   frame['truth']['detection_error_m']=None if det is None else float(np.linalg.norm(np.array(det)-w.data.xpos[w.person,:2]))
  for _ in range(nsub):
   old,_,_=w.state();op=w.data.xpos[w.person,:2].copy();w.step(target);new,v,_=w.state();nped=w.data.xpos[w.person,:2].copy()
   path+=float(np.linalg.norm(new-old));waiting+=h if v<CONFIG['wait_speed'] else 0.
   clear=swept_clearance(old,new,op,nped,CONFIG['robot_radius']+CONFIG['ped_radius'])
   for r in s.obstacles:clear=min(clear,point_rect_clearance(new,r,CONFIG['robot_radius']))
   low=min(low,clear);touching=w.contacts()
   if touching:collision=True;contacts.extend(touching);low=min(low,min(c[2] for c in touching));break
  minimum=min(minimum,low);now_near=low<CONFIG['near_miss_clearance'];near_events+=int(now_near and not in_near);in_near=now_near;near|=now_near
  frame['interval_min_clearance']=low;frames.append(frame);xy,_,_=w.state()
  if collision:break
  settled=settled+dt if np.linalg.norm(xy-np.asarray(s.goal))<CONFIG['goal_tolerance'] and np.linalg.norm(w.data.qvel[:2])<.04 else 0.
  if settled>=.45-1e-8:success=True;break
  if w.data.time>=limit-1e-8:break
 mujoco.mj_forward(w.model,w.data)
 frames.append(w.snapshot(debug,None,'terminal',True))
 m={'layout':s.layout,'behavior':s.behavior,'seed':s.seed,'split':s.split,'method':method,'risk_threshold':p.risk,'engine':'MuJoCo '+mujoco.__version__,
    'sensor':'synthetic_range_fov_3d_ray','success':bool(success),'collision':bool(collision),'collision_events':int(collision),'timeout':not success and not collision,
    'near_miss':bool(near and not collision),'near_encounter_events':near_events,'elapsed_s':round(w.data.time,6),'completion_s':round(w.data.time,6) if success else None,
    'waiting_s':round(waiting,6),'min_clearance_m':minimum,'clearance_type':'conservative_planar_envelope_pedestrian_and_route_walls','clearance_sampling_s':h,'path_m':path,
    'seen':bool(seen),'occluded_after_seen':bool(occluded),'reacquired':bool(reacquired),'mean_control_ms':float(np.mean(compute)*1000),'physics_timestep':h,'physics_contact_pairs':contacts,
    'terminal_speed_mps':float(np.linalg.norm(w.data.qvel[:2])),'settled_duration_s':settled,'target_speed_variation':float(np.sum(np.abs(np.diff([f['policy']['target_speed'] for f in frames])))),
    'max_lateral_error_m':max(abs(f['robot'][1]) for f in frames)}
 if sensor:
  sensor.close();w.sensor=sensor;m['sensor']='RGB-D controlled cyan target';m['mean_perception_ms']=float(np.mean([f['vision']['pipeline_ms'] for f in frames if 'vision' in f]));errors=[f['truth']['detection_error_m'] for f in frames if f['truth'].get('detection_error_m') is not None];m['detection_count']=len(errors);m['mean_detection_error_m']=float(np.mean(errors)) if errors else None
 return {'metrics':m,'frames':frames,'scene':{'obstacles':s.obstacles,'start':s.start,'goal':s.goal,'robot_radius':CONFIG['robot_radius'],'ped_radius':CONFIG['ped_radius'],'range':CONFIG['sensor_range'],'fov':CONFIG['sensor_fov_deg']}},w
