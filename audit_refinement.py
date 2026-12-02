"""Reproduce actions and visualization samples from saved PUBLIC sensor packets."""
from pathlib import Path
import gzip,json
import numpy as np
from crowd_policy import CrowdObservation,CrowdPlanner
from refined_policy import RefinedPlanner
from conservative_policy import ConservativePlanner
from local_motion import LocalPlanner,MotionObservation
from ocnav.observation import PolicyObservation
from crowd_world import CFG
R=Path(__file__).parent;out=R/'results/test';audit={};checked=0;maxdiff=0.;witnesses=[]
files=sorted(out.glob('crowd_*.json.gz'))+sorted((R/'results/motion').glob('maneuver_*.json.gz'))
for file in files:
 r=json.load(gzip.open(file,'rt'));m=r['metrics'];method=m['method'];p=LocalPlanner(CFG) if method=='L' else ConservativePlanner(CFG) if method=='E' else RefinedPlanner(method,CFG) if method.startswith('D') else CrowdPlanner(method,CFG);rows=[]
 for f in r['frames']:
  if f.get('terminal'):rows.append({'time':f['time'],'conflict_samples':[]});continue
  obs=CrowdObservation(f['time'],tuple(f['robot']),f['speed'],tuple(r['scene']['goal']),tuple(tuple(x) for x in r['scene']['obstacles']),tuple(tuple(z) for z in f['detections']),tuple(tuple(c) for c in f['free_space_cells']))
  if method=='L':obs=MotionObservation(obs.time,obs.robot_xy,obs.robot_speed,obs.goal_xy,tuple(tuple(x) for x in r['scene']['known_map']),obs.detections,obs.free_space_cells,f['physics']['yaw'],f['physics']['yaw_rate'])
  action,d=p.act(obs);err=max(abs(action[0]-f['policy']['target_speed']),abs(action[1]-f['policy']['target_omega'])) if method=='L' else abs(action-f['policy']['target_speed']);maxdiff=max(maxdiff,err);assert err<1e-10,(file,f['time']);checked+=1
  assert d['depth_recovery_evidence']==f['policy']['depth_recovery_evidence']
  samples=[];focus=d['focus_track']
  if focus is not None:
   q=next(q for q in d['tracks'] if q['id']==focus);planner=p.tracks[focus]
   single=PolicyObservation(obs.time,obs.robot_xy,obs.robot_speed,obs.goal_xy,obs.obstacles,tuple(q['last_observation'][1:]) if q['detected'] else None)
   future,weights,_,_=p.prediction(planner,single,obs);path=np.array(d['robot_candidate_fast'])
   hits=np.linalg.norm(future-path[None,:,:],axis=-1)<CFG['robot_radius']+CFG['ped_radius']+.1
   for i in np.flatnonzero(hits.any(axis=1)&(weights>.5/len(weights)))[:32]:
    j=int(np.flatnonzero(hits[i])[0]);samples.append([*future[i,j].tolist(),float(planner.ts[j])])
  rows.append({'time':f['time'],'conflict_samples':samples})
  if d['depth_recovery_evidence'] or d['prediction_braking_evidence']:
   witnesses.append({'case':file.name,'time':f['time'],'type':'depth_recovery' if d['depth_recovery_evidence'] else 'occlusion_braking','target':action,'without_depth':d['counterfactual_without_depth'],'without_occluded':d['counterfactual_without_map_occluded']})
 audit[f"{m['layout']}/{m['behavior']}/{m['seed']}/{method}"]=rows;print('audited',file.name,flush=True)
with gzip.open(out/'prediction_audit.json.gz','wt') as f:json.dump(audit,f,separators=(',',':'))
(out/'prediction_checks.json').write_text(json.dumps({'public_replay_frames':checked,'maximum_action_difference':maxdiff,'witnesses':witnesses},indent=2));print('PASS',checked,maxdiff,flush=True)
