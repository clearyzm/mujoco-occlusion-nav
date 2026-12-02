"""Separate development scene for turning capability; not a D/E benchmark."""
from pathlib import Path
import argparse,gzip,json
import numpy as np
from crowd_world import make_crowd,simulate_crowd
import crowd_world
from motion_physics import ServoWorld
crowd_world.MovingWorld=ServoWorld
from run_refinement_batch import diagnostics
R=Path(__file__).parent

def make_motion(behavior,seed):
 s=make_crowd(behavior,seed,'development');s.layout='maneuver'
 # Seven patrons remain stationary. The primary seen-then-occluded pedestrian
 # retains the original movement script. A known low partition blocks the lane.
 s.paths=[s.paths[0]]+[(np.array([0.,60.]),np.stack([pts[0],pts[0]])) for ts,pts in s.paths[1:]]
 s.obstacles=s.obstacles+((5.9,-.30,6.35,.30),)
 return s

def run(behaviors,seed):
 out=R/'results/motion';out.mkdir(exist_ok=True);native=json.load(gzip.open(out/'native_frames.json.gz','rt')) if (out/'native_frames.json.gz').exists() else {};rows=json.loads((out/'summary.json').read_text()) if (out/'summary.json').exists() else []
 for behavior in behaviors:
  assert not (out/f'maneuver_{behavior}_{seed}_L.json.gz').exists(),'Refusing to overwrite a recorded pilot'
  r,w=simulate_crowd(make_motion(behavior,seed),'L',40);r['metrics'].update(diagnostics(r));r['metrics']['pilot']=True;r['metrics']['limit_s']=40
  name=f'maneuver_{behavior}_{seed}_L'
  with gzip.open(out/(name+'.json.gz'),'wt') as f:json.dump(r,f)
  native[f'maneuver/{behavior}/{seed}/L']=w.sensor.images;rows.append(r['metrics'])
  print(name,{k:r['metrics'][k] for k in ['success','collision','elapsed_s','waiting_s','created_track_count']},'max |y|',max(abs(f['robot'][1]) for f in r['frames']),flush=True)
  raw=w.sensor.raw
  np.savez_compressed(out/(name+'_rgbd.npz'),rgb=np.stack([x[0] for x in raw]),depth=np.stack([x[1] for x in raw]),position=np.stack([x[2].position for x in raw]),rotation=np.stack([x[2].rotation for x in raw]),fovy=raw[0][2].fovy)
  (out/(name+'.xml')).write_text(w.xml)
  del w
 with gzip.open(out/'native_frames.json.gz','wt') as f:json.dump(native,f,separators=(',',':'))
 (out/'summary.json').write_text(json.dumps(rows,indent=2))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--behaviors',nargs='+',default=['continue','stop','reverse']);p.add_argument('--seed',type=int,default=850);a=p.parse_args();run(a.behaviors,a.seed)
