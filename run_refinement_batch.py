from pathlib import Path
import json,gzip,csv,time,hashlib,argparse
import numpy as np
from crowd_world import make_crowd,simulate_crowd
from depth_evidence import lookup_free
ROOT=Path(__file__).parent
CORE=['crowd_policy.py','refined_policy.py','depth_evidence.py','crowd_sensor.py','crowd_world.py','ocnav/belief.py','ocnav/tracking.py','ocnav/policies.py','model.py','camera.py','refinement_protocol.json','conservative_policy.py','protocol_v10.json']
def hashes():return {n:hashlib.sha256((ROOT/n).read_bytes()).hexdigest() for n in CORE}
def diagnostics(r):
 tracks={};actors={};switch=fragment=matches=false_free=0;primary_errors=[]
 for f in r['frames']:
  if f.get('terminal'):continue
  true=np.array(f['truth']['pedestrians']);cells=tuple(tuple(x) for x in f['free_space_cells']);false_free+=int(lookup_free(true,cells).sum())
  for q in f['policy']['tracks']:
   if not q['detected']:continue
   z=np.array(q['last_observation'][1:]);ds=np.linalg.norm(true-z,axis=1);idx=np.argsort(ds)
   if ds[idx[0]]>.6 or ds[idx[1]]-ds[idx[0]]<.15:continue
   actor=int(idx[0]);tid=q['id'];matches+=1
   if tid in tracks and tracks[tid]!=actor:switch+=1
   if actor in actors and actors[actor]!=tid:fragment+=1
   tracks[tid]=actor;actors[actor]=tid
 return {'evaluated_detection_assignments':matches,'diagnostic_id_switches':switch,'diagnostic_actor_reassignments':fragment,'false_free_actor_frames':false_free}
def run(split,seeds,methods,behaviors):
 out=ROOT/'results'/split;out.mkdir(parents=True,exist_ok=True);native={};rows=[];started=time.time()
 if split=='test':
  assert not (out/'summary.json').exists(),'Do not overwrite a completed held-out batch'
  (out/'pre_test_freeze.json').write_text(json.dumps(hashes(),indent=2))
 for seed in seeds:
  for behavior in behaviors:
   for method in methods:
    name=f'crowd_{behavior}_{seed}_{method}';r,w=simulate_crowd(make_crowd(behavior,seed,'test' if split=='regression' else split),method);r['metrics'].update(diagnostics(r))
    with gzip.open(out/(name+'.json.gz'),'wt') as f:json.dump(r,f)
    native[f'crowd/{behavior}/{seed}/{method}']=w.sensor.images
    if seed==seeds[0] and method in ['D','E']:
     raw=w.sensor.raw;np.savez_compressed(out/(name+'_rgbd.npz'),rgb=np.stack([a[0] for a in raw]),depth=np.stack([a[1] for a in raw]),position=np.stack([a[2].position for a in raw]),rotation=np.stack([a[2].rotation for a in raw]),fovy=raw[0][2].fovy);(out/(name+'.xml')).write_text(w.xml)
    rows.append(r['metrics']);m=r['metrics'];print(name,'success',m['success'],'collision',m['collision'],'time',m['elapsed_s'],'wait',m['waiting_s'],'tracks',m['created_track_count'],'switch',m['diagnostic_id_switches'],'depth recovery',m['depth_recovery_frames'],'false free',m['false_free_actor_frames'],flush=True);del w
 with gzip.open(out/'native_frames.json.gz','wt') as f:json.dump(native,f,separators=(',',':'))
 with (out/'metrics.csv').open('w') as f:
  wr=csv.DictWriter(f,fieldnames=list(rows[0]));wr.writeheader();wr.writerows(rows)
 groups=[{'method':m,'n':len(rr:=[r for r in rows if r['method']==m]),'success':sum(r['success'] for r in rr),'collision':sum(r['collision'] for r in rr),'timeout':sum(r['timeout'] for r in rr),'near_miss':sum(r['near_miss'] for r in rr),'waiting':float(np.mean([r['waiting_s'] for r in rr])),'elapsed':float(np.mean([r['elapsed_s'] for r in rr])),'penalized_completion':float(np.mean([r['elapsed_s'] if r['success'] else 30 for r in rr])),'mean_tracks':float(np.mean([r['created_track_count'] for r in rr])),'id_switches':sum(r['diagnostic_id_switches'] for r in rr),'reassignments':sum(r['diagnostic_actor_reassignments'] for r in rr),'depth_recovery_frames':sum(r['depth_recovery_frames'] for r in rr),'false_free_actor_frames':sum(r['false_free_actor_frames'] for r in rr)} for m in methods]
 (out/'summary.json').write_text(json.dumps({'groups':groups,'runtime_s':time.time()-started,'hashes':hashes(),'n':len(rows)},indent=2))
 if split=='test':assert hashes()==json.loads((out/'pre_test_freeze.json').read_text())
 print('DONE',groups,flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--split',default='test');p.add_argument('--seeds',nargs='+',type=int,default=[830,831]);p.add_argument('--methods',nargs='+',default=['D','E']);p.add_argument('--behaviors',nargs='+',default=['continue','stop','reverse']);a=p.parse_args();run(a.split,a.seeds,a.methods,a.behaviors)
