"""Combine retained single-person logs and new v10 crowd and local-motion logs; no fake runs."""
from pathlib import Path
import json,gzip,subprocess,sys,argparse,base64,io
import numpy as np
from PIL import Image
R=Path(__file__).parent
p=argparse.ArgumentParser();p.add_argument('--split',default='test');a=p.parse_args()
# Once imported, packaged archives make future builds independent of the old workspace.
prior=R/'results/prior_single_runs.json.gz';native=R/'results/prior_native_frames.json.gz'
if not prior.exists():
 source=R.parent/'navigation_stage7/results/replay_data.json'
 if source.exists():data=json.loads(source.read_text())
 else:
  old=R.parent/'navigation_stage7/results';data={'runs':[json.load(gzip.open(f,'rt')) for f in sorted((old/'traces').glob('*.gz'))],'summary':json.loads((old/'summary.json').read_text()),'provenance':json.loads((old/'provenance.json').read_text())}
 with gzip.open(prior,'wt') as f:json.dump(data,f,separators=(',',':'))
 with gzip.open(native,'wt') as f:f.write((R.parent/'navigation_stage7/showcase/native_frames.json').read_text())
data=json.load(gzip.open(prior,'rt'));images=json.load(gzip.open(native,'rt'));out=R/'results'/a.split
runs=[json.load(gzip.open(f,'rt')) for f in sorted(out.glob('crowd_*.json.gz'))];assert runs,'no actual runs'
images.update(json.load(gzip.open(out/'native_frames.json.gz','rt')))
pilot=R/'results/motion'
if (pilot/'native_frames.json.gz').exists():
 runs += [json.load(gzip.open(f,'rt')) for f in sorted(pilot.glob('maneuver_*.json.gz'))]
 images.update(json.load(gzip.open(pilot/'native_frames.json.gz','rt')))
for file in list(out.glob('crowd_*_rgbd.npz'))+list(pilot.glob('maneuver_*_rgbd.npz')):
 fields=file.stem.removesuffix('_rgbd').split('_');key='/'.join(fields[:4]);raw=np.load(file)
 if key not in images:continue
 for item,depth in zip(images[key],raw['depth']):
  z=np.clip(depth/9.,0,1);near=np.array([28,78,70.]);far=np.array([235,240,222.]);rgb=(near[None,None,:]*(1-z[:,:,None])+far[None,None,:]*z[:,:,None]).astype(np.uint8)
  b=io.BytesIO();Image.fromarray(rgb).save(b,format='PNG');item['depth_image']='data:image/png;base64,'+base64.b64encode(b.getvalue()).decode()
data['runs']+=runs;data['crowd_summary']=json.loads((out/'summary.json').read_text())['groups']
audit_path=out/'prediction_audit.json.gz'
audit=json.load(gzip.open(audit_path,'rt')) if audit_path.exists() else {}
for run in data['runs']:
 key='/'.join(str(run['metrics'][k]) for k in ['layout','behavior','seed','method'])
 if key in audit:
  for f,extra in zip(run['frames'],audit[key]):
   assert abs(f['time']-extra['time'])<1e-9
   f['policy']['conflict_samples']=extra['conflict_samples']
 # Pilot logs retain the original simulator's crowd family metadata.
 # Normalize only the display category; raw experiment records stay unchanged.
 if run['metrics'].get('pilot'):
  run['metrics']['source_layout']=run['metrics']['layout']
  run['metrics']['layout']='maneuver'
 for frame in run['frames']:
  if 'free_space_cells' in frame:
   frame['free_space_cells']=[c for c in frame['free_space_cells'] if abs(c[1]*.3)<1.2 and frame['robot'][0]<c[0]*.3<frame['robot'][0]+5]
  pol=frame['policy'];pol.pop('hypotheses_now',None);pol.pop('weights',None)
  for tr in pol.get('tracks',[]):
   for k in ['belief_points','belief_modes']:tr.pop(k,None)
# Original traces retain all omitted fields; display projects actual recorded data only.
def compact(v):
 if isinstance(v,float):return round(v,4)
 if isinstance(v,list):return [compact(x) for x in v]
 if isinstance(v,dict):return {k:compact(x) for k,x in v.items()}
 return v
for run in data['runs']:run['presentation']={'precision_decimals':4,'note':'Display projection; free-space cells are a local corridor subset. Full sensor inputs and precision are in project results.'}
(R/'showcase/replay_data.json').write_text(json.dumps(compact(data),separators=(',',':')))
(R/'showcase/native_frames.json').write_text(json.dumps(images,separators=(',',':')))
subprocess.run([sys.executable,str(R/'showcase/build.py')],check=True)
