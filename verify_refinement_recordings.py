from pathlib import Path
import gzip,json
import numpy as np
from crowd_sensor import detect_many
from depth_evidence import free_cells
from vision import Calibration
R=Path(__file__).parent;rows=[]
for file in sorted((R/'results/test').glob('*_rgbd.npz'))+sorted((R/'results/motion').glob('*_rgbd.npz')):
 data=np.load(file);name=file.stem.removesuffix('_rgbd');run=json.load(gzip.open(file.with_name(name+'.json.gz'),'rt'));error=0.;n=0
 for i,(rgb,depth) in enumerate(zip(data['rgb'],data['depth'])):
  cal=Calibration(rgb.shape[1],rgb.shape[0],float(data['fovy']),data['position'][i],data['rotation'][i]);f=run['frames'][i]
  detected=detect_many(rgb,depth,cal);zs=[q['position'] for q in detected];assert len(zs)==len(f['detections'])
  if zs:error=max(error,float(np.max(np.abs(np.array(zs)-f['detections']))))
  cells=free_cells(depth,cal,zs);assert set(cells)==set(tuple(c) for c in f['free_space_cells']);n+=1
 assert error<1e-10;rows.append({'case':name,'frames':n,'max_detection_difference':error,'depth_evidence_exact_match':True})
 print(name,n,error,flush=True)
(R/'results/recording_checks.json').write_text(json.dumps(rows,indent=2));print('PASS',sum(r['frames'] for r in rows),'raw RGB-D frames')
