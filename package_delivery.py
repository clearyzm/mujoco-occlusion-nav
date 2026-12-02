"""Package code, current evidence and preserved failures without duplicate renders."""
from pathlib import Path
import zipfile,json,hashlib
R=Path(__file__).resolve().parent
SKIP={'inspect_v10.py','check_baseline_parity.py','replay_data.json','native_frames.json','Occlusion_Studio_v10.html','Occlusion_Studio_v10_Demo.mp4','Occlusion_Studio_v10_Preview.png'}
def include(p):
 rel=p.relative_to(R)
 if '__pycache__' in rel.parts or '.venv' in rel.parts or p.name in SKIP or p.suffix=='.pyc':return False
 if p.name=='delivery_manifest.json':return False
 if rel.parts[0]=='results':
  # Keep original failure trajectories, metrics, XML and code snapshots.
  historical=any(x in rel.parts for x in ['motion_initial','motion_routing_initial','motion_before_terminal_fix','validation_initial','validation'])
  if historical and (p.suffix=='.npz' or p.name=='native_frames.json.gz'):return False
  if p.name in ['initial_dev_native.json','dev_native.json']:return False
 return True
files=sorted(p for p in R.rglob('*') if p.is_file() and include(p))
manifest={str(p.relative_to(R)):{'bytes':p.stat().st_size,'sha256':hashlib.sha256(p.read_bytes()).hexdigest()} for p in files}
(R/'delivery_manifest.json').write_text(json.dumps(manifest,indent=2))
files.append(R/'delivery_manifest.json');out=R.parent/'MuJoCo_Occlusion_v10_Project.zip'
with zipfile.ZipFile(out,'w',zipfile.ZIP_DEFLATED,compresslevel=2) as z:
 for p in files:z.write(p,Path(R.name)/p.relative_to(R))
with zipfile.ZipFile(out) as z:assert z.testzip() is None
print(out.name,out.stat().st_size,'bytes;',len(files),'files; integrity PASS',flush=True)
