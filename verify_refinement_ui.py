from pathlib import Path
import json
from playwright.sync_api import sync_playwright
from showcase_runtime import launch_browser
R=Path(__file__).parent;checks=[]
def check(name,condition):
 checks.append({'name':name,'passed':bool(condition)})
 if not condition:raise AssertionError(name)
with sync_playwright() as pw:
 b=launch_browser(pw);p=b.new_page(viewport={'width':1440,'height':1000});errors=[];p.on('pageerror',lambda e:errors.append(str(e)));p.goto((R/'showcase/Occlusion_Studio_v10.html').resolve().as_uri());p.wait_for_function('window.studioReady===true',timeout=120000);p.wait_for_timeout(600)
 check('Default crowd E autonomous exploration',p.evaluate("current.metrics.method==='E'&&current.metrics.layout==='crowd'&&!guided"))
 check('12 D/E and six pilot episodes, 54 historical',p.evaluate("DATA.runs.length===72&&DATA.runs.filter(r=>r.metrics.layout==='crowd').length===12&&DATA.runs.filter(r=>r.metrics.layout==='maneuver').length===6"))
 p.click('#jumpPrediction');check('Actual predictive braking evidence',p.evaluate('sample(current,time).f.policy.prediction_braking_evidence'))
 check('Focused observed memory and future uncertainty',p.evaluate('memoryRing.visible&&focusEllipse.visible&&memoryTrail.visible'))
 p.select_option('#focusTrack','1');check('Can lock track 1',p.evaluate('displayFocus(current,sample(current,time).f).id===1'))
 p.click('#jumpRecovery');check('Actual depth evidence',p.evaluate('sample(current,time).f.policy.depth_recovery_evidence'));p.click('#depthViewButton');p.wait_for_timeout(250);check('Actual depth image shown',p.evaluate("window.depthView&&$('nativeFrame').src===nativeImageAt(current,time).depth_image"));p.click('#depthViewButton')
 p.click('#compare');check('D/E shared-clock comparison',p.evaluate("comparison&&pair.D&&pair.E&&current.metrics.method==='E'"));p.click('#compare')
 for behavior in ['continue','stop','reverse']:
  p.select_option('#behavior',behavior)
  for seed in ['830','831']:
   p.select_option('#seed',seed)
   for method in ['D','E']:
    p.select_option('#method',method);check('D/E '+behavior+'/'+seed+'/'+method,p.evaluate('!!current&&!!nativeImageAt(current,0)'))
 p.select_option('#behavior','reverse');p.select_option('#seed','830');p.select_option('#method','E');p.click('#jumpReturn')
 check('Actual reversal and robot memory shown separately',p.evaluate("!returnCard.hidden&&$('truthReturn').textContent.includes('已在遮挡区折返')&&$('returnExplanation').textContent.includes('机器人')"))
 p.uncheck('#truth');check('Truth hidden independently',p.evaluate('!person.visible&&crowdExtras.every(g=>!g.visible)&&memoryRing.visible'));p.check('#truth')
 p.select_option('#layout','maneuver');check('Pilot is separate, comparison disabled',p.evaluate("current.metrics.method==='L'&&!comparison&&$('compare').disabled"))
 for behavior in ['continue','stop','reverse']:
  p.select_option('#behavior',behavior)
  for seed in ['850','851']:
   p.select_option('#seed',seed);check('Pilot '+behavior+'/'+seed,p.evaluate("current.metrics.layout==='maneuver'&&current.metrics.method==='L'&&!!nativeImageAt(current,0)"))
 p.evaluate("seek(15);setView('robot');render()");check('Display camera follows logged heading',p.evaluate("(()=>{const s=sample(current,time),h=s.f.physics.yaw;return Math.abs(camera.position.x-(s.robot[0]+.27*Math.cos(h)))<1e-6&&Math.abs(camera.position.z-(-s.robot[1]-.27*Math.sin(h)))<1e-6})()"))
 p.evaluate("setView('overview');seek(current.metrics.elapsed_s)");check('Actual terminal arrival shown',p.evaluate("sample(current,time).ended&&current.metrics.success&&$('actionTitle').textContent==='到达并停稳'"))
 for layout in ['corner','furniture','narrow']:
  p.select_option('#layout',layout);p.select_option('#method','C');check('Historical '+layout,p.evaluate('!!current&&current.metrics.seed===510'))
 p.select_option('#layout','crowd');p.select_option('#behavior','continue');p.select_option('#seed','830');p.select_option('#method','E');p.click('#jumpPrediction')
 for width in [1440,1366,390]:
  p.set_viewport_size({'width':width,'height':900});p.wait_for_timeout(120);check('No horizontal overflow '+str(width),p.evaluate('document.documentElement.scrollWidth<=innerWidth'))
 p.set_viewport_size({'width':1440,'height':1000});p.screenshot(path='/tmp/v10_final_ui.png',full_page=True)
 check('No JavaScript errors',not errors);check('WebGL initialized',p.evaluate('!!renderer&&!window.renderFailure'));b.close()
(R/'results/ui_checks.json').write_text(json.dumps(checks,indent=2));print('PASS',len(checks),'checks')
