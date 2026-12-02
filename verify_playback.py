"""Exercise transport and modal controls through actual browser events."""
from pathlib import Path
import json
from playwright.sync_api import sync_playwright
from showcase_runtime import launch_browser
R=Path(__file__).parent;checks=[]
def check(name,ok):
 checks.append({'name':name,'passed':bool(ok)});assert ok,name
with sync_playwright() as pw:
 b=launch_browser(pw);p=b.new_page(viewport={'width':1440,'height':1000});p.goto((R/'showcase/Occlusion_Studio_v10.html').resolve().as_uri());p.wait_for_function('window.studioReady===true',timeout=120000)
 p.click('#play');p.wait_for_function('time>.1');p.click('#play');a=p.evaluate('time');p.wait_for_timeout(200);check('Play advances; pause holds',p.evaluate('!playing&&time')==a)
 p.click('#step');check('Step advances one recorded frame',p.evaluate('time')>a)
 p.locator('#timeline').evaluate("e=>{e.value='200';e.dispatchEvent(new Event('input',{bubbles:true}))}");check('Timeline seeks to 2 seconds',p.evaluate('Math.abs(time-2)<.011&&!playing'))
 p.select_option('#rate','2');check('Playback rate selects 2x',p.input_value('#rate')=='2')
 p.click('[data-view="top"]') if p.locator('[data-view="top"]').count() else p.click('[data-view="plan"]')
 check('Top view switches',p.evaluate("view!=='overview'&&view!=='robot'"))
 p.click('#guideButton');check('Guide modal opens',p.locator('#modal').evaluate('(e)=>e.open'));p.click('#closeModal');check('Guide modal closes',not p.locator('#modal').evaluate('(e)=>e.open'))
 p.click('#evidence');check('Results modal presents D/E', 'D / E' in p.locator('#modalBody').inner_text());p.click('#closeModal')
 b.close()
(R/'results/playback_checks.json').write_text(json.dumps(checks,indent=2));print('PASS',len(checks),'transport/modal checks')
