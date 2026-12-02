"""Export the actual v10 logs; visual reconstruction is not a live controller."""
from pathlib import Path
import base64,io,json,subprocess
from functools import lru_cache
from PIL import Image,ImageDraw,ImageFont
from playwright.sync_api import sync_playwright
from showcase_runtime import launch_browser,chinese_font
R=Path(__file__).parent
@lru_cache(maxsize=24)
def font(size):
 path,index=chinese_font();return ImageFont.truetype(path,size,index=index)
def wrap(d,text,xy,width,size=17,color='#547064'):
 x,y=xy;line=''
 for c in text:
  if d.textlength(line+c,font=font(size))>width:d.text((x,y),line,font=font(size),fill=color);line='';y+=size+8
  line+=c
 d.text((x,y),line,font=font(size),fill=color)
def compose(scene,q,chapter):
 f=q['frame'];p=f['policy'];pilot=chapter['layout']=='maneuver';im=Image.new('RGB',(1280,800),'#edf1e8');d=ImageDraw.Draw(im)
 im.paste(scene.resize((925,590)),(0,80));d.text((28,19),'MuJoCo  /  遮挡记忆与预测导航',font=font(27),fill='#214f43')
 d.text((30,57),chapter['title'],font=font(14),fill='#657b6d');d.text((680,28),f"日志 {q['time']:.2f} s  ·  {chapter['rate']}× 回放",font=font(16),fill='#537263')
 d.rounded_rectangle((945,18,1260,780),radius=18,fill='#fafbf6');d.text((965,39),'实际 MuJoCo 相机输入',font=font(18),fill='#275a4b')
 raw=Image.open(io.BytesIO(base64.b64decode(q['native']['image'].split(',')[1]))).convert('RGB');im.paste(raw.resize((275,207)),(965,81))
 d.text((965,306),f"当前检出 {p['detection_count']} 人 · 场内 8 人",font=font(15),fill='#648071')
 for y,label,value in [(355,'实际速度',f"{f['speed']:.2f} m/s"),(442,'速度指令',f"{p['target_speed']:.2f} m/s"),(529,'转向指令' if pilot else '不计遮挡轨迹的同帧诊断',f"{p.get('target_omega',0):+.2f} rad/s" if pilot else f"{p['counterfactual_without_map_occluded']:.2f} m/s")]:
  d.text((965,y),label,font=font(13),fill='#6e8174');d.text((965,y+25),value,font=font(28),fill='#267f6c')
 wrap(d,'蓝色：最近观测与历史\n琥珀色：预测范围\n实心人物：评估真值'.replace('\n','  '),(965,628),270,14)
 wrap(d,'受控颜色检测 · 已知静态地图\n三维主视图为实际日志重建'.replace('\n','  '),(965,714),270,12)
 title=q['title'];copy=q['copy']
 if pilot:
  if p.get('terminal_approach'):title='低速接近，预测包含终点停车';copy='保留原风险阈值 0.12 与到达判据。比较低速候选，避免预测轨迹以恒定速度越过终点。'
  elif abs(p.get('target_omega',0))>.15:title='采样速度与转向，绕过已知隔断';copy='虚线是静态地图参考路线；实际轨迹由逐帧观测、行人预测及候选动作评分产生。'
  else:title='记住遮挡目标，同时规划绕行';copy='机器人只使用观测和内部估计；实心人物的完整位置仅用于评分与回放。'
 if q['ended']:
  title='到达目标，并保持停稳' if q['metrics']['success'] else '保留本例实际终止结果'
  copy=f"本例 {q['metrics']['elapsed_s']:.2f} 秒，碰撞 {q['metrics']['collision_events']} 次，近失 {q['metrics']['near_encounter_events']} 次。近失阈值 0.20 米；本例不是安全保证。"
 d.rectangle((0,662,935,800),fill='#edf1e8');d.text((28,681),title,font=font(25),fill='#225749');wrap(d,copy,(28,726),875,16)
 d.text((28,781),'实际闭环日志回放 · 页面可暂停、步进与查看原始记录 · 停帧时日志时间保持不变',font=font(10),fill='#7b8e7f')
 return im
chapters=[{'layout':'crowd','behavior':'reverse','seed':'830','method':'E','rate':1,'title':'01 / 多人遮挡：预测仍在继续','end':7.5},{'layout':'maneuver','behavior':'continue','seed':'850','method':'L','rate':2,'title':'02 / 局部绕行：低速接近与终点停车'}]
with sync_playwright() as pw:
 b=launch_browser(pw);page=b.new_page(viewport={'width':1440,'height':1000});page.goto((R/'showcase/Occlusion_Studio_v10.html').resolve().as_uri());page.wait_for_function('window.studioReady===true',timeout=120000)
 proc=subprocess.Popen(['ffmpeg','-y','-loglevel','error','-f','image2pipe','-vcodec','png','-r','10','-i','-','-an','-vcodec','libx264','-pix_fmt','yuv420p','-crf','20','-r','30','-movflags','+faststart',str(R/'showcase/Occlusion_Studio_v10_Demo.mp4')],stdin=subprocess.PIPE)
 manifest=[];count=0
 for chapter in chapters:
  page.evaluate("c=>{$('layout').value=c.layout;$('behavior').value=c.behavior;select();$('method').value=c.method;$('seed').value=c.seed;select();document.querySelector('#stage').style.width='925px';document.querySelector('#stage').style.height='590px';yaw=.60;elevation=1.05;zoom=.92;resize();}",chapter)
  end=chapter.get('end',page.evaluate('current.metrics.elapsed_s'));times=[min(end,i*.1*chapter['rate']) for i in range(int(end/(.1*chapter['rate']))+1)]+[end]*15
  for t in times:
   q=page.evaluate("t=>{seek(t);let s=sample(current,time);return {time,frame:s.f,ended:s.ended,metrics:current.metrics,native:nativeImageAt(current,time),title:$('actionTitle').textContent,copy:$('actionCopy').textContent,canvas:renderer.domElement.toDataURL('image/png')}}",t)
   scene=Image.open(io.BytesIO(base64.b64decode(q.pop('canvas').split(',')[1]))).convert('RGB');im=compose(scene,q,chapter);buf=io.BytesIO();im.save(buf,format='PNG');proc.stdin.write(buf.getvalue())
   if chapter['layout']=='maneuver' and abs(t-15)<.001:im.save(R/'showcase/Occlusion_Studio_v10_Preview.png')
   count+=1
   if count%60==0:print('frames',count,flush=True)
  manifest.append({**chapter,'simulation_times':times})
 proc.stdin.close();assert proc.wait()==0;b.close()
 (R/'showcase/film_manifest_v10.json').write_text(json.dumps({'fps':10,'chapters':manifest,'note':'Unmodified logged trajectories; 1x then 2x; chapter ends held 1.5 seconds.'},indent=2))
 print('video_frames',count,'duration_s',count/10,flush=True)
