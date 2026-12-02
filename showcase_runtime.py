"""Portable optional browser/font selection for UI checks and video export."""
from pathlib import Path
import os
ROOT=Path(__file__).resolve().parent

def launch_browser(playwright):
    configured=os.environ.get('OCCLUSION_CHROMIUM')
    bundled=ROOT.parent/'browser_runtime/chrome-linux/headless_shell'
    options={'headless':True,'args':['--disable-dev-shm-usage','--use-angle=swiftshader','--enable-unsafe-swiftshader']}
    if os.name!='nt':options['args'].append('--no-sandbox')
    if configured:options['executable_path']=configured
    elif bundled.exists():options['executable_path']=str(bundled)
    return playwright.chromium.launch(**options)

def chinese_font():
    configured=os.environ.get('OCCLUSION_FONT')
    candidates=[(configured,0)] if configured else []
    candidates += [('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc',2),('C:/Windows/Fonts/msyh.ttc',0),('/System/Library/Fonts/PingFang.ttc',0)]
    for path,index in candidates:
        if path and Path(path).is_file():return path,index
    raise FileNotFoundError('Install a Chinese font or set OCCLUSION_FONT to its path.')
