"""Measure Chromium browser memory and actual frame rate with synthetic camera input.
No physical camera or user data is used; resource metrics are cloud-specific.
"""
import argparse,json,os,time
from pathlib import Path
import psutil
from playwright.sync_api import sync_playwright,expect
p=argparse.ArgumentParser();p.add_argument('--url',default='http://localhost:8765/');p.add_argument('--camera-file');p.add_argument('--out',required=True);p.add_argument('--seconds',type=int,default=8);p.add_argument('--lang',choices=['ASL','ISL'],default='ASL');a=p.parse_args()
def subtree():
    return [x for x in psutil.Process().children(recursive=True) if 'chromium' in x.name().lower() or 'chrome' in x.name().lower()]
def resources():
    rss=pss=cpu=0;pss_available=True;count=0
    for proc in subtree():
        try:
            info=proc.memory_full_info();rss+=info.rss;pss+=getattr(info,'pss',0);pss_available=pss_available and hasattr(info,'pss')
            ct=proc.cpu_times();cpu+=ct.user+ct.system;count+=1
        except (psutil.NoSuchProcess,psutil.AccessDenied):continue
    return {'processes':count,'rss_mib':round(rss/1048576,1),'pss_mib':round(pss/1048576,1) if pss_available else None,'cpu_seconds':cpu}
args=['--no-sandbox','--use-fake-device-for-media-stream','--use-fake-ui-for-media-stream','--disable-dev-shm-usage']
if a.camera_file:args.append('--use-file-for-fake-video-capture='+str(Path(a.camera_file).resolve()))
with sync_playwright() as pw:
    browser=pw.chromium.launch(executable_path=os.getenv('CHROMIUM_PATH','/usr/bin/chromium'),headless=True,args=args)
    ctx=browser.new_context(viewport={'width':1280,'height':900},permissions=['camera','clipboard-read','clipboard-write'])
    page=ctx.new_page();errors=[];messages=[];external=[]
    page.on('pageerror',lambda e:errors.append(str(e)))
    page.on('request',lambda req:external.append(req.url) if not req.url.startswith((a.url,'blob:','data:')) else None)
    page.goto(a.url,wait_until='networkidle');page.locator('#language').select_option(a.lang)
    page.wait_for_timeout(1500);idle=resources()
    page.locator('#start').click();expect(page.locator('#liveDot')).to_have_class('dot live',timeout=90000)
    expect(page.locator('#fps')).to_contain_text('ms',timeout=90000)
    # Warm-up is excluded from steady-state metrics.
    page.wait_for_timeout(2000);before=resources();start=time.monotonic();samples=[]
    while time.monotonic()-start<a.seconds:
        page.wait_for_timeout(500)
        samples.append({'fps':page.locator('#fps').inner_text(),'candidate':page.locator('#candidate').inner_text(),'status':page.locator('#cameraStatus').inner_text(),'time':round(time.monotonic()-start,2),'memory':resources()})
    end=resources();duration=time.monotonic()-start
    page.locator('#stop').click();assert page.locator('#video').evaluate('(e)=>e.srcObject===null')
    page.wait_for_timeout(1500);after=resources()
    results={'language':a.lang,'input':'licensed prerecorded fixture' if a.camera_file else 'synthetic no-hand camera','samples':samples,'engine':page.locator('#perf').inner_text(),'idle':idle,'active_peak_rss_mib':max([x['memory']['rss_mib'] for x in samples],default=end['rss_mib']),'active_peak_pss_mib':max([x['memory']['pss_mib'] for x in samples if x['memory']['pss_mib'] is not None],default=None),'active_cores_avg':round((end['cpu_seconds']-before['cpu_seconds'])/duration,2),'after_stop':after,'page_errors':errors,'off_origin_requests':external}
    Path(a.out).write_text(json.dumps(results,indent=2)+'\n');print(json.dumps({k:v for k,v in results.items() if k!='samples'},indent=2));print('FPS observations', [x['fps'] for x in samples]);print('Candidates',sorted(set(x['candidate'] for x in samples)))
    browser.close()
