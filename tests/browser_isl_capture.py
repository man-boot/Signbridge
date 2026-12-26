"""Play a licensed ISL clip through a fake camera and test isolated capture.
Pass the length (seconds) of the looping source clip. No video is stored by app.
"""
import argparse,os,time,json
from pathlib import Path
from playwright.sync_api import sync_playwright,expect
p=argparse.ArgumentParser();p.add_argument('video');p.add_argument('--duration',type=float,required=True);p.add_argument('--out',required=True);p.add_argument('--count',type=int,default=3);a=p.parse_args()
args=['--no-sandbox','--use-fake-device-for-media-stream','--use-fake-ui-for-media-stream','--disable-dev-shm-usage','--use-file-for-fake-video-capture='+str(Path(a.video).resolve())]
with sync_playwright() as pw:
    browser=pw.chromium.launch(executable_path=os.getenv('CHROMIUM_PATH','/usr/bin/chromium'),headless=True,args=args)
    ctx=browser.new_context(permissions=['camera']);page=ctx.new_page();errors=[];page.on('pageerror',lambda e:errors.append(str(e)))
    page.goto('http://localhost:8765/',wait_until='networkidle');page.locator('#language').select_option('ISL')
    page.locator('#settings').click()
    page.locator('#liveIsl').uncheck()
    page.get_by_role('button', name='Close settings').click()
    page.locator('#start').click();expect(page.locator('#liveDot')).to_have_class('dot live',timeout=90000);expect(page.locator('#fps')).to_contain_text('Idle',timeout=60000)
    captures=[]
    for _ in range(a.count):
        # Align the start of capture near the next source video repetition.
        until=time.monotonic()+a.duration*2
        while time.monotonic()<until:
            t=page.locator('#video').evaluate('(e)=>e.currentTime')
            phase=(t%12)%a.duration
            if a.duration-.90<phase<a.duration-.55:break
            page.wait_for_timeout(60)
        page.locator('#capture').click();expect(page.locator('#capture')).to_be_disabled()
        expect(page.locator('#capture')).to_be_enabled(timeout=15000)
        candidate=page.locator('#candidate').inner_text();captures.append(candidate);print('capture',candidate,flush=True)
        if candidate!='—':page.locator('#accept').click()
    page.locator('#stop').click();assert page.locator('#video').evaluate('(e)=>e.srcObject===null')
    result={'captures':captures,'expected':'hello','errors':errors,'scope':'virtual prerecorded ISL clip, repeated captures; not independent samples'}
    Path(a.out).write_text(json.dumps(result,indent=2));print(result);browser.close()
