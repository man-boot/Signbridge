"""Measure idle preview vs active isolated capture, no real user camera."""
import os,time,json,argparse,psutil
from pathlib import Path
from playwright.sync_api import sync_playwright,expect
p=argparse.ArgumentParser();p.add_argument('--out',required=True);a=p.parse_args()
def stats():
    rss=pss=cpu=0
    for proc in psutil.Process().children(recursive=True):
        try:
            if 'chromium' not in proc.name().lower() and 'chrome' not in proc.name().lower():continue
            mem=proc.memory_full_info();rss+=mem.rss;pss+=getattr(mem,'pss',0);t=proc.cpu_times();cpu+=t.user+t.system
        except (psutil.NoSuchProcess,psutil.AccessDenied):pass
    return {'rss_mib':round(rss/1048576,1),'pss_mib':round(pss/1048576,1),'cpu':cpu}
with sync_playwright() as p:
    browser=p.chromium.launch(executable_path=os.getenv('CHROMIUM_PATH','/usr/bin/chromium'),headless=True,args=['--no-sandbox','--use-fake-device-for-media-stream','--use-fake-ui-for-media-stream','--disable-dev-shm-usage'])
    c=browser.new_context(viewport={'width':390,'height':844},permissions=['camera']);page=c.new_page();errors=[];page.on('pageerror',lambda e:errors.append(str(e)))
    page.goto('http://localhost:8765/',wait_until='networkidle');page.locator('#language').select_option('ISL')
    page.locator('#settings').click()
    page.locator('#liveIsl').uncheck()
    page.get_by_role('button', name='Close settings').click()
    page.locator('#start').click()
    expect(page.locator('#liveDot')).to_have_class('dot live',timeout=90000);expect(page.locator('#cameraStatus')).to_contain_text('Ready',timeout=60000)
    page.wait_for_timeout(1500);before=stats();t=time.monotonic();page.wait_for_timeout(5000);after=stats();seconds=time.monotonic()-t
    assert page.locator('#fps').text_content().startswith('Idle')
    before_capture=stats();t=time.monotonic();page.locator('#capture').click();expect(page.locator('#capture')).to_be_enabled(timeout=20000);duration=time.monotonic()-t;after_capture=stats()
    assert page.locator('#candidate').text_content()=='—'
    page.locator('#stop').click()
    result={'idle_cpu_cores':round((after['cpu']-before['cpu'])/seconds,3),'capture_cpu_cores':round((after_capture['cpu']-before_capture['cpu'])/duration,3),'idle_pss_mib':after['pss_mib'],'capture_duration_sec':round(duration,2),'engine':page.locator('#perf').text_content(),'errors':errors,'result':'abstained (synthetic no hands)'}
    Path(a.out).write_text(json.dumps(result,indent=2)+'\n');print(result,flush=True);browser.close()
