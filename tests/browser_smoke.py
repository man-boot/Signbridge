"""Real browser smoke test with Chromium's synthetic camera (not a sign accuracy test)."""
from playwright.sync_api import sync_playwright, expect
import os
with sync_playwright() as p:
    b=p.chromium.launch(executable_path=os.getenv("CHROMIUM_PATH","/usr/bin/chromium"),headless=True,args=["--no-sandbox","--use-fake-device-for-media-stream","--use-fake-ui-for-media-stream","--disable-dev-shm-usage"])
    c=b.new_context(viewport={"width":1280,"height":900},permissions=["camera","clipboard-read","clipboard-write"])
    page=c.new_page();errors=[];external=[]
    page.on("pageerror",lambda err: errors.append(str(err)))
    page.on("request",lambda r: external.append(r.url) if not r.url.startswith(("http://localhost:8765/","blob:","data:")) else None)
    page.goto("http://localhost:8765/",wait_until="networkidle")
    page.get_by_role("button",name="Hello",exact=True).click()
    assert page.locator("#textOutput").input_value()=="Hello"
    page.locator("#undo").click();assert page.locator("#textOutput").input_value()==""
    page.locator("#language").select_option("ASL")
    expect(page.locator("#modelStatus")).to_contain_text("24",timeout=15000)
    page.locator("#settings").click();assert page.locator("#config").is_visible()
    page.locator("#config button").last.click()
    page.screenshot(path="/tmp/signbridge-desktop.png",full_page=True)
    page.locator("#start").click()
    expect(page.locator("#liveDot")).to_have_class("dot live",timeout=90000)
    expect(page.locator("#fps")).to_contain_text("ms",timeout=60000)
    page.wait_for_timeout(2500)
    print("Synthetic camera actual inference:",page.locator("#fps").inner_text(),page.locator("#cameraStatus").inner_text(),page.locator("#perf").inner_text())
    page.locator("#stop").click();assert page.locator("#video").evaluate("(e)=>e.srcObject===null")
    expect(page.locator("#offlineStatus")).to_have_text("Offline cache ready",timeout=60000)
    c.set_offline(True);page.reload(wait_until="networkidle");page.get_by_role("button",name="Thank you",exact=True).click();assert page.locator("#textOutput").input_value()=="Thank you"
    page.locator("#start").click();expect(page.locator("#liveDot")).to_have_class("dot live",timeout=90000);expect(page.locator("#fps")).to_contain_text("ms",timeout=60000);page.locator("#capture").click();expect(page.locator("#confidenceText")).to_contain_text("No confident isolated sign",timeout=15000);assert page.locator("#accept").is_disabled();page.locator("#stop").click()
    print("Offline camera inference passed.")
    c.set_offline(False)
    page.set_viewport_size({"width":390,"height":844});page.screenshot(path="/tmp/signbridge-mobile.png",full_page=True)
    assert page.evaluate("document.documentElement.scrollWidth<=innerWidth")
    assert not errors,errors
    assert not external,external
    print("Browser smoke passed: mobile layout, phrase/undo, settings, real WASM recognition loop, stop, zero off-origin requests.")
    b.close()
