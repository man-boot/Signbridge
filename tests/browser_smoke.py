"""Smoke test the simple phone-first UI and offline camera with fake input."""
from playwright.sync_api import sync_playwright, expect
import os
with sync_playwright() as p:
    b=p.chromium.launch(executable_path=os.getenv("CHROMIUM_PATH","/usr/bin/chromium"),headless=True,args=["--no-sandbox","--use-fake-device-for-media-stream","--use-fake-ui-for-media-stream","--disable-dev-shm-usage"])
    c=b.new_context(viewport={"width":390,"height":844},permissions=["camera","clipboard-read","clipboard-write"])
    page=c.new_page();errors=[];external=[]
    page.on("pageerror",lambda err: errors.append(str(err)))
    page.on("request",lambda r: external.append(r.url) if not r.url.startswith(("http://localhost:8765/","blob:","data:")) else None)
    page.goto("http://localhost:8765/",wait_until="networkidle")
    assert page.evaluate("document.documentElement.scrollWidth<=innerWidth")
    assert page.locator("#start").is_visible() and not page.locator("#capture").is_visible() and not page.locator("#stop").is_visible()
    assert not page.locator("#learn").is_visible() and not page.locator("#fps").is_visible()
    page.screenshot(path="/tmp/signbridge-v03-mobile.png",full_page=True)
    page.get_by_text("Quick phrases",exact=True).click()
    page.get_by_role("button",name="Hello",exact=True).click()
    assert page.locator("#textOutput").input_value()=="Hello"
    page.locator("#undo").click();assert page.locator("#textOutput").input_value()==""
    page.locator("#language").select_option("ASL")
    expect(page.locator("#modelStatus")).to_contain_text("24",timeout=15000)
    page.locator("#settings").click();assert page.locator("#config").is_visible()
    page.get_by_role("button",name="Close settings").click()
    page.locator("#start").click()
    expect(page.locator("#liveDot")).to_have_class("dot live",timeout=90000)
    expect(page.locator("#fps")).to_contain_text("ms",timeout=60000)
    page.wait_for_timeout(1500)
    print("Live ASL camera:",page.locator("#fps").inner_text(),page.locator("#perf").inner_text(),flush=True)
    page.locator("#stop").click();assert page.locator("#video").evaluate("(e)=>e.srcObject===null")
    expect(page.locator("#offlineStatus")).to_have_text("Offline cache ready",timeout=60000)
    c.set_offline(True);page.reload(wait_until="networkidle")
    page.locator("#language").select_option("ISL");page.locator("#start").click()
    expect(page.locator("#liveDot")).to_have_class("dot live",timeout=90000)
    expect(page.locator("#cameraStatus")).to_contain_text("Ready",timeout=60000)
    assert page.locator("#capture").is_visible() and page.locator("#fps").text_content().startswith("Idle")
    page.locator("#capture").click();expect(page.locator("#capture")).to_be_disabled()
    expect(page.locator("#capture")).to_be_enabled(timeout=20000)
    expect(page.locator("#confidenceText")).to_contain_text("Not sure",timeout=10000)
    assert page.locator("#accept").is_disabled()
    page.locator("#stop").click();assert page.locator("#video").evaluate("(e)=>e.srcObject===null")
    c.set_offline(False)
    assert not errors,errors
    assert not external,external
    print("PASS: mobile layout, reduced controls, phrase/undo, settings, ASL camera and offline ISL capture, abstention, stop, no off-origin requests.",flush=True)
    b.close()
