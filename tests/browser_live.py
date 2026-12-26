"""Exercise real frames via Chromium's virtual camera, with no inference mocks.

Supply a held ASL Y image or spaced INCLUDE hello clips as a Y4M file.
ISL may abstain. Each expected clip should have a no-hand gap after it.
"""
import argparse
import json
import os
import time
from pathlib import Path
from playwright.sync_api import sync_playwright, expect

parser = argparse.ArgumentParser()
parser.add_argument("video", type=Path)
parser.add_argument("--lang", choices=["ASL", "ISL"], required=True)
parser.add_argument("--seconds", type=float, default=25)
parser.add_argument("--personal", action="store_true",
                    help="Teach the held Y fixture as a personal template in ISL mode")
parser.add_argument("--clips", type=int, default=1)
args = parser.parse_args()
assert args.video.is_file()
base = "http://localhost:8765/"
flags = ["--no-sandbox", "--use-fake-device-for-media-stream",
         "--use-fake-ui-for-media-stream", "--disable-dev-shm-usage",
         "--use-file-for-fake-video-capture=" + str(args.video.resolve())]
with sync_playwright() as pw:
    browser = pw.chromium.launch(executable_path=os.getenv("CHROMIUM_PATH", "/usr/bin/chromium"),
                                 headless=True, args=flags)
    page = browser.new_page(permissions=["camera"], viewport={"width": 390, "height": 844})
    errors, external = [], []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.on("request", lambda r: external.append(r.url) if not r.url.startswith((base, "blob:", "data:")) else None)
    page.goto(base, wait_until="networkidle")
    page.locator("#language").select_option(args.lang)
    page.get_by_role("button", name="Start camera").click()
    expect(page.locator("#liveDot")).to_have_class("dot live", timeout=90000)
    output = page.get_by_role("textbox", name="Translation text")
    expect(output).to_be_editable()
    if args.personal:
        assert args.lang == "ISL"
        expect(page.locator("#cameraStatus")).to_contain_text("Watching", timeout=60000)
        page.locator("#settings").click()
        page.locator("#learn").click()
        page.locator("#labelInput").fill("fixture")
        page.locator("#record").click()
        expect(page.locator("#learnStatus")).to_contain_text("Saved locally", timeout=10000)
        expect(output).to_have_value("")
        page.get_by_role("button", name="Close", exact=True).click()
        expect(output).to_have_value("fixture", timeout=15000)
    changes = []
    observations = []
    last = ""
    deadline = time.monotonic() + args.seconds + 60
    while time.monotonic() < deadline:
        page.wait_for_timeout(200)
        seconds, status, value = page.evaluate("""() => [
          document.querySelector('#video').currentTime,
          document.querySelector('#cameraStatus').textContent,
          document.querySelector('#textOutput').value
        ]""")
        if not observations or observations[-1][1] != status:
            observations.append([round(seconds, 2), status])
        if value != last:
            last = value
            changes.append([round(seconds, 2), last])
        assert not page.locator("#accept").is_visible() and not page.locator("#capture").is_visible()
        if seconds >= args.seconds:
            break
        expect(page.locator("#liveDot")).to_have_class("dot live")
    else:
        raise AssertionError("Virtual camera clock stalled")
    expect(page.locator("#fps")).to_contain_text("ms")
    print(json.dumps(dict(lang=args.lang, changes=changes, text=last, observations=observations,
                          engine=page.locator("#perf").text_content(),
                          fps=page.locator("#fps").text_content(), errors=errors, external=external)), flush=True)
    if args.lang == "ASL":
        assert last == "Y", changes
        page.locator("#undo").click()
        expect(output).to_have_value("")
        page.locator("#settings").click()
        page.locator("#auto").uncheck()
        page.get_by_role("button", name="Close settings").click()
        expect(page.locator("#candidate")).to_have_text("Y", timeout=15000)
        expect(output).to_have_value("")
        page.get_by_role("button", name="Add", exact=True).click()
        expect(output).to_have_value("Y")
    elif args.personal:
        assert last == "fixture"
        page.locator("#settings").click()
        page.locator("#liveIsl").uncheck()
        page.get_by_role("button", name="Close settings").click()
        page.locator("#capture").click()
        expect(page.locator("#candidate")).to_have_text("fixture", timeout=15000)
        expect(output).to_have_value("fixture")
        page.locator("#accept").click()
        expect(output).to_have_value("fixture fixture")
    else:
        assert any("Watching" in status for _, status in observations), observations
        assert all(word == "hello" for word in last.split()) and len(last.split()) <= args.clips, changes
    page.locator("#stop").click()
    assert page.locator("#video").evaluate("v=>v.srcObject===null")
    assert not errors and not external, (errors, external)
    browser.close()
