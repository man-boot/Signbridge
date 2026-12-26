"""Check server hardening against a temporary loopback-only test instance."""
import subprocess,sys,time,urllib.request,urllib.error
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
port=8767
process=subprocess.Popen([sys.executable,str(ROOT/'serve.py'),'--port',str(port)],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
base=f'http://127.0.0.1:{port}/'
def request(path='',method='GET',headers=None):
    try:
        with urllib.request.urlopen(urllib.request.Request(base+path,method=method,headers=headers or {}),timeout=5) as res:return res.status,res.headers
    except urllib.error.HTTPError as e:return e.code,e.headers
try:
    for _ in range(20):
        try:status,headers=request();break
        except OSError:time.sleep(.1)
    assert status==200
    assert "script-src 'self' 'wasm-unsafe-eval'" in headers['Content-Security-Policy']
    assert 'unsafe-inline' not in headers['Content-Security-Policy']
    assert 'microphone=()' in headers['Permissions-Policy']
    assert request('vendor/')[0]==403
    assert request('',method='POST')[0]==405
    assert request('',headers={'Host':'evil.example'})[0]==403
    status,headers=request('vendor/wasm/vision_wasm_internal.wasm','HEAD');assert status==200 and 'application/wasm' in headers['Content-Type']
    print('HTTP security: CSP, camera-only policy, blocked directory listing, rejected POST and foreign Host, WASM MIME PASS')
finally:
    process.terminate();process.wait(timeout=10)
