"""Local secure-context static server. No upload endpoints and loopback-only by default."""
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import argparse, hashlib
ROOT=(Path(__file__).resolve().parent/'public').resolve()
class Handler(SimpleHTTPRequestHandler):
    def __init__(self,*a,**kw):super().__init__(*a,directory=str(ROOT),**kw)
    def end_headers(self):
        self.send_header('Content-Security-Policy',"default-src 'self'; script-src 'self' 'wasm-unsafe-eval'; worker-src 'self' blob:; style-src 'self'; img-src 'self' data:; media-src 'self' blob:; connect-src 'self'; object-src 'none'; frame-ancestors 'none'; base-uri 'none'; form-action 'none'")
        self.send_header('Permissions-Policy','camera=(self), microphone=(), geolocation=(), payment=()')
        self.send_header('X-Content-Type-Options','nosniff')
        self.send_header('Referrer-Policy','no-referrer')
        self.send_header('Cross-Origin-Opener-Policy','same-origin')
        self.send_header('Cross-Origin-Resource-Policy','same-origin')
        super().end_headers()
    def send_head(self):
        host=self.headers.get('Host','localhost').split(':',1)[0].lower()
        if host not in {'localhost','127.0.0.1'}:
            self.send_error(403,'Loopback host required');return None
        try:
            path=Path(super().translate_path(self.path)).resolve()
            if not path.is_relative_to(ROOT):self.send_error(403,'Asset outside public root');return None
        except (OSError,RuntimeError):self.send_error(403,'Invalid asset path');return None
        return super().send_head()
    def list_directory(self,path):self.send_error(403);return None
    def do_POST(self):self.send_error(405)
def verify_assets():
    manifest=ROOT.parent/'ASSET-SHA256SUMS'
    for line in manifest.read_text(encoding='utf-8').splitlines():
        if not line.strip():continue
        digest,name=line.split('  ',1);file=(ROOT/name).resolve()
        if not file.is_relative_to(ROOT) or not file.is_file():raise ValueError('Invalid asset: '+name)
        if hashlib.sha256(file.read_bytes()).hexdigest()!=digest:raise ValueError('Checksum mismatch: '+name)
    print('Asset checksums verified.',flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--port',type=int,default=8765);p.add_argument('--verify',action='store_true',help='Check supplied asset hashes before starting');args=p.parse_args()
    if args.verify:verify_assets()
    print(f'SignBridge: http://localhost:{args.port}',flush=True)
    ThreadingHTTPServer(('127.0.0.1',args.port),Handler).serve_forever()
