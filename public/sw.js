const CACHE='signbridge-v10-20261226';
const SHELL=['./','./index.html','./style.css','./app.js','./recognition.js','./vision-worker.js','./manifest.webmanifest','./icon.svg','./models/asl.json','./models/isl.json','./vendor/vision_bundle.mjs'];
const SIMD_PROBE=new Uint8Array([0,97,115,109,1,0,0,0,1,5,1,96,0,1,123,3,2,1,0,10,10,1,8,0,65,0,253,15,253,98,11]);
let runtimePromise;
function runtimeAssets(){return runtimePromise||(runtimePromise=(async()=>{
  let simd=false;try{await WebAssembly.instantiate(SIMD_PROBE);simd=true;}catch{}
  const stem='./vendor/wasm/vision_wasm_'+(simd?'internal':'nosimd_internal');
  return ['./models/hand_landmarker.task',stem+'.js',stem+'.wasm'];
})());}
// Load the interface quickly. Camera assets are cached once when first used,
// rather than downloading large WASM files in parallel with camera startup.
self.addEventListener('install',e=>e.waitUntil((async()=>{const c=await caches.open(CACHE);await c.addAll(SHELL);await self.skipWaiting();})()));
self.addEventListener('activate',e=>e.waitUntil(caches.keys().then(keys=>Promise.all(keys.filter(k=>k.startsWith('signbridge-')&&k!==CACHE).map(k=>caches.delete(k)))).then(()=>self.clients.claim())));
self.addEventListener('fetch',e=>{
  const u=new URL(e.request.url);if(e.request.method!=='GET'||u.origin!==location.origin)return;
  e.respondWith((async()=>{const c=await caches.open(CACHE);const saved=await c.match(e.request);if(saved)return saved;
    const response=await fetch(e.request);const runtime=await runtimeAssets();const allowed=runtime.some(p=>new URL(p,self.location.href).href===u.href);
    const type=response.headers.get('content-type')||'';
    if(allowed&&response.ok&&!response.redirected&&!type.includes('text/html')){try{await c.put(e.request,response.clone());}catch{}}
    return response;
  })());
});
self.addEventListener('message',e=>{if(e.data?.type!=='offline-status'||!e.ports?.[0])return;
  e.waitUntil((async()=>{const c=await caches.open(CACHE),files=await runtimeAssets();const hits=await Promise.all(files.map(f=>c.match(f)));e.ports[0].postMessage({ready:hits.every(Boolean)});})());
});
