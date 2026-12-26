const CACHE='signbridge-v5-20261226';
const COMMON=['./','./index.html','./style.css','./app.js','./recognition.js','./vision-worker.js','./manifest.webmanifest','./icon.svg','./models/asl.json','./models/isl.json','./models/hand_landmarker.task','./vendor/vision_bundle.mjs'];
// Same feature-detection bytes as the pinned MediaPipe FilesetResolver.
const SIMD_PROBE=new Uint8Array([0,97,115,109,1,0,0,0,1,5,1,96,0,1,123,3,2,1,0,10,10,1,8,0,65,0,253,15,253,98,11]);
async function runtimeAssets(){
  let simd=false;try{await WebAssembly.instantiate(SIMD_PROBE);simd=true;}catch{}
  const stem='./vendor/wasm/vision_wasm_'+(simd?'internal':'nosimd_internal');
  return [stem+'.js',stem+'.wasm'];
}
self.addEventListener('install',e=>e.waitUntil((async()=>{
  const cache=await caches.open(CACHE);
  await cache.addAll([...COMMON,...await runtimeAssets()]);
  await self.skipWaiting();
})()));
self.addEventListener('activate',e=>e.waitUntil(caches.keys().then(keys=>Promise.all(keys.filter(k=>k.startsWith('signbridge-')&&k!==CACHE).map(k=>caches.delete(k)))).then(()=>self.clients.claim())));
self.addEventListener('fetch',e=>{const u=new URL(e.request.url);if(e.request.method!=='GET'||u.origin!==location.origin)return;e.respondWith(caches.open(CACHE).then(c=>c.match(e.request).then(r=>r||fetch(e.request))));});
