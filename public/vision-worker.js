// Classic worker: MediaPipe's WASM loader may use importScripts.
let landmarker,delegate='CPU';
function hardwareWebGL(){
  if(typeof OffscreenCanvas!=='function')return false;
  let gl;
  try{
    gl=new OffscreenCanvas(8,8).getContext('webgl2',{powerPreference:'high-performance'});
    if(!gl)return false;
    const info=gl.getExtension('WEBGL_debug_renderer_info');
    const renderer=String(info?gl.getParameter(info.UNMASKED_RENDERER_WEBGL):gl.getParameter(gl.RENDERER));
    // Do not send compute to software OpenGL; it can be slower than WASM CPU.
    return !/swiftshader|llvmpipe|softpipe|software|offscreen mesa/i.test(renderer);
  }catch{return false;}finally{try{gl?.getExtension('WEBGL_lose_context')?.loseContext();}catch{}}
}
onmessage=async({data})=>{
  if(data.type==='init'){
    try{
      const {FilesetResolver,HandLandmarker}=await import('./vendor/vision_bundle.mjs');
      const wasm=await FilesetResolver.forVisionTasks(new URL('./vendor/wasm',location.href).href);
      const opt=d=>({baseOptions:{modelAssetPath:new URL('./models/hand_landmarker.task',location.href).href,delegate:d},runningMode:'VIDEO',numHands:data.numHands===1?1:2,minHandDetectionConfidence:.4,minHandPresenceConfidence:.4,minTrackingConfidence:.4});
      if(data.accel!=='cpu'&&hardwareWebGL()){
        try{landmarker=await HandLandmarker.createFromOptions(wasm,opt('GPU'));delegate='GPU';}catch{landmarker=null;}
      }
      if(!landmarker){landmarker=await HandLandmarker.createFromOptions(wasm,opt('CPU'));delegate='CPU';}
      postMessage({type:'ready',delegate});
    }catch(e){postMessage({type:'error',message:String(e).slice(0,300),delegate});}
  }else if(data.type==='frame'){
    try{const t=performance.now();const result=landmarker.detectForVideo(data.bitmap,data.timestamp);postMessage({type:'result',hands:result.landmarks,ms:performance.now()-t});}
    catch(e){postMessage({type:'error',message:String(e).slice(0,300),delegate});}
    finally{data.bitmap?.close();}
  }
};
