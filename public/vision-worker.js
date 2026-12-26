// Classic worker: MediaPipe's WASM loader may use importScripts.
let landmarker;
onmessage=async({data})=>{
  if(data.type==='init'){
    try{
      const {FilesetResolver,HandLandmarker}=await import('./vendor/vision_bundle.mjs');
      const wasm=await FilesetResolver.forVisionTasks(new URL('./vendor/wasm',location.href).href);
      landmarker=await HandLandmarker.createFromOptions(wasm,{baseOptions:{modelAssetPath:new URL('./models/hand_landmarker.task',location.href).href,delegate:'CPU'},runningMode:'VIDEO',numHands:data.numHands===1?1:2,minHandDetectionConfidence:.4,minHandPresenceConfidence:.4,minTrackingConfidence:.4});
      postMessage({type:'ready'});
    }catch(e){postMessage({type:'error',message:String(e).slice(0,300)});}
  }else if(data.type==='frame'){
    try{const t=performance.now();const result=landmarker.detectForVideo(data.bitmap,data.timestamp);postMessage({type:'result',hands:result.landmarks,ms:performance.now()-t});}
    catch(e){postMessage({type:'error',message:String(e).slice(0,300)});}
    finally{data.bitmap?.close();}
  }
};
