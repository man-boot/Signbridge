import {staticFeatures,frameFeatures,mlp,recognizeIsl,resample,validatePersonal,RecognitionSession} from './recognition.js';
const $=id=>document.getElementById(id),video=$('video'),overlay=$('overlay'),ctx=overlay.getContext('2d'),output=$('textOutput');
const phrases=[['Hello','नमस्ते'],['Thank you','धन्यवाद'],['Yes','हाँ'],['No','नहीं'],['Please help me','कृपया मेरी मदद करें'],['I need water','मुझे पानी चाहिए'],['I am hungry','मुझे भूख लगी है'],['I am fine','मैं ठीक हूँ'],['Where is the hospital?','अस्पताल कहाँ है?'],['I do not understand','मुझे समझ नहीं आया'],['Please wait','कृपया प्रतीक्षा करें'],['Goodbye','अलविदा']];
const inferenceCanvas=document.createElement('canvas');const inferenceContext=inferenceCanvas.getContext('2d',{alpha:false});
let frameHandle=0,frameKind='raf',stream=null,engine=null,worker=null,active=false,starting=false,generation=0,pending=false,facing='user',lastFrame=0,lastVideoTime=-1,current=null,ready=false,aslModel=null,islModel=null,recording=null,capture=null,personal=[],oldMessages=[],fpsCount=0,fpsStart=0,interval=83,measuredMs=0;
const session=new RecognitionSession();let engineMode='—',gpuBlocked=false,warmupPending=false,emptyHandFrames=0;
try { const saved=JSON.parse(localStorage.getItem('signbridge-personal-v1')||'[]');if(validatePersonal(saved))personal=saved; }catch{}
const setText=(id,s)=>{const e=$(id);if(e.textContent!==s)e.textContent=s;};
const setStatus=s=>setText('cameraStatus',s);
const modes={eco:{width:320,height:240,rate:15},balanced:{width:640,height:480,rate:20}};
function renderPhrases(){const container=$('phrases');container.replaceChildren();for(const [en,hi] of phrases){const b=document.createElement('button');b.textContent=$('outputLang').value==='hi-IN'?hi:en;b.onclick=()=>append({label:b.textContent,kind:'word'});container.append(b);}}
renderPhrases();
function clearCandidate(){current=null;setText('candidate','—');setText('confidenceText','Waiting for a clear sign');$('meter').value=0;$('accept').disabled=true;$('accept').hidden=true;}
function pushMessage(){oldMessages.push(output.value);if(oldMessages.length>40)oldMessages.shift();}
function append(c){if(!c)return;pushMessage();const space=c.kind==='letter'||!output.value||/\s$/.test(output.value)?'':' ';output.value=(output.value+space+c.label).slice(0,3000);output.scrollTop=output.scrollHeight;}
function liveMode(){return $('language').value==='ISL'?$('liveIsl').checked:$('auto').checked;}
function modelStatus(){const lang=$('language').value;$('capture').hidden=!active||lang!=='ISL'||$('liveIsl').checked;$('capture').disabled=$('capture').hidden||!!capture;$('space').hidden=lang!=='ASL';setText('modelStatus',lang==='ASL'?(aslModel?'24 static letters':'Model unavailable'):(islModel?islModel.labels.length+' research signs':'Personal signs'));setText('modeHint',liveMode()?(lang==='ASL'?'Hold each letter steady. Lower your hand to repeat.':'Sign one of 7 words, then pause or lower your hands. Check the text.'):(lang==='ASL'?'Show one ASL letter. Tap Add to confirm.':'Translate one ISL sign at a time.'));}
async function loadModels(){for(const [lang,file] of [['ASL','asl.json'],['ISL','isl.json']])try{const r=await fetch('./models/'+file);if(!r.ok)continue;const model=await r.json();if(model.language!==lang||!Array.isArray(model.labels))continue;if(lang==='ASL')aslModel=model;else islModel=model;}catch{}modelStatus();}
loadModels();modelStatus();
function handCount(){return $('language').value==='ASL'&&!$('twoHands').checked?1:2;}
async function initEngine(token){const numHands=handCount();try{
  if(typeof createImageBitmap!=='function'||typeof Worker!=='function')throw Error('Worker bitmap unavailable');
  const w=new Worker('./vision-worker.js');worker=w;
  const selectedDelegate=await new Promise((resolve,reject)=>{const timeout=setTimeout(()=>reject(Error('Model initialization timed out')),30000);w.onmessage=({data})=>{if(data.type==='ready'){clearTimeout(timeout);resolve(data.delegate||'CPU');}else if(data.type==='error'){clearTimeout(timeout);reject(Error(data.message));}};w.onerror=e=>{clearTimeout(timeout);reject(Error(e.message||'Worker unavailable'));};w.postMessage({type:'init',numHands,accel:gpuBlocked?'cpu':$('accel').value});});
  if(token!==generation){w.terminate();return;}
  w.onmessage=({data})=>{if(!active||token!==generation)return;pending=false;if(data.type==='result')processResult(data.hands,data.ms);else if(data.type==='error'){if(data.delegate==='GPU'&&!gpuBlocked){gpuBlocked=true;stopCamera('Hardware acceleration unavailable; using CPU.');startCamera();}else stopCamera('Recognition failed. Restart the camera.');}};
  engineMode='Worker · '+selectedDelegate;ready=true;
}catch(e){
  if(token!==generation)return;worker?.terminate();worker=null;
  setStatus('Loading compatibility mode…');
  const {FilesetResolver,HandLandmarker}=await import('./vendor/vision_bundle.mjs');
  const wasm=await FilesetResolver.forVisionTasks('./vendor/wasm');
  const native=await HandLandmarker.createFromOptions(wasm,{baseOptions:{modelAssetPath:'./models/hand_landmarker.task',delegate:'CPU'},runningMode:'VIDEO',numHands,minHandDetectionConfidence:.4,minHandPresenceConfidence:.4,minTrackingConfidence:.4});
  if(token!==generation){native.close();return;}engine=native;engineMode='Compatibility';ready=true;
}}
async function startCamera(){if(active||starting)return;const token=++generation;starting=true;$('start').disabled=true;$('start').textContent='Starting…';$('stop').hidden=false;$('stop').disabled=false;setStatus('Starting camera…');
  if(!navigator.mediaDevices?.getUserMedia){stopCamera('Camera requires HTTPS or localhost.');return;}
  try{
    const mode=modes[$('mode').value];interval=1000/mode.rate;
    const s=await navigator.mediaDevices.getUserMedia({audio:false,video:{facingMode:{ideal:facing},width:{ideal:mode.width},height:{ideal:mode.height},frameRate:{ideal:mode.rate,max:30}}});
    if(token!==generation){s.getTracks().forEach(t=>t.stop());return;}
    stream=s;video.srcObject=s;await video.play();if(token!==generation)return;
    $('empty').hidden=true;setStatus('Preparing local recognition…');if('serviceWorker' in navigator){try{await Promise.race([navigator.serviceWorker.ready,new Promise(r=>setTimeout(r,1800))]);}catch{}}await initEngine(token);if(token!==generation)return;
    active=true;starting=false;ready=true;warmupPending=true;$('start').hidden=true;modelStatus();$('liveDot').classList.add('live');$('flip').disabled=false;setText('perf',(mode===modes.eco?'Fast mode · 15 FPS target':'Detail mode · 20 FPS target')+' · '+engineMode);lastFrame=0;lastVideoTime=-1;measuredMs=0;emptyHandFrames=0;fpsCount=0;fpsStart=performance.now();refreshOfflineStatus();setStatus('Show your hands in the frame');scheduleFrame();
  }catch(e){if(token===generation)stopCamera(e.name==='NotAllowedError'?'Camera permission denied. Enable it in your browser and retry.':'Camera or model unavailable: '+String(e.message||e).slice(0,130));}}
function stopCamera(message='Camera off'){generation++;active=false;starting=false;ready=false;pending=false;warmupPending=false;cancelFrame();stream?.getTracks().forEach(t=>t.stop());stream=null;video.srcObject=null;worker?.terminate();worker=null;try{engine?.close();}catch{}engine=null;recording=null;capture=null;$('capture').disabled=true;$('capture').textContent='Translate one sign';session.reset();clearCandidate();ctx.clearRect(0,0,overlay.width,overlay.height);$('empty').hidden=false;$('start').disabled=false;$('start').hidden=false;$('start').textContent='Start camera';$('stop').disabled=true;$('stop').hidden=true;$('capture').hidden=true;$('flip').disabled=true;$('record').disabled=false;$('liveDot').classList.remove('live');$('fps').textContent='— FPS';setStatus(message);}
function scheduleFrame(){
  if(!active)return;
  if(typeof video.requestVideoFrameCallback==='function'){frameKind='video';frameHandle=video.requestVideoFrameCallback(loop);}
  else{frameKind='raf';frameHandle=requestAnimationFrame(loop);}
}
function cancelFrame(){if(frameKind==='video'&&typeof video.cancelVideoFrameCallback==='function')video.cancelVideoFrameCallback(frameHandle);else cancelAnimationFrame(frameHandle);}
function renderInferenceFrame(size){
  if(inferenceCanvas.width!==size.width||inferenceCanvas.height!==size.height){inferenceCanvas.width=size.width;inferenceCanvas.height=size.height;}
  inferenceContext.filter=$('lowLight').checked?'brightness(1.5)':'none';inferenceContext.drawImage(video,0,0,size.width,size.height);inferenceContext.filter='none';return inferenceCanvas;
}
function needsInference(){return warmupPending||!!recording||(!$('learnDialog').open&&($('language').value==='ASL'||$('liveIsl').checked||!!capture));}
function reducedSize(){
  const bound=modes[$('mode').value],w=video.videoWidth,h=video.videoHeight;
  if(!w||!h)return null;const ratio=Math.min(1,bound.width/w,bound.height/h);
  return {width:Math.max(2,Math.round(w*ratio)),height:Math.max(2,Math.round(h*ratio))};
}
async function loop(now){
  if(!active)return;scheduleFrame();const capturedGeneration=generation;
  const continuous=!capture&&!recording&&!warmupPending;const budget=continuous&&$('mode').value==='eco'?Math.max(interval,emptyHandFrames>=4?160:interval,Math.min(220,measuredMs*1.12)):interval;
  if(!needsInference()||pending||!ready||video.readyState<2||now-lastFrame<budget||lastVideoTime===video.currentTime)return;
  const size=reducedSize();if(!size)return;lastFrame=now;lastVideoTime=video.currentTime;pending=true;
  try{
    if(worker){
      let bitmap;if($('lowLight').checked)bitmap=await createImageBitmap(renderInferenceFrame(size));else try{bitmap=await createImageBitmap(video,{resizeWidth:size.width,resizeHeight:size.height,resizeQuality:'low'});}catch{bitmap=await createImageBitmap(renderInferenceFrame(size));}
      if(!active||capturedGeneration!==generation){bitmap.close();return;}
      worker.postMessage({type:'frame',bitmap,timestamp:now},[bitmap]);
    }else{
      renderInferenceFrame(size);
      const t=performance.now();const r=engine.detectForVideo(inferenceCanvas,now);
      if(capturedGeneration===generation){pending=false;processResult(r.landmarks,performance.now()-t);}
    }
  }catch(e){if(capturedGeneration===generation){pending=false;stopCamera('Recognition interrupted. Restart camera.');}}
}
function draw(hands){if(!$('skeleton').checked)return;const w=video.videoWidth,h=video.videoHeight;if(!w||!h)return;if(overlay.width!==w||overlay.height!==h){overlay.width=w;overlay.height=h;}ctx.clearRect(0,0,w,h);ctx.strokeStyle='#aeed80';ctx.fillStyle='#e9ffc7';ctx.lineWidth=2;for(const pts of hands){for(const [a,b] of [[0,1],[1,2],[2,3],[3,4],[0,5],[5,6],[6,7],[7,8],[5,9],[9,10],[10,11],[11,12],[9,13],[13,14],[14,15],[15,16],[13,17],[17,18],[18,19],[19,20],[0,17]]){ctx.beginPath();ctx.moveTo(pts[a].x*w,pts[a].y*h);ctx.lineTo(pts[b].x*w,pts[b].y*h);ctx.stroke();}for(const p of pts){ctx.beginPath();ctx.arc(p.x*w,p.y*h,2.5,0,Math.PI*2);ctx.fill();}}}
function displayCandidate(result){
  current=result;
  if(!result){clearCandidate();return;}
  setText('candidate',result.label);$('meter').value=Math.round(result.score*100);
  setText('confidenceText','Confirm before adding');
  $('accept').disabled=false;$('accept').hidden=false;
}
function showAutomatic(result){
  current=null;append(result);setText('candidate',result.label);$('meter').value=Math.round(result.score*100);setText('confidenceText','Added automatically · check the text');$('accept').hidden=true;$('accept').disabled=true;
}
function beginCapture(){
  if(!active||$('language').value!=='ISL'||$('liveIsl').checked||capture||recording)return;
  clearCandidate();session.reset(performance.now());const start=performance.now()+650;const duration=Number($('captureDuration').value);capture={start,end:start+duration,maxEnd:start+Math.max(duration,3500),frames:[]};
  $('capture').disabled=true;$('capture').textContent='Get ready…';setStatus('Get ready · sign when prompted');
}
function processCapture(feat,now){
  if(!capture)return false;
  if(now<capture.start){setStatus('Get ready · sign when prompted');return true;}
  if(now<capture.end||(capture.frames.length<7&&now<capture.maxEnd)){if(capture.frames.length<72)capture.frames.push(feat);$('capture').textContent='Translating…';setStatus('Perform one sign now');return true;}
  const captured=capture;capture=null;setText('fps','Idle · camera preview');$('capture').disabled=false;$('capture').textContent='Translate one sign';
  const result=recognizeIsl(islModel,captured.frames,personal.filter(x=>x.lang==='ISL'));
  if(result){displayCandidate(result);setStatus('Check the suggested sign, then tap Add');}
  else{clearCandidate();setText('confidenceText','Not sure. Try the sign again.');setStatus('Not sure · try again with hands clearly visible');}
  return true;
}
function processResult(hands,ms){
  if(!active)return;
  const wasWarm=warmupPending;
  warmupPending=false;
  if(lastFrame<session.since)return;
  emptyHandFrames=hands.length?0:emptyHandFrames+1;measuredMs=wasWarm?0:measuredMs?measuredMs*.8+ms*.2:ms;const now=lastFrame;fpsCount++;if(now-fpsStart>=1000){$('fps').textContent=Math.round(fpsCount*1000/(now-fpsStart))+' FPS · '+Math.round(measuredMs)+' ms';fpsCount=0;fpsStart=now;}
  draw(hands);const lang=$('language').value;
  if(wasWarm&&lang==='ISL'&&!capture&&!recording&&!$('liveIsl').checked){setStatus('Ready · tap Translate one sign');setText('fps','Idle · camera preview');return;}
  if(recording){
    if(now>=recording.start)recordExample(frameFeatures(hands),now);
    return;
  }
  if(!session.allows(now,$('learnDialog').open))return;
  if(lang==='ISL'){
    if(capture){processCapture(frameFeatures(hands),now);return;}
    if(!$('liveIsl').checked)return;
    const clip=session.words.update(frameFeatures(hands),now);
    setStatus(!hands.length?'Ready · show your hands':session.words.blocked?'Move to the next sign or lower your hands':'Watching · pause between signs');
    if(clip){
      const result=recognizeIsl(islModel,clip,personal.filter(x=>x.lang==='ISL'),true);
      const accepted=session.words.accept(result);
      if(accepted)showAutomatic(accepted);
      else if(!result){
        clearCandidate();
        setText('confidenceText','Not sure · try again');
      }
    }
    return;
  }

  if(!hands.length){
    session.letters.update(null);
    if(session.letters.absent>=3)session.frames=[];
    if(!liveMode())clearCandidate();
    setStatus('No hand found · move closer or improve lighting');
    return;
  }
  setStatus('Hand detected');
  let result=null;
  if(personal.length){
    const own=personal.filter(x=>x.lang==='ASL');
    if(own.length){
      result=session.personalAsl(frameFeatures(hands),now,own);
      if(result===undefined)return;
    }
  }
  if(!result&&aslModel&&hands.length===1)result=mlp(aslModel,staticFeatures(hands[0]));
  if(liveMode()){
    const stable=session.letters.update(result,true);
    if(stable)showAutomatic(stable);
  }else displayCandidate(result);
}

function recordExample(frame,now){
  recording.frames.push(frame);
  if(now-recording.start<1200)return;
  const r=recording;recording=null;$('record').disabled=false;
  if(r.frames.filter(f=>f[0]===1).length<5){
    setText('learnStatus','Not enough visible hands. Try again.');return;
  }
  if(personal.length>=160){
    setText('learnStatus','Personal sign limit reached. Delete old examples in Settings.');return;
  }
  personal.push({lang:r.lang,label:r.label,frames:resample(r.frames)});
  try{
    localStorage.setItem('signbridge-personal-v1',JSON.stringify(personal));
    const count=personal.filter(t=>t.lang===r.lang&&t.label===r.label).length;
    setText('learnStatus','Saved locally. '+count+' examples for '+r.label+'.');
  }catch{personal.pop();setText('learnStatus','Cannot save example on this device.');}
}
function resetRecognition(){
  capture=null;session.reset(performance.now());clearCandidate();
  $('capture').textContent='Translate one sign';modelStatus();
  const manual=active&&$('language').value==='ISL'&&!liveMode();
  if(manual)setText('fps','Idle · camera preview');
  else if(active)setText('fps','— FPS');
  if(active)setStatus(manual?'Ready · tap Translate one sign':'Ready · show your hands');
}
$('capture').onclick=beginCapture;
$('liveIsl').onchange=()=>{if($('language').value==='ISL')resetRecognition();};
$('auto').onchange=()=>{if($('language').value==='ASL')resetRecognition();};
$('skeleton').onchange=()=>{if(!$('skeleton').checked)ctx.clearRect(0,0,overlay.width,overlay.height);};
$('start').onclick=startCamera;$('stop').onclick=()=>stopCamera();$('flip').onclick=()=>{facing=facing==='user'?'environment':'user';stopCamera();video.classList.toggle('unmirrored',facing==='environment');overlay.classList.toggle('unmirrored',facing==='environment');startCamera();};
$('settings').onclick=()=>$('config').showModal();$('learn').onclick=()=>{if($('config').open)$('config').close();resetRecognition();$('learnStatus').textContent=active?'Ready for a recording.':'Start the camera before recording.';$('learnDialog').showModal();};$('learnDialog').onclose=()=>{recording=null;$('record').disabled=false;resetRecognition();};
$('record').onclick=()=>{if(!active||recording||capture){$('learnStatus').textContent='Start the camera first.';return;}const label=$('labelInput').value.trim();if(!label){$('learnStatus').textContent='Enter a sign name.';return;}recording={label,lang:$('language').value,start:performance.now(),frames:[]};$('record').disabled=true;$('learnStatus').textContent='Recording for 1.2 seconds…';};
$('language').onchange=()=>{const running=active||starting;resetRecognition();if(running){stopCamera();startCamera();}};$('twoHands').onchange=()=>{if((active||starting)&&$('language').value==='ASL'){stopCamera();startCamera();}};$('mode').onchange=()=>{if(active||starting){stopCamera();startCamera();}};$('accel').onchange=()=>{gpuBlocked=false;if(active||starting){stopCamera();startCamera();}};$('forget').onclick=()=>{personal=[];try{localStorage.removeItem('signbridge-personal-v1');}catch{}$('forget').textContent='Personal signs deleted';};
$('accept').onclick=()=>{append(current);if($('language').value==='ISL'){clearCandidate();setStatus('Ready · translate another sign');}};$('space').onclick=()=>{pushMessage();output.value=(output.value+' ').slice(0,3000);};$('undo').onclick=()=>{if(oldMessages.length)output.value=oldMessages.pop();};$('clear').onclick=()=>{pushMessage();output.value='';};$('outputLang').onchange=renderPhrases;
$('copy').onclick=async()=>{try{await navigator.clipboard.writeText(output.value);$('speechStatus').textContent='Copied.';}catch{$('speechStatus').textContent='Select and copy the message manually.';}};
$('speak').onclick=()=>{if(!output.value.trim())return;const synth=window.speechSynthesis;if(!synth){$('speechStatus').textContent='Speech is not supported on this browser.';return;}const lang=$('outputLang').value;const available=synth.getVoices().filter(v=>v.localService);const voice=available.find(v=>v.lang.toLowerCase()===lang.toLowerCase())||available.find(v=>v.lang.toLowerCase().startsWith(lang.slice(0,2)));if(!voice){$('speechStatus').textContent='No offline '+(lang==='hi-IN'?'Hindi':'English')+' voice installed. Text is still available.';return;}synth.cancel();const u=new SpeechSynthesisUtterance(output.value);u.voice=voice;u.lang=voice.lang;u.rate=Number($('rate').value);u.onerror=()=>{$('speechStatus').textContent='Local speech failed.';};synth.speak(u);$('speechStatus').textContent='Speaking using a local voice.';};
document.addEventListener('visibilitychange',()=>{if(document.hidden&&(active||starting))stopCamera('Camera stopped when tab was hidden.');});window.addEventListener('pagehide',()=>stopCamera());
async function refreshOfflineStatus(){if(!('serviceWorker' in navigator))return;try{const reg=await navigator.serviceWorker.ready;const activeWorker=reg.active;if(!activeWorker)return;const channel=new MessageChannel();const ready=await new Promise(resolve=>{const timer=setTimeout(()=>resolve(false),1500);channel.port1.onmessage=({data})=>{clearTimeout(timer);resolve(!!data.ready);};activeWorker.postMessage({type:'offline-status'},[channel.port2]);});setText('offlineStatus',ready?'Offline cache ready':'Start camera once online to prepare offline use');}catch{setText('offlineStatus','Offline cache unavailable');}}
if('serviceWorker'in navigator){navigator.serviceWorker.register('./sw.js').then(refreshOfflineStatus).catch(()=>setText('offlineStatus','Offline cache unavailable'));}
