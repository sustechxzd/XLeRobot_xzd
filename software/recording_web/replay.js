// The video player never sends actuator values. Video time is relative to each episode's own file offset.
(()=>{
 const dialog=$('replay'), library=$('library'), episodes=$('episode');
 const streams=$('streams'), seek=$('seek'), status=$('replayStatus');
 const labels={head:'头部',head_rgb:'头部',left_wrist:'左腕',right_wrist:'右腕'};
 const joints=['肩部旋转','肩部抬升','肘部弯曲','腕部弯曲','腕部旋转','夹爪'].map(name=>{
   const row=$('joints').insertRow();
   row.insertCell().textContent=name;
   return [row.insertCell(),row.insertCell()];
 });
 let datasets=[], videos=[], fps, rows=[], tick, generation=0, playing=false, current=-1;
 const time=seconds=>clock(seconds)+'.'+Math.floor((seconds%1)*10);
 function pause(){
   playing=false;
   cancelAnimationFrame(tick);
   videos.forEach(({video})=>video.pause());
   $('play').textContent='▶ 视频预览';
 }
 function clear(){
   generation++;
   pause();
   for(const {video} of videos){
     video.onerror=null;
     video.removeAttribute('src');
     video.load();
   }
   videos=[];
   rows=[];
   current=-1;
   streams.replaceChildren();
   $('driveBar').hidden=true;
   $('replayBody').hidden=true;
 }
 function display(index){
   if(index===current||!rows.length)return;
   current=index;
   seek.value=index;
   $('elapsed').textContent=time(index/fps)+' / '+time(rows.length/fps);
   $('frameNum').textContent=(index+1)+' / '+rows.length+' 帧';
   const values=rows[index];
   joints.forEach(([left,right],i)=>{
     left.textContent=values[i].toFixed(2);
     right.textContent=values[i+6].toFixed(2);
   });
   $('linear').textContent=values[12].toFixed(3);
   $('turn').textContent=values[13].toFixed(3);
   $('prev').disabled=index===0;
   $('next').disabled=index===rows.length-1;
 }
 function jump(index){
   pause();
   if(!rows.length)return;
   index=Math.max(0,Math.min(index,rows.length-1));
   for(const {video,offset} of videos)video.currentTime=offset+(index+0.5)/fps;
   display(index);
 }
 function sync(){
   if(!playing)return;
   const master=videos[0];
   const t=Math.max(0,master.video.currentTime-master.offset);
   if(master.video.ended||t>=rows.length/fps){jump(rows.length-1);return}
   display(Math.min(rows.length-1,Math.floor(t*fps)));
   for(const {video,offset} of videos.slice(1)){
     if(!video.seeking&&Math.abs(video.currentTime-offset-t)>0.08)video.currentTime=offset+t;
   }
   tick=requestAnimationFrame(sync);
 }
 async function play(){
   if(playing){pause();return}
   if(!rows.length)return;
   if(current===rows.length-1)jump(0);
   const id=generation;
   playing=true;
   $('play').textContent='Ⅱ 暂停';
   try{
     await Promise.all(videos.map(({video})=>video.play()));
     if(id===generation&&playing){cancelAnimationFrame(tick);sync()}
   }catch{
     if(id===generation&&playing){pause();status.textContent='视频无法播放，请检查浏览器的解码支持。'}
   }
 }
 async function json(url){
   const response=await fetch(url);
   if(!response.ok)throw Error('无法读取录制数据，请重新打开回放窗口。');
   return response.json();
 }
 async function load(){
   clear();
   const id=generation;
   const ds=datasets[library.selectedIndex], ep=ds.episodes[episodes.selectedIndex];
   const base='/replay/'+encodeURIComponent(ds.name)+'/'+ep.index+'/';
   fps=ds.fps;
   status.textContent='正在读取视频和动作…';
   try{
     const data=await json(base+'actions');
     if(id!==generation)return;
     if(data.length!==ep.frames||data.some(row=>row.length!==14))throw Error('动作帧与回合信息不匹配。');
     rows=data;
     for(const [name,offset] of Object.entries(ep.views)){
       const figure=document.createElement('figure'),video=document.createElement('video');
       const label=document.createElement('figcaption');
       label.textContent=labels[name];
       video.muted=true;video.playsInline=true;video.preload='auto';
       video.playbackRate=+$('rate').value;
       video.onloadedmetadata=()=>{
         if(id===generation)video.currentTime=offset+(Math.max(current,0)+0.5)/fps;
       };
       video.onerror=()=>{
         if(id!==generation)return;
         pause();status.textContent=labels[name]+'视频无法加载，请检查文件和浏览器解码支持。';
       };
       video.src=base+name;
       figure.append(video,label);
       streams.append(figure);
       figure.title='点击切换主视角';
       figure.onclick=()=>{if(figure!==streams.firstChild)streams.prepend(figure)};
       videos.push({video,offset});
     }
     streams.className=['','single','dual','triple'][videos.length];
     seek.max=rows.length-1;
     $('taskText').textContent=ep.task;
     $('replayBody').hidden=false;
     $('driveBar').hidden=false;
     $('motionSpeed').value='0.5';
     updateSummary();
     status.textContent='';
     display(0);
   }catch(e){if(id===generation)status.textContent=e.message}
 }
 function selectDataset(){
   const ds=datasets[library.selectedIndex];
   library.title=ds.name;
   episodes.replaceChildren(...ds.episodes.map(ep=>new Option(
     '第 '+(ep.index+1)+' 回合 · '+time(ep.frames/ds.fps)+' · '+ep.frames+' 帧',ep.index)));
   episodes.selectedIndex=ds.episodes.length-1;
   load();
 }
 $('openReplay').onclick=async()=>{
   clear();
   const id=generation;
   library.replaceChildren();episodes.replaceChildren();
   status.textContent='正在查找已保存的回合…';
   dialog.showModal();
   try{
     const list=await json('/replay');
     if(id!==generation)return;
     datasets=list;
     if(!list.length){status.textContent='暂无可回放的记录，请先保留回合并结束录制会话。';return}
     library.replaceChildren(...list.map(ds=>new Option(
       ds.date+' · '+(ds.name.includes('depth')?'深度版':'RGB')+' · '+ds.episodes.length+' 回合',ds.name)));
     selectDataset();
   }catch(e){if(id===generation)status.textContent=e.message}
 };
 library.onchange=selectDataset;
 episodes.onchange=load;
 $('play').onclick=play;
 $('prev').onclick=()=>jump(current-1);
 $('next').onclick=()=>jump(current+1);
 seek.oninput=()=>jump(+seek.value);
 $('rate').onchange=()=>videos.forEach(({video})=>video.playbackRate=+$('rate').value);
 let socket=null, pulse=null, starting=false, requestedStop=false;
 const panel=$('motionPanel');
 function updateSummary(){
   if(!rows.length)return;
   const travel=rows.reduce((sum,row)=>sum+Math.abs(row[12]),0)/fps;
   const turn=rows.reduce((sum,row)=>sum+Math.abs(row[13]),0)/fps;
   const arms=rows.some(row=>row.slice(0,12).some((v,i)=>Math.abs(v-rows[0][i])>0.001));
   $('driveSummary').textContent=(state.phase==='preview'?'请先关闭相机预览。':'')+
     (arms?'双臂 / 夹爪有动作':'双臂和夹爪保持首帧目标')+' · 底盘累计约 '+travel.toFixed(2)+' 米 / '+turn.toFixed(0)+'°';
   $('drive').disabled=state.phase!=='idle'||starting||!online;
 }
 function halt(){
   requestedStop=true;
   clearInterval(pulse);
   if(socket)socket.close();
   if(state.mode==='motion'&&state.phase!=='idle')command('stop');
   $('motionTitle').textContent='正在停止，请确认机器人已停稳';
 }
 function updateMotion(){
   if(dialog.open)updateSummary();
   const running=state.mode==='motion'&&state.phase!=='idle';
   if(!online&&socket&&!requestedStop)halt();
   if(running){
     if(!panel.open)panel.showModal();
     if(!requestedStop)$('motionTitle').textContent=({starting:'正在校验回合与设备',countdown:'即将使能电机 · '+state.seconds+' 秒',
       aligning:'底盘静止 · 双臂对齐首帧',moving:'实机回放中',stopping:'正在停止'})[state.phase];
     $('motionDetail').textContent=state.source+' · 第 '+(state.episode+1)+' 回合 · '+state.speed+'× · '+(state.frames||0)+' / '+(state.limit||'—')+' 帧';
     $('motionProgress').max=state.limit||1;
     $('motionProgress').value=state.frames||0;
   }else if(!starting&&!socket&&online){
     panel.close();
     requestedStop=false;
   }
 }
 $('drive').onclick=async()=>{
   if(state.phase!=='idle'||starting||!rows.length)return;
   pause();
   const ds=datasets[library.selectedIndex], ep=ds.episodes[episodes.selectedIndex];
   const speed=+$('motionSpeed').value;
   const payload={confirmed:true,dataset:ds.name,episode:ep.index,speed,session:state.session};
   const message=ds.date+' · 第 '+(ep.index+1)+' 回合 · '+speed+'× · 约 '+(rows.length/fps/speed).toFixed(1)+' 秒。\n'+
     $('driveSummary').textContent+'。\n\n将从首帧对齐并执行整段动作，不从视频进度处开始。底盘无定位纠偏、无避障，结束或停止后释放手臂扭矩。请确认起点、朝向和场景一致，清空路径，确保急停可用。';
   if(!await confirmAction('确认驱动真实机器人？',message))return;
   if(!dialog.open||document.hidden||!online||state.phase!=='idle'||payload.session!==state.session)return;
   starting=true;requestedStop=false;
   dialog.close();
   $('motionTitle').textContent='正在连接回放服务';
   $('motionDetail').textContent=ds.date+' · 第 '+(ep.index+1)+' 回合';
   $('motionProgress').value=0;
   panel.showModal();
   const ws=new WebSocket('ws://'+location.host+'/motion');
   socket=ws;
   ws.onopen=()=>{if(!requestedStop)ws.send(JSON.stringify(payload))};
   ws.onmessage=e=>{
     if(e.data!=='ready'){
       status.textContent=JSON.parse(e.data).error;
       return;
     }
     const send=()=>{
       if(document.hidden||requestedStop){halt();return}
       if(ws.readyState===WebSocket.OPEN)ws.send('pulse');
     };
     pulse=setInterval(send,120);
     send();
     refresh();
   };
   ws.onerror=()=>{status.textContent='实机回放连接失败，请检查工作台服务。'};
   ws.onclose=async()=>{
     clearInterval(pulse);
     socket=null;starting=false;
     await refresh();
     updateMotion();
     if(status.textContent)alert(status.textContent);
   };
 };
 $('halt').onclick=halt;
 panel.oncancel=e=>{e.preventDefault();halt()};
 window.addEventListener('studio-state',updateMotion);
 window.addEventListener('pagehide',()=>{if(socket)halt()});
 document.addEventListener('visibilitychange',()=>{if(document.hidden&&socket)halt()});
 $('closeReplay').onclick=()=>dialog.close();
 dialog.onclose=clear;
})();
