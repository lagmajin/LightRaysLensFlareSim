const $=id=>document.getElementById(id), view=$('view')
const looks=[
 ['シネマ','#67caff',85,52,89,66,28,80,0],
 ['夕陽','#ff9848',93,85,18,74,12,91,15],
 ['ネオン','#c087ff',78,44,100,91,6,65,30],
 ['星光','#dfeaff',70,27,0,22,8,100,0],
 ['オーロラ','#50ffca',72,64,45,85,45,46,9]
]
let selected=0, x=.37,y=.42, photo, frame
const fields=['光源','カラー','強度','ブルーム','ストリーク','ゴースト','光芒の本数','長さ','回転','ボケの強度','ボケ径','移動幅','汚れ','傷']
function choose(n){
 pause();index=0;selected=n;x=.37;y=.42
 $('controls').replaceChildren()
 let group
 fields.forEach((name,j)=>{
 if(!j)return
 if([1,3,6,9,11,12].includes(j)){
 group=document.createElement('section')
 group.innerHTML='<h2>'+({1:'光源',3:'レンズフレア',6:'光芒',9:'レンズボケ',11:'モーション',12:'レンズ表面'})[j]+'</h2>'
 $('controls').append(group)
 }
 let row=document.createElement('label'),input=document.createElement('input'),out=document.createElement('output')
 row.className='row';row.htmlFor=input.id='f'+j;row.append(name);group.append(row)
 input.type=j===1?'color':'range'
 input.max=j===8?180:j===6?64:100
 input.value=looks[n][j]??[58,55,76,0,0][j-9]
 if(j===1)row.append(input)
 else{row.append(out);group.append(input)}
 input.oninput=()=>{
 out.value=input.value+(j===8?'°':j===6?'':'%')
 input.style.background='linear-gradient(to right,var(--accent) '+100*input.value/input.max+'%,#363a44 0)'
 schedule()
 }
 input.oninput()
 })
 Array.from($('presets').children).forEach((b,k)=>b.classList.toggle('active',k===n))
}
function draw(canvas,values,u,v,bg,phase=0){
 const c=canvas.getContext('2d'), w=canvas.width,h=canvas.height,S=Math.hypot(w,h)/1100
 let [,color,p,b,s,g,count,len,rotation]=values
 let seed=852
 const rand=()=> (seed=seed*16807%2147483647)/2147483647
 c.save()
 c.fillStyle='#02040a';c.fillRect(0,0,w,h)
 if(bg){let z=Math.max(w/bg.width,h/bg.height);c.drawImage(bg,(w-bg.width*z)/2,(h-bg.height*z)/2,bg.width*z,bg.height*z)}
 c.scale(S,S)
 c.globalCompositeOperation='lighter'
 const X=u*w/S,Y=v*h/S
 c.translate(X,Y)
 function glow(a,d,r,t,col,alpha,ring=false){
 if(!r||!t||!alpha||!p)return
 c.save();c.translate(a,d);c.scale(r,t)
 let grad=c.createRadialGradient(0,0,0,0,0,1)
 for(let [k,m] of (ring?[[0,.04],[.81,.09],[.96,.5],[.98,1],[1,0]]:[[0,1],[.12,.58],[.35,.21],[.7,.045],[1,0]]))
 grad.addColorStop(k,col+Math.min(255,Math.round(m*alpha*2.55*p/85)).toString(16).padStart(2,'0'))
 c.fillStyle=grad;c.fillRect(-1,-1,2,2);c.restore()
 }
 // Keep the background in sensor coordinates. Never reseed from frame time.
 c.save()
 c.translate(-X,-Y)
 if(!bg)for(let i=0;i<1000;i++){
 let a=rand()*w/S,d=rand()*h/S,r=.2+rand()**6*1.35
 c.globalAlpha=rand()*.45;c.fillStyle=i%3?color:'#ffffff'
 c.beginPath();c.arc(a,d,r,0,7);c.fill()
 }
 c.restore()
 seed=321
 const strength=values[9]??58, radius=values[10]??55
 for(let i=0;i<72;i++){
   const depth=rand(), ax=rand(), ay=rand()
   const a=ax*w/S-X+depth*15*Math.sin(phase+6*ax)
   const d=ay*h/S-Y+depth*8*Math.cos(phase+6*ay)
   const r=2+radius*depth**3*(.3+rand()*.75)
   const col=[color,'#ffae65','#6e83ff',color][i%4]
   const intensity=strength*(.08+rand()**3*.7)*(1-.55*depth)
   c.save()
   c.translate(a,d)
   c.rotate(Math.atan2(ay-.5,ax-.5))
   c.scale(1-.65*((ax-.5)**2+(ay-.5)**2),1)
   glow(0,0,r,r,col,intensity,true)
   glow(0,0,r*1.65,r*1.65,col,intensity*.68)
   c.restore()
 }
 seed=852
 glow(0,0,620,460,color,b*.47)
 glow(0,0,235,235,color,b*.99)
 for(let i=0;i<count;i++){
 c.save();c.rotate(rotation*Math.PI/180+2*Math.PI*i/count)
 let L=(.6+rand()*3.9)*len
 glow(L*.37,0,L*.67,rand()*2+.5,color,32)
 glow(L*.36,0,L*.7,rand()*16+5,color,8)
 c.restore()
 }
 for(let i=0;i<180;i++){
 c.save();c.rotate(rand()*Math.PI*2)
 if(count)glow(0,0,rand()*len*2.6,.25+rand(),color,rand()*13)
 c.restore()
 }
 for(let [offset,r,t,k] of [[0,830,27,.5],[0,900,2.4,1],[0,650,.8,1.4],[-6,540,1,.45],[8,470,2,.35],[-20,430,5,.12],[17,620,6,.14]])
 glow(0,offset,r,t,color,s*k)
 // Internal reflections along the optical axis
 for(let [z,r,col,k] of [[-1,65,color,.22],[-.64,20,'#669aff',.55],[-.5,8,color,.6],[.54,36,'#ff7140',.24],[.74,9,'#67ffbf',.54],[1.21,15,color,.5],[1.5,30,'#44ffe1',.38],[1.85,59,'#537fff',.38],[2.3,103,'#8752ff',.28],[2.75,159,'#ff8351',.24],[3.1,45,color,.25]]){
 let a=(w/S/2-X)*z,d=(h/S/2-Y)*z
 glow(a,d,r,r,col,g*k,true);glow(a,d,r*1.2,r*1.2,col,g*k)
 }
 for(let i=0;i<3;i++){
 let r=146+i*4
 glow(0,0,r,r,['#518aff','#53ffd1','#ff6630'][i],g*.14,true)
 }
 glow(0,0,99,95,color,145);glow(0,0,58,54,'#ffffff',155);glow(0,0,25,25,'#ffffff',255)
 // Defects stay fixed on the lens while the illumination sweeps across it.
 const dirt=(values[12]??0)/100, scratches=(values[13]??0)/100
 if(dirt){
   seed=881
   glow(0,0,530,530,'#fff4df',dirt*30)
   for(let i=0;i<540;i++){
     const a=rand()*w/S-X,d=rand()*h/S-Y,r=2+rand()**4*16
     const intensity=dirt*rand()*52/(1+(a*a+d*d)/72000)**2
     glow(a,d,r,r,'#fff5df',intensity)
   }
 }
 if(scratches){
   seed=1247
   for(let i=0;i<245;i++){
     const a=rand()*w/S-X,d=rand()*h/S-Y
     const angle=rand()<.72?-.66+.35*(rand()-.5):rand()*Math.PI
     c.save();c.translate(a,d);c.rotate(angle)
     glow(0,0,12+rand()*85,.6+rand()*1.6,'#fff8ed',scratches*rand()*85/(1+(a*a+d*d)/74000)**2)
     c.restore()
   }
   c.save();c.rotate(Math.PI/2-.66)
   glow(0,0,410,6,color,scratches*58)
   c.restore()
 }
 c.restore()
}
let index=0, timer=null
function settings(){
 return {x,y,shutter:+$('angle').value,samples:+$('samples').value,values:fields.map((_,i)=>i===1?$('f1').value:i?+$('f'+i).value:0)}
}
// Periodic shutter path, sampled at exact frame times for offline output.
function render(canvas,i,state,bg){
 const phase=2*Math.PI*i/120
 const dx=Math.min(.28,state.x,1-state.x)*state.values[11]/100
 const dy=Math.min(.09,state.y,1-state.y)*state.values[11]/100
 const u=state.x+dx*Math.sin(phase), v=state.y+dy*Math.sin(2*phase)
 draw(canvas,state.values,u,v,bg,phase)
 return [u,v]
}
let exposeStill
$('angle').onchange=$('samples').onchange=schedule
$('expose').onclick=()=>{
 pause()
 cancelAnimationFrame(frame)
 refresh()
 const state=settings()
 exposeStill??=createExposure(view)
 exposeStill(index,state,photo,state.samples,state.shutter)
 $('mode').textContent='レンダー完了　'+state.shutter+'° / '+(state.shutter?state.samples:1)+' samples'
}
function refresh(){
 $('mode').textContent='簡易表示中。レンダー後にPNG保存できます。'
 const [u,v]=render(view,index,settings(),photo)
 $('pos').textContent='X '+(100*u).toFixed(1)+'%   Y '+(100*v).toFixed(1)+'%'
 $('timeline').value=index
 $('time').textContent=String(index+1).padStart(3,'0')+' / 120 · 30 fps'
}
function schedule(){
 cancelAnimationFrame(frame)
 frame=requestAnimationFrame(refresh)
}
function pause(){
 cancelAnimationFrame(timer);timer=null;$('play').textContent='▶ 再生'
}
$('play').onclick=()=>{
 if(timer!==null)return pause()
 $('play').textContent='Ⅱ 停止'
 const start=performance.now(),first=index
 function tick(now){
   const next=(first+Math.floor(Math.max(0,now-start)*.03))%120
   if(next!==index){index=next;refresh()}
   timer=requestAnimationFrame(tick)
 }
 timer=requestAnimationFrame(tick)
}
$('timeline').oninput=e=>{pause();index=+e.target.value;schedule()}
$('config').onclick=()=>{
 const a=document.createElement('a')
 a.href='data:application/json,'+encodeURIComponent(JSON.stringify(settings()))
 a.download='luma.json';a.click()
}
looks.forEach((look,n)=>{
 let btn=document.createElement('button')
 btn.innerHTML='<canvas width="300" height="140"></canvas><span>'+look[0]+'</span>'
 $('presets').append(btn);draw(btn.firstChild,look,.4,.45);btn.onclick=()=>choose(n)
})
function resize(){
 view.width=1920;view.height=1080
 $('size').textContent=view.width+' × '+view.height
 schedule()
}
view.onpointerdown=e=>{pause();index=0;view.setPointerCapture(e.pointerId);move(e)}
function move(e){
 let rect=view.getBoundingClientRect()
 const clamp=a=>Math.max(0,Math.min(1,a))
 x=clamp((e.clientX-rect.left)/rect.width);y=clamp((e.clientY-rect.top)/rect.height);schedule()
}
view.onpointermove=e=>{if(view.hasPointerCapture(e.pointerId))move(e)}
$('reset').onclick=()=>choose(selected)
$('file').onchange=async e=>{
 const file=e.target.files[0];if(!file)return
 e.target.value=''
 try{let next=await createImageBitmap(file);photo?.close();photo=next;$('clear').hidden=false;schedule()}catch{alert('画像を読み込めません')}
}
$('clear').onclick=()=>{photo.close();photo=null;$('clear').hidden=true;schedule()}
$('save').onclick=()=>view.toBlob(blob=>{
 let a=document.createElement('a');a.download='Luma.png';a.href=URL.createObjectURL(blob);a.click();setTimeout(()=>URL.revokeObjectURL(a.href),3000)
})
choose(0);resize();new ResizeObserver(resize).observe(view)

// Integrate a centred box shutter in linear light. Reuse buffers across frames.
function createExposure(canvas){
 const ctx=canvas.getContext('2d',{willReadFrequently:true})
 const {width,height}=canvas
 const sum=new Uint32Array(width*height*3)
 const decode=Uint16Array.from({length:256},(_,i)=>{
   const v=i/255
   return Math.round(65535*(v<=.04045?v/12.92:((v+.055)/1.055)**2.4))
 })
 const encode=Uint8ClampedArray.from({length:65536},(_,i)=>{
   const v=i/65535
   return 255*(v<=.0031308?12.92*v:1.055*v**(1/2.4)-.055)
 })
 return (index,state,bg,samples,angle)=>{
   if(samples===1||angle===0){
     render(canvas,index,state,bg)
     return
   }
   sum.fill(0)
   let image
   for(let n=0;n<samples;n++){
     const offset=((n+.5)/samples-.5)*angle/360
     render(canvas,index+offset,state,bg)
     image=ctx.getImageData(0,0,width,height)
     const pixels=image.data
     for(let i=0,j=0;i<pixels.length;i+=4){
       sum[j++]+=decode[pixels[i]]
       sum[j++]+=decode[pixels[i+1]]
       sum[j++]+=decode[pixels[i+2]]
     }
   }
   const pixels=image.data
   for(let i=0,j=0;i<pixels.length;i+=4){
     pixels[i]=encode[Math.round(sum[j++]/samples)]
     pixels[i+1]=encode[Math.round(sum[j++]/samples)]
     pixels[i+2]=encode[Math.round(sum[j++]/samples)]
   }
   ctx.putImageData(image,0,0)
 }
}
