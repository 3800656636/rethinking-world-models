'use strict';
const $=id=>document.getElementById(id), D=window.RESULTS;
const opt=(el,label,v)=>el.add(new Option(label,v));
const scores=(task,split='Generalization')=>D.scores[task][split];
const count=a=>a.filter(Boolean).length;
const percent=a=>Math.round(count(a)*100/a.length)+'%';
const text=(key,s)=>$(key).textContent=s;
const resolve=k=>({e1:'SM E1',e2:'SM E2',lewm:'LeWM'})[k];
const hit=n=>n?'Hit at '+n:'No hit';
let timer=null,poster=true,generation=0;
const cache=new Map();
function loadFrame(src){
 if(!cache.has(src)){
  const im=new Image();
  im.src=src;
  cache.set(src,im.decode().then(()=>im).catch(()=>{cache.delete(src);return null}));
 }
 return cache.get(src)
}
function pair(n,m,t){
 const dir='data/cube/'+n+'/';
 return Promise.all([m,'lewm'].map(k=>loadFrame(dir+(t?k+'_'+t:'start')+'.png')))
}
for(const n of D.order)opt($('case'),'#'+String(n).padStart(3,'0'),n);
function pause(){generation++;clearTimeout(timer);timer=null;text('play','▶ Play')}
async function render(){
 const seq=++generation;
 const n=$('case').value,m=$('epoch').value,t=+$('time').value,dir='data/cube/'+n+'/';
 const v=D.cube[n],a=v[resolve(m)],b=v.LeWM;
 const [images,goal]=await Promise.all([pair(n,m,t),loadFrame(dir+'goal.png')]);
 if(seq!==generation)return;
 if(!images[0]||!images[1]||!goal){pause();text('step','Retry playback');return}
 $('sm').src=images[0].getAttribute('src');$('le').src=images[1].getAttribute('src');$('goal').src=goal.getAttribute('src');
 text('smd',(a[t]*100).toFixed(1)+' cm');text('led',(b[t]*100).toFixed(1)+' cm');
 text('step','Step '+t+' / 50');
 $('cursor').setAttribute('x1',46+t*14.4);$('cursor').setAttribute('x2',46+t*14.4);
 if(timer!==null){
  if(t===50){pause();return}
  for(let j=t+1;j<=Math.min(t+4,50);j++)pair(n,m,j);
  timer=setTimeout(async()=>{
   await pair(n,m,t+1);
   if(seq!==generation)return;
   $('time').stepUp();render()
  },180)
 }
}
function scene(){
 pause();
 const n=$('case').value,k=$('epoch').value,m=resolve(k),dir='data/cube/'+n+'/';
 $('trace').href=dir+'trace.json';$('trace').download='cube-'+n+'.json';
 cache.clear();text('smname',m);
 text('smhit',hit(scores('Cube')[m][n-1]));text('lehit',hit(scores('Cube').LeWM[n-1]));
 const a=D.cube[n][m],b=D.cube[n].LeWM,max=Math.ceil(Math.max(...a,...b)*10)*10;
 const y=d=>82-72*d*100/max;
 const line=(a,c)=>'<polyline fill="none" stroke-width="2.4" stroke="'+c+'" points="'+a.map((d,i)=>(46+i*14.4)+','+y(d)).join(' ')+'"/>';
 $('plot').innerHTML='<g font-size="13" fill="#dae3ed"><text y="15">'+max+'</text><text y="'+(y(.04)+4)+'">4</text></g><path d="M46 10h720M46 82h720" stroke="#425366"/><path d="M46 '+y(.04)+'h720" stroke="#bccad6" stroke-dasharray="4 4"/>'+line(b,'#ffb68b')+line(a,'#7de2cc')+'<line id="cursor" y1="4" y2="90" stroke="#fff" stroke-width="2"/>';
 render()
}
$('time').oninput=()=>{poster=false;pause();render()};
$('epoch').onchange=scene;$('case').onchange=()=>{poster=false;$('time').value=0;scene()};
$('play').onclick=()=>{
 if(timer!==null){pause();render();return}
 if(poster||+$('time').value===50)$('time').value=0;poster=false;
 timer=0;text('play','Ⅱ Pause');render();
};
document.addEventListener('visibilitychange',()=>{if(document.hidden)pause()});
scene();
let task='Cube',A='SM E1',B='LeWM',id=75,url;
for(const name of D.tasks){
 let s=scores(name);
 const meter=m=>'<div class="meter"><span>'+m+'</span><i><u style="width:'+percent(s[m])+'"></u></i><strong>'+percent(s[m])+'</strong></div>';
 $('overview').insertAdjacentHTML('beforeend','<div class="rate"><b>'+name+'</b>'+meter('SM E1')+meter('LeWM')+'</div>');
 const btn=document.createElement('button');btn.textContent=name;btn.onclick=()=>{task=name;id=name==='Cube'?75:1;setup()};$('tasks').append(btn)
}
const rules={'Cube':'Cube-to-goal distance ≤ 4 cm within 50 steps. Five generalization cases have paired replays above.','Two-Room':'Goal distance < 16 px within 50 steps. GCBC uses proprioception here.','Reacher':'Both joint errors < 0.05 within 50 steps. EGL rendering.','Push-T':'Combined position error < 20 px and angular error < 20° at the same step within 30 steps.'};
const current=()=>scores(task,$('split').value);
function setup(){
 const s=current();
 for(const el of $('tasks').children)el.setAttribute('aria-pressed',el.textContent===task);
 if(!s[A])A=B==='SM E1'?'SM E2':'SM E1';
 if(!s[B])B=A==='LeWM'?'SM E2':'LeWM';
 for(const [key,m,other] of [['modela',A,B],['modelb',B,A]]){
  let el=$(key);el.replaceChildren();
  for(const x of D.models.slice().reverse()){
   opt(el,x+(s[x]?'':' — unavailable'),x);
   el.lastChild.disabled=!s[x]||x===other
  }
  el.value=m
 }
 const a=s[A],b=s[B];id=Math.min(id,a.length);
 $('summary').innerHTML=[A,B].map(m=>'<div>'+m+'<b>'+percent(s[m])+'</b>'+count(s[m])+' / '+a.length+'</div>').join('');
 const names=['Neither',B+' only',A+' only','Both'],counts=[0,0,0,0],csv=[['task','split','case_id','model_a','first_hit_a','model_b','first_hit_b','outcome']];
 $('grid').replaceChildren();
 a.forEach((v,i)=>{
  const f=(v?2:0)+(b[i]?1:0);counts[f]++;
  const el=document.createElement('button');el.className='o'+f;el.textContent=i+1;el.title='Case '+(i+1)+' · '+names[f];el.setAttribute('aria-label',el.title);
  el.onclick=()=>{id=i+1;detail()};$('grid').append(el);
  csv.push([task,$('split').value,i+1,A,v,B,b[i],names[f]]);
 });
 $('legend').innerHTML=[2,1,3,0].map(i=>'<div><i class="o'+i+'"></i>'+names[i]+'<strong>'+counts[i]+'</strong></div>').join('');
 text('protocol',rules[task]+' Select a number for the first successful physical step. E1 and E2 denote training epochs.');
 if(url)URL.revokeObjectURL(url);
 url=URL.createObjectURL(new Blob([csv.map(row=>row.join(',')).join('\r\n')],{type:'text/csv;charset=utf-8'}));
 $('export').href=url;$('export').download=[task,$('split').value,A,B].join('-')+'.csv';detail()
}
function detail(){
 const s=current();
 const available=task==='Cube'&&$('split').value==='Generalization'&&D.cube[id][A]&&D.cube[id][B];
 $('curves').hidden=!available;
 if(available){
  const d=D.cube[id],names=[...new Set([A,B,'SM E1','LeWM'].filter(x=>d[x]))].slice(0,2);
  const max=Math.ceil(10*Math.max(...names.flatMap(x=>d[x])))*10,y=v=>105-95*100*v/max;
  const colors=['#00685f','#a6471c'];
  $('curves').querySelector('svg').innerHTML='<g fill="#394854" font-size="15"><text y="17">'+max+'</text><text y="'+(y(.04)+5)+'">4</text><text y="128" x="40">0</text><text y="128" x="266">Physical step</text><text y="128" x="588">50</text></g><path d="M40 10h565M40 105h565" stroke="#b6c3c7"/><path d="M40 '+y(.04)+'h565" stroke="#53626b" stroke-dasharray="4 4"/>'+names.map((m,j)=>'<polyline fill="none" stroke-width="2.5" points="'+d[m].map((v,i)=>(40+11.3*i)+','+y(v)).join(' ')+'" stroke="'+colors[j]+'"/>').join('');
  $('curvelegend').innerHTML='Distance (cm) '+names.map((m,j)=>'<b style="border-color:'+colors[j]+'">'+m+'</b>').join('')
 }
 Array.from($('grid').children).forEach((el,i)=>el.setAttribute('aria-pressed',i+1===id));
 text('detail','Case '+id+'   ·   '+A+' — '+hit(s[A][id-1])+'   ·   '+B+' — '+hit(s[B][id-1]));
 if(task==='Cube'&&$('split').value==='Generalization'&&D.order.includes(id)){
  const watch=document.createElement('a');watch.textContent='  Replay SM vs LeWM ↑';watch.href='#replay';
  watch.onclick=()=>{$('case').value=id;$('epoch').value=A==='SM E2'||(A!=='SM E1'&&B==='SM E2')?'e2':'e1';$('time').value=0;scene()};
  $('detail').append(watch)
 }
}
$('split').onchange=setup;$('modela').onchange=()=>{A=$('modela').value;setup()};$('modelb').onchange=()=>{B=$('modelb').value;setup()};setup();
for(const t of window.TABLES)opt($('tables'),'Table '+t.id+' · '+t.caption,t.id);
function table(){
 const t=window.TABLES[$('tables').selectedIndex],el=document.createElement('table');
 el.setAttribute('aria-label',t.caption);
 t.rows.forEach((r,i)=>{const tr=el.insertRow();for(const s of r){const cell=document.createElement(i?'td':'th');cell.textContent=s;tr.appendChild(cell)}});
 $('preview').replaceChildren(el);$('gettable').href='data/tables/'+t.id+'.csv'
}
$('tables').value='1b';$('tables').onchange=table;table();
$('copy').onclick=async()=>{
 const e=$('bib');
 try{await navigator.clipboard.writeText(e.textContent);text('copy','Copied')}
 catch{let r=document.createRange();r.selectNodeContents(e);window.getSelection().removeAllRanges();window.getSelection().addRange(r);text('copy',document.execCommand('copy')?'Copied':'Select and copy')}
 setTimeout(()=>text('copy','Copy BibTeX'),2000)
};
