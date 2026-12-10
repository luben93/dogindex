"""Local review page for the dog index: browse by dog, rename, merge, split.

Every edit is stored as a per-photo manual name in the `manual` table. Manual
names always win, and the next "re-learn" uses them as extra training examples.
"""
from __future__ import annotations

import ipaddress
import json
import re
import socket
from collections import Counter
import mimetypes
import threading
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

PAGE = r"""<!doctype html><meta charset=utf-8><title>Dog index</title>
<meta name=viewport content="width=device-width,initial-scale=1">
<style>
body{font:14px system-ui;background:#16181d;color:#e6e9ee;margin:0 0 90px}
header{display:flex;gap:14px;align-items:center;padding:12px 24px;background:#1d2128;position:sticky;top:0;z-index:2}
header a{font-weight:600;font-size:16px;color:inherit;text-decoration:none;cursor:pointer}
header span{color:#9aa8b8;flex:1}
main{padding:18px 24px}
h1{font-size:20px;margin:0 0 4px}.sub{color:#9aa8b8;margin:0 0 14px}
.row{display:flex;gap:8px;align-items:center;margin:0 0 16px;flex-wrap:wrap}
input,select{background:#12141a;border:1px solid #3a4352;color:inherit;padding:7px 9px;border-radius:5px;font:inherit;min-width:200px}
button{background:#2d3644;border:1px solid #3a4352;color:inherit;padding:7px 12px;border-radius:5px;font:inherit;cursor:pointer}
button:hover{background:#39445a}button.p{background:#2f6fd0;border-color:#2f6fd0}
.g{display:grid;grid-template-columns:repeat(auto-fill,minmax(180px,1fr));gap:10px}
.c{background:#222730;border-radius:6px;overflow:hidden;cursor:pointer;outline:3px solid transparent;position:relative}
.c.sel{outline-color:#4d94ff}.c img{width:100%;height:200px;object-fit:contain;background:#0e1014;display:block}
#zoom{position:fixed;top:60px;z-index:5;max-width:48vw;max-height:calc(100vh - 150px);border:2px solid #3a4352;border-radius:6px;background:#0e1014;box-shadow:0 8px 40px #000c;pointer-events:none;display:none}
.c div{padding:5px 8px;color:#9aa8b8;font-size:12px}b{color:#e6e9ee}
.w{color:#e8b04a}.m{color:#7fc98a}.e{color:#12141a;background:#6fc3ff;border-radius:3px;padding:0 4px;font-weight:600}.c a{color:#8ab4ff;text-decoration:none;float:right}
button.s{padding:1px 8px;font-size:12px;margin-left:4px}
h3{font-size:14px;margin:18px 0 8px;color:#c9d3df;border-top:1px solid #2d3644;padding-top:10px}h3 span{color:#9aa8b8;font-weight:400}
.g.k{grid-template-columns:repeat(6,1fr)}.g.k .c img{height:calc((100vh - 350px)/2);min-height:120px}.c.out{opacity:.25}.g.k3 .c img{height:calc((100vh - 390px)/3);min-height:100px}
.g.d{grid-template-columns:repeat(auto-fill,minmax(130px,1fr))}.g.d .c img{height:140px}
#bar{position:fixed;left:0;right:0;bottom:0;background:#1d2128;border-top:1px solid #3a4352;padding:12px 24px;display:flex;gap:8px;align-items:center;flex-wrap:wrap}
#bar[hidden]{display:none}#msg{color:#9aa8b8}
</style>
<header><a onclick="go('')">Dog index</a><span id=stat></span>
<span id=msg style="flex:0 1 auto"></span>
<button class=p onclick="location.hash='decide'" title="One screen of photos at a time: say which dog it is, or skip">Decide</button>
<button id=restore hidden onclick="restoreRelearn()"></button>
<button id=undo hidden onclick="undoLast()"></button>
<button id=relearn title="Regroup the photos you have not named yourself, learning from your edits">Re-learn from my edits</button></header>
<main id=main></main>
<div id=bar hidden><div style="flex-basis:100%"><a id=selpath style="color:#8ab4ff;text-decoration:none;word-break:break-all"></a>
<button class=s onclick="copyRaw([...sel].map(i=>nativePath(crops[i].smb)||crops[i].name).join('\n'))">Copy file path(s)</button>
<button class=s onclick="copyFile(crops[last>=0?last:[...sel][0]].smb)" title="Copies what you paste to jump straight to the last clicked photo in Explorer / Finder">Find last clicked on the NAS</button></div>
<b id=nsel></b><span>selected &rarr; move to</span>
<input id=dest list=names placeholder="dog name (new or existing)">
<button class=p onclick="moveSel()">Move</button>
<button onclick="keepSel()" title="These photos are the right dog: keep the name and never ask about them again">Correct, keep</button>
<button onclick="moveSel('hide')" title="Remove from the index">Not a dog / hide</button>
<button onclick="resetSel()" title="Drop your manual name; decided again at the next re-learn">Back to automatic</button>
<button onclick="clearSel()">Clear selection</button></div>
<datalist id=names></datalist><img id=zoom>
<script>
const $=s=>document.querySelector(s), esc=s=>String(s).replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
let cur='', crops=[], sel=new Set(), last=-1, tile=null, more=null;
const api=(p,body)=>{if(body&&p!='/api/recluster')say('Saving…');
  return fetch(p,body?{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)}:{}).then(async r=>{if(!r.ok)throw new Error(await r.text());return r.json()})
    .catch(e=>{if(body)say('NOT saved: '+(e instanceof TypeError?'the page server did not answer':e.message)+'. Your selection is kept - press the button again.');throw e})};
const say=t=>{$('#msg').textContent=t};
// The path of a photo the way this computer wants it: smb:// links do nothing on Windows
// and on a Mac only mount the share, without showing the photo.
const OS=/Win/i.test(navigator.platform)?'win':/Mac/i.test(navigator.platform)?'mac':'other';
function nativePath(smb){if(!smb)return '';const p=decodeURI(smb).replace(/^smb:\/\//,'');
  if(OS=='win')return '\\\\'+p.replace(/\//g,'\\');
  if(OS=='mac')return '/Volumes/'+p.split('/').slice(1).join('/');
  return decodeURI(smb)}
function revealCmd(smb){const n=nativePath(smb);return OS=='win'?`explorer /select,"${n}"`:OS=='mac'?`open -R "${n}"`:n}
const HOWTO={win:'Press Win+R, paste, Enter: Explorer opens the folder with the photo selected.',mac:'In Finder press Cmd+Shift+G, paste, Enter: the photo is shown selected (the share must be mounted).',other:''};
function copyRaw(t,note){const a=document.createElement('textarea');a.value=t||'';document.body.appendChild(a);a.select();try{document.execCommand('copy');say('Copied. '+(note||a.value))}catch(e){say(a.value)}a.remove()}
function copyFile(smb){OS=='win'?copyRaw(revealCmd(smb),HOWTO.win):OS=='mac'?copyRaw(nativePath(smb),HOWTO.mac):copyRaw(nativePath(smb))}
function copy(t){const a=document.createElement('textarea');a.value=decodeURI(t||'');document.body.appendChild(a);a.select();try{document.execCommand('copy');say('Copied: '+a.value)}catch(e){say(a.value)}a.remove()}
let zt=0;
function zoomOn(el,i){clearTimeout(zt);zt=setTimeout(()=>{const z=$('#zoom'),c=crops[i];
  // only while the mouse really is still on that photo: the page may have changed meanwhile
  if(!c||!el.isConnected||!el.matches(':hover'))return zoomOff();
  const left=el.getBoundingClientRect().left>innerWidth/2;z.style.left=left?'16px':'';z.style.right=left?'':'16px';
  z.src=c.link+(c.link.startsWith('/photo')?'&w=1400':'');z.style.display='block'},250)}
function zoomOff(){clearTimeout(zt);const z=$('#zoom');z.style.display='none';z.removeAttribute('src')}
function go(label){location.hash=label?'g='+encodeURIComponent(label):''}
window.onhashchange=()=>{zoomOff();render()};
// safety net: a preview never outlives the photo it belongs to
setInterval(()=>{if($('#zoom').style.display=='block'&&!document.querySelector('.c[data-i]:hover'))zoomOff()},400);
async function render(){
  cur=location.hash.startsWith('#g=')?decodeURIComponent(location.hash.slice(3)):'';
  clearSel(false);zoomOff();
  const groups=await api('/api/groups');
  $('#names').innerHTML=groups.filter(g=>g.named).map(g=>`<option value="${esc(g.label)}">`).join('');
  api('/api/history').then(h=>{const r=$('#restore');r.hidden=!h.snap;if(h.snap){r.textContent='Back to before re-learn ('+h.snap.at.slice(5,16)+')';r.title='Puts every group back as it was before the latest re-learn. Before it: '+h.snap.note+'. The five latest re-learns can be taken back, newest first. Names you gave since then are kept and applied at the next re-learn.'}
    const b=$('#undo');b.hidden=!h.what;b.textContent='Undo: '+(h.what||'');b.title='Your last change, made '+(h.at||'')+'. Click to put it back exactly as it was. Up to 50 changes can be undone, newest first.'});
  $('#stat').textContent=`${groups.filter(g=>g.named||g.label.startsWith('Unknown dog')).length} dogs · ${groups.reduce((a,g)=>a+g.count,0)} photos`;
  if(location.hash=='#decide')return decide(groups);
  if(!cur){
    const k=localStorage.dogKind||'all';
    $('#stat').innerHTML=esc($('#stat').textContent)+(k!='all'?` · <span class=w>file filter on inside groups: ${k=='jpg'?'JPG only':k=='raw'?'RAW only':'edited JPG only'}</span> <button class=s onclick="localStorage.dogKind='all';render()">turn off</button>`:'');
    $('#main').innerHTML='<div class=g>'+groups.map(g=>`<div class=c onclick="go(${esc(JSON.stringify(g.label))})"><img loading=lazy src="${g.cover}"><div><b>${esc(g.label)}</b> · ${g.count} photos${g.suspects?` · <span class=w>${g.suspects} to check</span>`:''}${g.like?`<br>looks like <b>${esc(g.like)}</b> (${g.share}%) <button class=s onclick='event.stopPropagation();mergeInto(${esc(JSON.stringify(g.label))},${esc(JSON.stringify(g.like))},${g.count})'>merge</button><button class=s title="Not ${esc(g.like)}: drop this suggestion and teach the tool the difference" onclick='event.stopPropagation();notDog(${esc(JSON.stringify(g.label))},${esc(JSON.stringify(g.like))},${g.count})'>✕</button>`:''}</div></div>`).join('')+'</div>';
    return}
  crops=await api('/api/group?label='+encodeURIComponent(cur));
  const total=crops.length,kind=localStorage.dogKind||'all',isJpg=c=>/\.jpe?g$/i.test(c.name);
  if(kind=='jpg')crops=crops.filter(isJpg);if(kind=='raw')crops=crops.filter(c=>!isJpg(c));if(kind=='edited')crops=crops.filter(c=>c.edited);
  const nCheck=crops.filter(c=>c.suspect).length,onlyCheck=localStorage.dogOnlyCheck=='1'&&nCheck>0;
  if(onlyCheck)crops=crops.filter(c=>c.suspect);
  const byDay=localStorage.dogByDay=='1';
  if(byDay)crops.sort((x,y)=>(x.day+x.ts+x.name<y.day+y.ts+y.name?-1:1));
  tile=(c,i)=>!c?'':`<div class="c${sel.has(i)?' sel':''}" data-i=${i} onclick="pick(event,${i})" onmouseenter="zoomOn(this,${i})" onmouseleave="zoomOff()"><img loading=lazy src="${c.crop}"><div><a href="${esc(c.link)}" target=_blank onclick="event.stopPropagation()">view</a>${c.smb?`<a href="${esc(c.smb)}" title="${esc(c.name)} - click copies what you paste to find this photo on the NAS" onclick="event.stopPropagation();event.preventDefault();copyFile(${esc(JSON.stringify(c.smb))})" style="margin-right:8px">file</a><a href="/orig?id=${encodeURIComponent(c.asset)}" title="Download the original file (${esc(c.name)})" onclick="event.stopPropagation()" style="margin-right:8px">download</a>`:''}<b>${c.score.toFixed(2)}</b>${c.taken?' · '+esc(c.taken):''}${c.edited?' · <span class=e title="An edited or exported JPG: a photo somebody already picked">edited</span>':''}${c.manual?' · <span class=m>named by you</span>':''}${c.suspect?` · <span class=w>${esc(c.why||'check')}</span>`:''}</div></div>`;
  // A big group is drawn a screenful at a time, more as you scroll: drawing 60,000 photos at once froze the page.
  const STEP=400;let at=0,body='';
  if(byDay){const days=[];crops.forEach((c,i)=>{if(!days.length||days[days.length-1].day!=c.day)days.push({day:c.day,from:i,n:0});days[days.length-1].n++});
    const block=d=>`<h3>${esc(d.day)} <span>· ${d.n} photos</span> <button class=s onclick="pickDay(${d.from},${d.n})">select all of this day</button></h3><div class="g d">`+crops.slice(d.from,d.from+d.n).map((c,k)=>tile(c,d.from+k)).join('')+'</div>';
    const next=()=>{let h='',n=0;while(at<days.length&&n<STEP){h+=block(days[at]);n+=days[at].n;at++}return h};
    body='<div id=grid>'+next()+'</div>';more=()=>{$('#grid').insertAdjacentHTML('beforeend',next());if(at>=days.length)more=null}}
  else{const next=()=>{const h=crops.slice(at,at+STEP).map((c,k)=>tile(c,at+k)).join('');at+=STEP;return h};
    body='<div class=g id=grid>'+next()+'</div>';more=()=>{$('#grid').insertAdjacentHTML('beforeend',next());if(at>=crops.length)more=null}}
  $('#main').innerHTML=`<h1>${esc(cur)}</h1><p class=sub><span id=cnt>${crops.length}</span>${kind=='all'?'':` of ${total}`} photos${kind=='jpg'?' (JPG only)':kind=='raw'?' (RAW only)':kind=='edited'?' (edited JPG only)':''}, ${byDay?'one row per day (photos without a date yet are listed by folder)':'best first'}. Hover a photo to see the whole picture. Click photos to select them (shift-click for a range), then move them to split the group.</p>
  ${crops.length<total?`<div class=row style="background:#3a2f12;border:1px solid #e8b04a;border-radius:6px;padding:8px 12px"><b class=w>Filter on:</b> showing ${crops.length} of ${total} photos (${[kind=='jpg'?'JPG only':kind=='raw'?'RAW only':kind=='edited'?'edited JPG only':'',onlyCheck?'only the ones to check':''].filter(Boolean).join(', ')}). <button class=p onclick="localStorage.dogKind='all';localStorage.dogOnlyCheck='0';render()">Show all ${total} photos</button></div>`:''}
  <div class=row><input id=newname list=names placeholder="new name for the whole group" value="${cur.startsWith('Unknown dog')||cur=='Unsorted'||cur=='Not a clean photo'?'':esc(cur)}">
  <button class=p onclick="renameGroup()">Rename / merge whole group</button><span class=sub style="margin:0">Typing an existing name merges this group into it.</span>
  ${cur.startsWith('Unknown dog')||cur=='Unsorted'||cur=='Not a clean photo'?'':'<button onclick="resetGroup()" title="Forget every name given by hand to the photos in this group. The next Re-learn sorts them into automatic groups again.">Undo naming: back to automatic groups</button>'}
  <select onchange="localStorage.dogKind=this.value;render()" title="Which files to show. Renaming the whole group only touches the photos shown.">
  <option value=all ${kind=='all'?'selected':''}>All files</option><option value=edited ${kind=='edited'?'selected':''}>Edited JPG only</option><option value=jpg ${kind=='jpg'?'selected':''}>JPG only</option><option value=raw ${kind=='raw'?'selected':''}>RAW (NEF) only</option></select>
  ${nCheck?`<button onclick="localStorage.dogOnlyCheck=${onlyCheck?"'0'":"'1'"};render()" title="Photos the tool thinks may be another dog, with the reason under each. Select the wrong ones and move them; select the right ones and press Correct, keep.">${onlyCheck?'Show all photos':`Show only the ${nCheck} to check`}</button>`:''}
  <button onclick="localStorage.dogByDay=${byDay?"'0'":"'1'"};render()">${byDay?'Show best first':'Show one row per day'}</button></div>`+body;
  fillMore();
}
// ---- Decide: one screen of photos from one unnamed group, one answer, next screen.
// The answer names only the photos on the screen: nothing unseen is ever named.
let dec=null,out=new Set();
const skipList=()=>JSON.parse(sessionStorage.dogSkip||'[]');
async function decide(groups){
  more=null;crops=[];out=new Set();
  dec=await api('/api/decide?skip='+skipList().map(l=>l.replace('Unknown dog ','')).join('.'));
  if(!dec.label){$('#main').innerHTML=`<h1>Nothing left to decide</h1><p class=sub>Every unnamed group has been answered or skipped. Press <b>Re-learn from my edits</b>: the tool then uses your answers and forms new groups to ask about.</p>
    ${skipList().length?`<div class=row><button onclick="sessionStorage.removeItem('dogSkip');render()">Show the ${skipList().length} I answered or skipped again</button></div>`:''}`;return}
  crops=dec.crops;
  // the dogs this group looks most like come first; the rest are the dogs with most photos
  const likely=dec.likely||[],names=groups.filter(g=>g.named&&!likely.includes(g.label)).sort((a,b)=>b.count-a.count).slice(0,Math.max(0,16-likely.length)).map(g=>g.label);
  const nb=n=>`<button onclick="answer(${esc(JSON.stringify(n))})">${esc(n)}</button>`;
  $('#main').innerHTML=`<h1>Which dog is this?</h1>
  <p class=sub>${crops.length} photos from a group of ${dec.count} that the tool believes is one dog${likely.length?` - most like <b>${esc(likely[0])}</b>`:''}${dec.rows>2?' (a very even group, so more photos are shown)':''}. Click a photo to leave it out if it is another dog. Your answer names only the photos you see here. ${dec.left} more groups after this one.</p>
  <div class="g k${dec.rows>2?' k3':''}">${crops.map((c,i)=>`<div class=c data-i=${i} onclick="leaveOut(${i})" onmouseenter="zoomOn(this,${i})" onmouseleave="zoomOff()"><img src="${c.crop}"><div>${c.taken?esc(c.taken):esc(c.name)}</div></div>`).join('')}</div>
  <div class=row style="margin-top:14px">${likely.length?'<span class=sub style="margin:0">Looks most like:</span>':''}${likely.map((n,k)=>`<button ${k?'':'class=p'} onclick="answer(${esc(JSON.stringify(n))})">${esc(n)}</button>`).join('')}${likely.length&&names.length?'<span class=sub style="margin:0 0 0 10px">Others:</span>':''}${names.map(nb).join('')}</div>
  <div class=row><input id=decname list=names placeholder="another or a new dog name" onkeydown="if(event.key=='Enter')answer(this.value)"><button onclick="answer($('#decname').value)">Use this name</button>
  <button onclick="skipIt()" title="Leave these as they are and show the next group">Skip</button>
  <button onclick="answer(null)" title="These are not dogs, or not usable photos: take the photos shown out of the index">Not a dog / hide</button>
  <a href="#g=${encodeURIComponent(dec.label)}" style="color:#8ab4ff">open the whole group</a></div>`;
}
function leaveOut(i){out.has(i)?out.delete(i):out.add(i);document.querySelector(`[data-i="${i}"]`)?.classList.toggle('out',out.has(i))}
function skipIt(){sessionStorage.dogSkip=JSON.stringify([...skipList(),dec.label]);say('Skipped');render()}
async function answer(label){
  const keep=crops.map((c,i)=>out.has(i)?null:[c.asset,c.idx]).filter(Boolean);
  if(label!==null){label=String(label).trim();if(!label)return say('Type a dog name first')}
  if(!keep.length)return skipIt();
  const r=await api('/api/assign',label===null?{crops:keep,hide:true}:{crops:keep,label});
  sessionStorage.dogSkip=JSON.stringify([...skipList(),dec.label]);
  say(label===null?`${r.changed} hidden`:`${r.changed} photos named ${label}`);render()}
function fillMore(){let n=0;while(more&&n++<200&&innerHeight+scrollY>document.documentElement.scrollHeight-2500)more()}
addEventListener('scroll',fillMore,{passive:true});addEventListener('resize',fillMore);
// After a change only the photos concerned are touched on the page; the group is not fetched and drawn again.
async function head(){try{const groups=await api('/api/groups');$('#names').innerHTML=groups.filter(g=>g.named).map(g=>`<option value="${esc(g.label)}">`).join('');
  const h=await api('/api/history');const b=$('#undo');b.hidden=!h.what;b.textContent='Undo: '+(h.what||'')}catch(e){}}
function dropSel(){for(const i of sel){document.querySelector(`[data-i="${i}"]`)?.remove();crops[i]=null}
  const c=$('#cnt');if(c)c.textContent=crops.filter(Boolean).length;clearSel(false);fillMore();head()}
function pickDay(from,n){let all=true;for(let k=from;k<from+n;k++)if(crops[k]&&!sel.has(k))all=false;
  for(let k=from;k<from+n;k++){if(!crops[k])continue;all?sel.delete(k):sel.add(k);document.querySelector(`[data-i="${k}"]`)?.classList.toggle('sel',!all)}
  last=from;$('#bar').hidden=!sel.size;$('#nsel').textContent=sel.size}
function pick(e,i){
  const range=e.shiftKey&&last>=0?[Math.min(i,last),Math.max(i,last)]:[i,i];
  const on=!sel.has(i)||e.shiftKey;
  for(let k=range[0];k<=range[1];k++){if(!crops[k])continue;on?sel.add(k):sel.delete(k);document.querySelector(`[data-i="${k}"]`)?.classList.toggle('sel',on)}
  last=i;$('#bar').hidden=!sel.size;$('#nsel').textContent=sel.size;
  const c=crops[i],a=$('#selpath');a.textContent=c.smb?nativePath(c.smb):c.name;a.removeAttribute('href')}
function clearSel(dom=true){sel.clear();last=-1;$('#bar').hidden=true;if(dom)document.querySelectorAll('.sel').forEach(e=>e.classList.remove('sel'))}
const picked=()=>[...sel].filter(i=>crops[i]).map(i=>[crops[i].asset,crops[i].idx]);
async function moveSel(hide){
  const label=$('#dest').value.trim();if(!hide&&!label)return say('Type a dog name first');
  const r=await api('/api/assign',hide?{crops:picked(),hide:true}:{crops:picked(),label});
  say(hide?`${r.changed} hidden`:`${r.changed} moved to ${label}`);$('#dest').value='';dropSel()}
async function keepSel(){const r=await api('/api/assign',{crops:picked(),confirm:true});say(`${r.changed} confirmed as correct`);
  if(localStorage.dogOnlyCheck=='1')return dropSel();
  for(const i of sel){const c=crops[i],el=document.querySelector(`[data-i="${i}"]`);if(!c)continue;c.suspect=false;c.manual=true;if(el)el.outerHTML=tile(c,i)}
  clearSel();head()}
async function resetSel(){const r=await api('/api/reset',{crops:picked()});say(`${r.changed} back to automatic (applies at next re-learn)`);dropSel()}
async function mergeInto(group,label,expect){try{const r=await api('/api/assign',{group,label,expect});say(`${r.changed} photos merged into ${label}`)}catch(e){say('The groups changed since this page loaded - reloaded, nothing was merged. Please check and click again.')}render()}
async function resetGroup(){
  if(!confirm(`Forget the hand-given name for all ${crops.filter(Boolean).length} photos in "${cur}"? Re-learn then sorts them into automatic groups again. Photos you want to keep under this name: move them to another name first (e.g. "${cur} ok").`))return;
  const r=await api('/api/reset',{crops:crops.filter(Boolean).map(c=>[c.asset,c.idx])});say(`${r.changed} photos back to automatic - press Re-learn to regroup them`);render()}
async function restoreRelearn(){if(!confirm('Put all groups back as they were before the latest re-learn?'))return;
  const r=await api('/api/restore',{});say(`Groups are back as they were at ${r.restored}`);if(cur.startsWith('Unknown dog'))go('');else render()}
async function undoLast(){const r=await api('/api/undo',{});say(`Undone: ${r.undone}`);render()}
async function notDog(group,label,expect){try{await api('/api/notdog',{group,label,expect});say(`OK: ${group} is not ${label}`)}catch(e){say('The groups changed since this page loaded - reloaded. Please check and click again.')}render()}
async function renameGroup(){
  const label=$('#newname').value.trim();if(!label||label==cur)return say('Type a different name');
  const r=await api('/api/assign',{crops:crops.filter(Boolean).map(c=>[c.asset,c.idx]),label});say(`${r.changed} photos now ${label}`);go(label)}
$('#relearn').onclick=async()=>{say('Re-learning…');try{const r=await api('/api/recluster',{});say(r.summary);sessionStorage.removeItem('dogSkip')}catch(e){say('Failed: '+e.message)}
  // "Unknown dog N" numbers are reassigned by a regroup: do not stay on a page whose number now means another dog
  if(cur.startsWith('Unknown dog'))go('');else render()};
render();
let ver=null;setInterval(async()=>{try{const v=(await api('/api/version')).v;if(ver===null)ver=v;
  else if(v!=ver){if(sel.size)say('The page was updated - it reloads when your selection is done');else location.reload()}}catch(e){}},4000);
</script>"""


_CAMERA = re.compile(
    r"^(_?dsc[_\d]|img[_-]?\d|pxl_|mvimg|p\d{6,}|\d{8}[_-]\d{6}|dji_|gopr|sam_|\d{4,}\.|[a-z0-9_]{4}\d{4}(\D|$))", re.I)
_REWORKED = re.compile(r"(copy|kopi|edit|redig|internet|final|export|retus|crop|web|insta|-\d+\.|psd)", re.I)


def edited_name(name: str) -> bool:
    """A JPG that a person exported or renamed (a chosen, edited photo), judged by its
    file name alone: straight-from-camera names (DSC_1234, IMG_2022...) are not."""
    if re.search(r"\.psd$", name, re.I):
        return True
    if not re.search(r"\.(jpe?g|png)$", name, re.I):
        return False
    return bool(_REWORKED.search(name)) or not _CAMERA.match(name)


def serve(args, db_open, recluster, hidden: str, render=None):
    work: Path = args.work
    crops_dir = (work / "crops").resolve()
    folder = Path(args.folder).expanduser().resolve() if args.folder else None
    lock = threading.Lock()
    # The index layout is checked once, at start. Doing it on every request needed the
    # write lock each time, so the page froze whenever a scan or analysis held it.
    db_open(work).close()

    def db():
        import sqlite3
        con = sqlite3.connect(work / "index.db", timeout=60)
        con.row_factory = sqlite3.Row
        return con
    version = [""]
    relock = threading.Lock()
    # where the same folder lives on the NAS share; remembered in the work folder
    smb_file = work / "smb_base.txt"
    smb_base = args.smb_base or (smb_file.read_text().strip() if smb_file.exists() else "")
    special = ("Unsorted", "Not a clean photo")

    def crop_url(asset_id: str, idx: int) -> str:
        a = asset_id.replace("/", "_")
        return "/crops/" + urllib.parse.quote(f"{a[:2]}/{a}_{idx}.jpg")

    def link(r) -> str:
        return "/photo?id=" + urllib.parse.quote(r["asset_id"], safe="")

    def rank(label: str, count: int):
        return (label == "Unsorted", label.startswith("Unknown dog "), -count, label)

    # Names this page may be opened under. A web page elsewhere can point its own domain
    # at this computer (DNS rebinding) and would then be let in by the browser; its
    # requests still carry that foreign name in Host, so they are refused. A numeric
    # address cannot be re-pointed and is always fine.
    names = {"localhost", args.host.lower(), socket.gethostname().lower()}
    names |= {n + ".local" for n in set(names)} | {h.lower() for h in (args.allow_host or [])}

    def own_name(value: str) -> bool:
        host = urllib.parse.urlsplit("//" + value).hostname or ""
        try:
            ipaddress.ip_address(host)
            return True
        except ValueError:
            return host in names

    import time as _time

    import numpy as np
    known = {"at": 0.0, "names": [], "centres": None}
    known_lock = threading.Lock()

    def known_dogs(con):
        """The average look of each named dog, from its 200 best photos. Rebuilt every two
        minutes, so that a name given a moment ago is offered as an answer too."""
        with known_lock:
            if _time.time() - known["at"] > 120:
                by: dict[str, list] = {}
                for label, emb in con.execute(
                        "SELECT label, emb FROM (SELECT label, emb, row_number() OVER"
                        " (PARTITION BY label ORDER BY score DESC) rn FROM dogs WHERE score IS NOT NULL"
                        " AND label NOT LIKE 'Unknown dog %' AND label NOT LIKE '%(other dog?)'"
                        " AND label NOT IN (?, ?, ?)) WHERE rn <= 200", (hidden, *special)):
                    by.setdefault(label, []).append(np.frombuffer(emb, np.float32))
                names = [n for n in by if len(by[n]) >= 5]
                C = np.stack([np.mean(by[n], 0) for n in names]) if names else None
                if C is not None:
                    C /= np.linalg.norm(C, axis=1, keepdims=True) + 1e-9
                known.update(at=_time.time(), names=names, centres=C)
            return known["names"], known["centres"]

    class H(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            pass

        def refused(self) -> bool:
            origin = self.headers.get("Origin")
            ok = own_name(self.headers.get("Host", "")) and (
                not origin or own_name(urllib.parse.urlsplit(origin).netloc))
            if not ok:
                self.send(403, "open this page by its address or add --allow-host <name>", "text/plain")
            return not ok

        def send(self, code, body, ctype="application/json"):
            if not isinstance(body, bytes):
                body = (body if isinstance(body, str) else json.dumps(body)).encode()
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            try:
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError):
                pass  # the browser moved on (mouse left the photo before the preview arrived)

        def send_file(self, path: Path, root: Path):
            path = path.resolve()
            if root not in path.parents or not path.is_file():
                return self.send(404, "not found", "text/plain")
            ctype = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
            self.send(200, path.read_bytes(), ctype)

        def do_GET(self):
            if self.refused():
                return
            u = urllib.parse.urlparse(self.path)
            q = urllib.parse.parse_qs(u.query)
            if u.path == "/":
                return self.send(200, PAGE, "text/html; charset=utf-8")
            if u.path.startswith("/crops/"):
                return self.send_file(crops_dir / urllib.parse.unquote(u.path[7:]), crops_dir)
            con = db()
            try:
                if u.path == "/photo" and render:
                    ref = q.get("id", [""])[0]
                    # only photos that are in the index can be requested
                    if not con.execute("SELECT 1 FROM assets WHERE id=?", (ref,)).fetchone():
                        return self.send(404, "not found", "text/plain")
                    side = min(2560, max(400, int(q.get("w", ["2560"])[0] or 2560)))
                    return self.send(200, render(ref, side), "image/jpeg")
                if u.path == "/orig" and folder:
                    # the original file itself (NEF and all), for photos that are in the index
                    ref = q.get("id", [""])[0]
                    row = con.execute("SELECT ref FROM assets WHERE id=? AND source='folder'", (ref,)).fetchone()
                    path = (folder / row["ref"]).resolve() if row else None
                    if not path or folder not in path.parents or not path.is_file():
                        return self.send(404, "not found", "text/plain")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/octet-stream")
                    self.send_header("Content-Length", str(path.stat().st_size))
                    self.send_header("Content-Disposition", "attachment; filename*=UTF-8''"
                                     + urllib.parse.quote(path.name))
                    self.end_headers()
                    try:
                        with open(path, "rb") as f:
                            while chunk := f.read(1 << 20):
                                self.wfile.write(chunk)
                    except (BrokenPipeError, ConnectionResetError):
                        pass
                    return
                if u.path == "/api/groups":
                    groups: dict[str, dict] = {}
                    for r in con.execute(
                        "SELECT asset_id, idx, label, suspect FROM dogs"
                        " WHERE score IS NOT NULL AND label != ? ORDER BY score DESC", (hidden,)):
                        g = groups.setdefault(r["label"], dict(
                            label=r["label"], count=0, suspects=0,
                            cover=crop_url(r["asset_id"], r["idx"]),
                            named=not (r["label"] in special or r["label"].startswith("Unknown dog "))))
                        g["count"] += 1
                        g["suspects"] += r["suspect"] or 0
                    for r in con.execute("SELECT label, name, share FROM suggest WHERE share > 0"):
                        if r["label"] in groups and r["name"] in groups:
                            groups[r["label"]].update(like=r["name"], share=round(r["share"] * 100))
                    # unnamed groups that resemble the same named dog sit next to each other
                    out = sorted(groups.values(), key=lambda g: (
                        special.index(g["label"]) if g["label"] in special else -1,
                        not g["named"], g.get("like", "~"),
                        -g["suspects"] if g["named"] else 0,
                        -g["count"], g["label"]))
                    return self.send(200, out)
                if u.path == "/api/history":
                    h = con.execute("SELECT id, at, what FROM history ORDER BY id DESC LIMIT 1").fetchone()
                    snap = con.execute("SELECT at, note FROM snapshots ORDER BY id DESC LIMIT 1").fetchone()
                    return self.send(200, {**(dict(h) if h else {}),
                                           "snap": dict(snap) if snap else None})
                if u.path == "/api/decide":
                    # the next unnamed group to ask about: one screen of its photos, spread
                    # over the whole group so that a mixed group shows itself
                    skip = {"Unknown dog " + k for k in q.get("skip", [""])[0].split(".") if k}
                    todo = [r for r in con.execute(
                        "SELECT label, count(*) AS n FROM dogs WHERE label LIKE 'Unknown dog %'"
                        " AND score IS NOT NULL GROUP BY label ORDER BY n DESC") if r["label"] not in skip]
                    if not todo:
                        return self.send(200, {"label": "", "crops": []})
                    g = todo[0]
                    rows = con.execute(
                        "SELECT d.asset_id, d.idx, a.source, a.taken_at FROM dogs d JOIN assets a"
                        " ON a.id=d.asset_id WHERE d.label=? AND d.score IS NOT NULL"
                        " ORDER BY d.score DESC", (g["label"],)).fetchall()
                    # which named dogs this group looks most like, and how even the group is
                    names, centres = known_dogs(con)
                    E = np.stack([np.frombuffer(r[0], np.float32) for r in con.execute(
                        "SELECT emb FROM dogs WHERE label=? AND score IS NOT NULL ORDER BY score DESC"
                        " LIMIT 200", (g["label"],))])
                    centre = E.mean(0)
                    centre /= np.linalg.norm(centre) + 1e-9
                    even = float((E @ centre).mean())
                    likely = [names[k] for k in np.argsort(-(centres @ centre))[:4]] if names else []
                    # a very even group is almost certainly one dog: show a third row of it
                    lines = 3 if even >= 0.88 and len(rows) >= 18 else 2
                    shown = 6 * lines
                    pick = rows if len(rows) <= shown else [rows[k * (len(rows) - 1) // (shown - 1)] for k in range(shown)]
                    return self.send(200, dict(
                        label=g["label"], count=g["n"], left=len(todo) - 1, likely=likely, rows=lines,
                        crops=[dict(asset=r["asset_id"], idx=r["idx"], taken=(r["taken_at"] or "")[:10],
                                    name=r["asset_id"].rsplit("/", 1)[-1], link=link(r),
                                    crop=crop_url(r["asset_id"], r["idx"])) for r in pick]))
                if u.path == "/api/version":
                    return self.send(200, {"v": version[0]})
                if u.path == "/api/group":
                    rows = con.execute(
                        "SELECT d.asset_id, d.idx, d.score, d.suspect, d.why, a.source, a.taken_at, a.edited,"
                        " (m.label IS NOT NULL AND coalesce(m.ignored, 0) = 0) AS manual FROM dogs d"
                        " JOIN assets a ON a.id=d.asset_id"
                        " LEFT JOIN manual m ON m.asset_id=d.asset_id AND m.idx=d.idx"
                        " WHERE d.label=? AND d.score IS NOT NULL"
                        " ORDER BY coalesce(d.suspect, 0) DESC, d.why, d.score DESC",
                        (q.get("label", [""])[0],)).fetchall()
                    return self.send(200, [dict(
                        asset=r["asset_id"], idx=r["idx"], score=r["score"],
                        suspect=bool(r["suspect"]), why=r["why"] or "", manual=bool(r["manual"]),
                        taken=(r["taken_at"] or "")[:10], ts=r["taken_at"] or "",
                        day=(r["taken_at"] or "")[:10] or r["asset_id"].rpartition("/")[0] or "(top folder)",
                        link=link(r),
                        name=r["asset_id"].rsplit("/", 1)[-1],
                        edited=bool(r["edited"]) if r["edited"] is not None
                        else edited_name(r["asset_id"].rsplit("/", 1)[-1]),
                        smb=(smb_base.rstrip("/") + "/" + urllib.parse.quote(r["asset_id"])
                             if smb_base and r["source"] != "ref" else ""),
                        crop=crop_url(r["asset_id"], r["idx"])) for r in rows])
            finally:
                con.close()
            self.send(404, "not found", "text/plain")

        def do_POST(self):
            if self.refused():
                return
            # JSON-only: a cross-site form post from another web page cannot send this
            if self.headers.get("Content-Type", "").split(";")[0] != "application/json":
                return self.send(415, "json only", "text/plain")
            try:
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
            except ValueError:
                return self.send(400, "bad json", "text/plain")
            if self.path == "/api/recluster":
                # edits stay possible while this runs: only a second re-learn has to wait
                if not relock.acquire(blocking=False):
                    return self.send(409, "a re-learn is already running", "text/plain")
                try:
                    summary = recluster()
                except SystemExit as e:
                    return self.send(500, str(e), "text/plain")
                finally:
                    relock.release()
                return self.send(200, {"summary": summary})
            if self.path == "/api/restore":
                # back to the grouping as it was before the latest re-learn
                with lock:
                    con = db()
                    try:
                        snap = con.execute("SELECT * FROM snapshots ORDER BY id DESC LIMIT 1").fetchone()
                        if not snap:
                            return self.send(400, "no saved state", "text/plain")
                        n = con.execute(
                            "UPDATE dogs SET label=s.label, suspect=s.suspect, why=s.why"
                            " FROM snapshot_labels s WHERE s.snap_id=? AND s.asset_id=dogs.asset_id"
                            " AND s.idx=dogs.idx", (snap["id"],)).rowcount
                        con.execute("UPDATE suggest SET share=0")
                        con.execute("DELETE FROM snapshot_labels WHERE snap_id=?", (snap["id"],))
                        con.execute("DELETE FROM snapshots WHERE id=?", (snap["id"],))
                        con.commit()
                        return self.send(200, {"restored": snap["at"], "changed": n})
                    finally:
                        con.close()
            if self.path == "/api/undo":
                # put the last edit back exactly as it was: names, "not that dog" marks, groups
                with lock:
                    con = db()
                    try:
                        h = con.execute("SELECT * FROM history ORDER BY id DESC LIMIT 1").fetchone()
                        if not h:
                            return self.send(400, "nothing to undo", "text/plain")
                        items = json.loads(h["items"])
                        for a, i, m_label, m_ignored, d_label, rej in items:
                            if m_label is None:
                                con.execute("DELETE FROM manual WHERE asset_id=? AND idx=?", (a, i))
                            else:
                                con.execute(
                                    "INSERT INTO manual(asset_id, idx, label, ignored) VALUES(?,?,?,?)"
                                    " ON CONFLICT(asset_id, idx) DO UPDATE SET label=excluded.label,"
                                    " ignored=excluded.ignored, confirmed=0", (a, i, m_label, m_ignored))
                            con.execute("UPDATE dogs SET label=? WHERE asset_id=? AND idx=?", (d_label, a, i))
                            con.execute("DELETE FROM rejected WHERE asset_id=? AND idx=?", (a, i))
                            con.executemany("INSERT OR IGNORE INTO rejected(asset_id, idx, label)"
                                            " VALUES(?,?,?)", [(a, i, r) for r in rej])
                        con.execute("DELETE FROM history WHERE id=?", (h["id"],))
                        con.commit()
                        return self.send(200, {"undone": h["what"], "changed": len(items)})
                    finally:
                        con.close()
            if self.path not in ("/api/assign", "/api/reset", "/api/notdog"):
                return self.send(404, "not found", "text/plain")
            with lock:
                con = db()
                try:
                    if "group" in body:
                        keys = [(r[0], r[1]) for r in con.execute(
                            "SELECT asset_id, idx FROM dogs WHERE label=?", (body["group"],))]
                        if "expect" in body and len(keys) != int(body["expect"]):
                            return self.send(409, "groups changed", "text/plain")
                    else:
                        keys = [(str(a), int(i)) for a, i in body.get("crops", [])]
                    before = []
                    for a, i in keys:
                        m = con.execute("SELECT label, coalesce(ignored, 0) FROM manual"
                                        " WHERE asset_id=? AND idx=?", (a, i)).fetchone()
                        d = con.execute("SELECT label FROM dogs WHERE asset_id=? AND idx=?", (a, i)).fetchone()
                        rj = [r[0] for r in con.execute(
                            "SELECT label FROM rejected WHERE asset_id=? AND idx=?", (a, i))]
                        before.append([a, i, m[0] if m else None, m[1] if m else 0, d[0] if d else None, rj])
                    src_names = Counter(b[4] or "?" for b in before).most_common(2)
                    what = ("hid" if body.get("hide") else "undid naming of" if self.path == "/api/reset"
                            else "moved") + f" {len(keys)} photos from " + " + ".join(n for n, _ in src_names) \
                        + ("" if self.path == "/api/reset" or body.get("hide") else f" to {body.get('label', '')}")
                    if body.get("confirm"):
                        what = f"confirmed {len(keys)} photos as correct"
                    if self.path == "/api/notdog":
                        what = f"said {body.get('group', '')} ({len(keys)} photos) is not {body.get('label', '')}"
                    con.execute("INSERT INTO history(at, what, items) VALUES(datetime('now','localtime'),?,?)",
                                (what, json.dumps(before)))
                    con.execute("DELETE FROM history WHERE id <= (SELECT max(id) FROM history) - 50")
                    if self.path == "/api/notdog":
                        # the suggested dog is wrong for this whole group: remember it, so the
                        # suggestion does not come back and the model learns the difference
                        name = str(body.get("label", "")).strip()
                        if not name or "group" not in body:
                            return self.send(400, "group and label needed", "text/plain")
                        con.executemany("INSERT OR IGNORE INTO rejected(asset_id, idx, label) VALUES(?,?,?)",
                                        [(a, i, name) for a, i in keys])
                        con.execute("UPDATE suggest SET share=0 WHERE label=?", (body["group"],))
                    elif self.path == "/api/reset":
                        # remember which dog these photos were taken out of: "not that dog"
                        for a, i in keys:
                            was = con.execute("SELECT label FROM dogs WHERE asset_id=? AND idx=?",
                                              (a, i)).fetchone()
                            if was and was[0] and was[0] != hidden and was[0] not in special \
                                    and not was[0].startswith("Unknown dog "):
                                con.execute("INSERT OR IGNORE INTO rejected(asset_id, idx, label)"
                                            " VALUES(?,?,?)", (a, i, was[0].replace(" (other dog?)", "")))
                        con.executemany("DELETE FROM manual WHERE asset_id=? AND idx=?", keys)
                        con.executemany("UPDATE dogs SET label='Unsorted' WHERE asset_id=? AND idx=?", keys)
                    elif body.get("confirm"):
                        # "these are right": keep the name each photo has now, stop questioning it
                        for a, i in keys:
                            was = con.execute("SELECT label FROM dogs WHERE asset_id=? AND idx=?",
                                              (a, i)).fetchone()
                            if not was or not was[0] or was[0] in special or was[0] == hidden \
                                    or was[0].startswith("Unknown dog "):
                                continue
                            con.execute(
                                "INSERT INTO manual(asset_id, idx, label, ignored, confirmed) VALUES(?,?,?,0,1)"
                                " ON CONFLICT(asset_id, idx) DO UPDATE SET label=excluded.label,"
                                " ignored=0, confirmed=1", (a, i, was[0]))
                            con.execute("UPDATE dogs SET suspect=0, why=NULL WHERE asset_id=? AND idx=?", (a, i))
                    else:
                        label = hidden if body.get("hide") else str(body.get("label", "")).strip()
                        if not label or label in special or label.startswith("Unknown dog "):
                            return self.send(400, "that name is reserved", "text/plain")
                        con.executemany(
                            "INSERT INTO manual(asset_id, idx, label) VALUES(?,?,?)"
                            " ON CONFLICT(asset_id, idx) DO UPDATE SET label=excluded.label, ignored=0, confirmed=0",
                            [(a, i, label) for a, i in keys])
                        con.executemany("DELETE FROM rejected WHERE asset_id=? AND idx=? AND label=?",
                                        [(a, i, label) for a, i in keys])
                        con.executemany(
                            "UPDATE dogs SET label=?, suspect=0 WHERE asset_id=? AND idx=?",
                            [(label, a, i) for a, i in keys])
                    con.commit()
                finally:
                    con.close()
            self.send(200, {"changed": len(keys)})

    # Hot reload: when the program files change (and still compile) the server restarts
    # itself in place, and open pages reload on their own.
    import os
    import py_compile
    import sys
    import time
    here = Path(__file__).resolve().parent
    watched = [here / "dogweb.py", here / "dogindex.py"]
    stamp = lambda: max(f.stat().st_mtime for f in watched)
    version[0] = str(stamp())

    def watch():
        while True:
            time.sleep(2)
            try:
                if str(stamp()) == version[0]:
                    continue
                time.sleep(1)  # let a save finish
                for f in watched:
                    compile(f.read_text(), str(f), "exec")
            except Exception:
                continue  # half-saved or broken edit: keep serving the old version
            with relock, lock:  # never in the middle of an edit or a re-learn
                print("serve: program changed, restarting", flush=True)
                srv.server_close()
                os.execv(sys.executable, [sys.executable] + sys.argv)
    threading.Thread(target=watch, daemon=True).start()
    ThreadingHTTPServer.allow_reuse_address = True
    srv = ThreadingHTTPServer((args.host, args.port), H)
    print(f"serve: http://{args.host}:{args.port}/  (Ctrl-C to stop)", flush=True)
    srv.serve_forever()
