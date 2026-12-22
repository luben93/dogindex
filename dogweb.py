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
#bar,#starbar{position:fixed;left:0;right:0;bottom:0;background:#1d2128;border-top:1px solid #3a4352;padding:12px 24px;display:flex;gap:8px;align-items:center;flex-wrap:wrap}
#bar[hidden],#starbar[hidden],#stk[hidden]{display:none}#msg{color:#9aa8b8}
.j{display:flex;flex-wrap:wrap;gap:6px}.j:after{content:'';flex-grow:1000000}
.t{position:relative;flex:1 1 auto;max-width:100%;background:#0e1014;border-radius:5px;overflow:hidden;cursor:pointer;outline:3px solid transparent}
.t img{height:100%;min-width:100%;object-fit:cover;display:block;opacity:0;transition:opacity .2s}.t img.in{opacity:1}.t.on,.c.on{outline-color:#f5c542}
.t .b{position:absolute;left:6px;bottom:6px;display:flex;gap:4px;font-size:12px}.t .b i{font-style:normal;background:#000b;border-radius:3px;padding:1px 6px}.t .b i.e{background:#6fc3ff}
.t .cap{position:absolute;left:0;right:0;bottom:0;padding:22px 8px 6px;background:linear-gradient(transparent,#000d);font-size:12px;color:#c9d3df;line-height:1.5}
.t .st{position:absolute;top:5px;right:5px;background:#000a;border:0;color:#fff;font-size:20px;line-height:1;padding:4px 8px}.t.on .st{color:#f5c542}
#stk{position:fixed;inset:0;background:#000d;z-index:6;overflow:auto;padding:24px}.pn{background:#1d2128;border-radius:8px;padding:16px}
.g.f{grid-template-columns:repeat(auto-fill,minmax(300px,1fr))}.g.f .c img{height:330px}label{color:#9aa8b8}
@keyframes spin{to{transform:rotate(360deg)}}
#spin{flex:0 0 auto;width:16px;height:16px;border:2px solid #3a4352;border-top-color:#8ab4ff;border-radius:50%;animation:spin .8s linear infinite}#spin[hidden]{display:none}
#main:empty::after{content:'Loading the dogs…';display:block;margin:80px auto;width:max-content;color:#9aa8b8;padding-left:30px;background:radial-gradient(circle at 9px 50%,#8ab4ff 3px,transparent 4px) no-repeat;animation:pulse 1s ease-in-out infinite alternate}
@keyframes pulse{from{opacity:.4}to{opacity:1}}
</style>
<header><a onclick="go('')">Dog index</a><span id=stat></span>
<span id=spin hidden title="Working…"></span><span id=msg style="flex:0 1 auto"></span>
<span id=modes style="flex:0 0 auto;display:flex;gap:4px"><button data-m=dogs onclick="location.hash=''" title="All dogs: browse, name, merge and tidy the groups">Overview</button>
<button data-m=decide onclick="location.hash='decide'" title="One screen of photos at a time: say which dog it is, or skip">Decide</button>
<button data-m=select onclick="location.hash='select'" title="Choose photos: look-alike frames are folded into stacks, star the ones to keep and download them">Select</button></span>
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
<div id=starbar hidden><b class=w>&#9733; <span id=starn></span> starred</b><span id=starw></span>
<button class=p id=stardl onclick="downloadStars()" title="One zip with the original files of every starred photo, RAW included. The stars are then reset; the set stays under Earlier selections.">Download all</button>
<button onclick="location.hash='select/starred'">Show starred</button>
<button onclick="clearStars()" title="Take all stars away. They are kept as a set under Earlier selections.">Clear</button></div>
<div id=stk hidden onclick="closeStack()"></div>
<datalist id=names></datalist><img id=zoom>
<script>
const $=s=>document.querySelector(s), esc=s=>String(s).replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
let cur='', crops=[], sel=new Set(), last=-1, tile=null, more=null;
// a spinner in the header whenever the server takes more than a moment to answer
let busy=0,spinT=null;
const spin=d=>{busy+=d;clearTimeout(spinT);if(busy>0)spinT=setTimeout(()=>{$('#spin').hidden=false},250);else $('#spin').hidden=true};
const api=(p,body)=>{if(body&&p!='/api/recluster')say('Saving…');
  const quiet=p=='/api/version';if(!quiet)spin(1);
  return fetch(p,body?{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)}:{}).then(async r=>{if(!r.ok)throw new Error(await r.text());return r.json()})
    .finally(()=>{if(!quiet)spin(-1)})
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
  clearSel(false);zoomOff();closeStack();
  const mode=location.hash.startsWith('#select')?'select':location.hash=='#decide'?'decide':'dogs';
  document.querySelectorAll('#modes button').forEach(b=>b.classList.toggle('p',b.dataset.m==mode));
  if(location.hash.startsWith('#select'))return selectView();
  $('#starbar').hidden=true;
  const groups=await api('/api/groups');
  $('#names').innerHTML=groups.filter(g=>g.named).map(g=>`<option value="${esc(g.label)}">`).join('');
  api('/api/history').then(h=>{const r=$('#restore');r.hidden=!h.snap;if(h.snap){r.textContent='Back to before re-learn ('+h.snap.at.slice(5,16)+')';r.title='Puts every group back as it was before the latest re-learn. Before it: '+h.snap.note+'. The five latest re-learns can be taken back, newest first. Names you gave since then are kept and applied at the next re-learn.'}
    const b=$('#undo');b.hidden=!h.what;b.textContent='Undo: '+(h.what||'');b.title='Your last change, made '+(h.at||'')+'. Click to put it back exactly as it was. Up to 50 changes can be undone, newest first.'});
  $('#stat').textContent=`${groups.filter(g=>g.named||g.label.startsWith('Unknown dog')).length} dogs · ${groups.reduce((a,g)=>a+g.count,0)} photos`;
  if(location.hash=='#decide')return decide(groups);
  if(!cur){
    const k=localStorage.dogKind||'all';
    $('#stat').innerHTML=esc($('#stat').textContent)+(k!='all'?` · <span class=w>file filter on inside groups: ${k=='jpg'?'JPG only':k=='raw'?'RAW only':'edited JPG only'}</span> <button class=s onclick="localStorage.dogKind='all';render()">turn off</button>`:'');
    // a collage: every dog as one picture in rows that fill the width; named dogs get the taller rows
    const card=(g,k)=>`${k&&groups[k-1].named&&!g.named?'<span style="flex-basis:100%"></span>':''}<div class=t style="height:${g.named?250:170}px;min-width:${g.named?150:100}px" onclick="go(${esc(JSON.stringify(g.label))})"><img class=in loading=lazy src="${g.cover}"><span class=cap><b>${esc(g.label)}</b> · ${g.count} photos${g.suspects?` · <span class=w>${g.suspects} to check</span>`:''}${g.like?`<br>looks like <b>${esc(g.like)}</b> (${g.share}%) <button class=s onclick='event.stopPropagation();mergeInto(${esc(JSON.stringify(g.label))},${esc(JSON.stringify(g.like))},${g.count})'>merge</button><button class=s title="Not ${esc(g.like)}: drop this suggestion and teach the tool the difference" onclick='event.stopPropagation();notDog(${esc(JSON.stringify(g.label))},${esc(JSON.stringify(g.like))},${g.count})'>✕</button>`:''}</span></div>`;
    let at=0;const next=()=>{const h=groups.slice(at,at+300).map((g,k)=>card(g,at+k)).join('');at+=300;return h};
    $('#main').innerHTML='<div class=j id=grid>'+next()+'</div>';more=at>=groups.length?null:()=>{$('#grid').insertAdjacentHTML('beforeend',next());if(at>=groups.length)more=null};fillMore();
    return}
  // A big group comes in two steps: the first screenful at once, then the whole group.
  // Sorted by day the first photos are not the first ones shown, so that view waits for all.
  const label=cur,h0=location.hash,url='/api/group?label='+encodeURIComponent(label);
  if(localStorage.dogByDay=='1')return drawGroup(await api(url));
  const part=await api(url+'&first=400');
  if(location.hash!=h0)return;
  if(part.total<=part.crops.length)return drawGroup(part.crops);
  drawGroup(part.crops,part.total);
  const full=await api(url);
  if(location.hash!=h0)return;
  if(sel.size)return growGroup(full);
  const y=scrollY;drawGroup(full);
  while(more&&document.documentElement.scrollHeight<y+innerHeight+600)more();
  scrollTo(0,y);
}
let groupMore=()=>{};
// the whole group arrived while photos were selected: keep the page, add the rest below
function growGroup(full){
  const kind=localStorage.dogKind||'all',isJpg=c=>/\.jpe?g$/i.test(c.name);let l=full;
  if(kind=='jpg')l=l.filter(isJpg);if(kind=='raw')l=l.filter(c=>!isJpg(c));if(kind=='edited')l=l.filter(c=>c.edited);
  if(localStorage.dogOnlyCheck=='1'&&l.some(c=>c.suspect))l=l.filter(c=>c.suspect);
  crops=l;const c=$('#cnt');if(c)c.textContent=l.length;const n=$('#grpnote');if(n)n.remove();
  groupMore();fillMore()}
function drawGroup(all,loading){
  crops=all;groupMore=()=>{};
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
    const step=()=>{$('#grid').insertAdjacentHTML('beforeend',next());if(at>=crops.length)more=null};
    body='<div class=g id=grid>'+next()+'</div>';more=step;groupMore=()=>{if(!more&&at<crops.length)more=step}}
  $('#main').innerHTML=`<h1>${esc(cur)}${loading?` <span id=grpnote class=sub style="font-size:14px;font-weight:400">· the first ${crops.length} of ${loading} photos, loading the rest…</span>`:''}</h1><p class=sub><span id=cnt>${crops.length}</span>${kind=='all'?'':` of ${total}`} photos${kind=='jpg'?' (JPG only)':kind=='raw'?' (RAW only)':kind=='edited'?' (edited JPG only)':''}, ${byDay?'one row per day (photos without a date yet are listed by folder)':'best first'}. Hover a photo to see the whole picture. Click photos to select them (shift-click for a range), then move them to split the group.</p>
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
// ---- Select: choosing photos. One picture per stack of look-alike frames; a star marks
// the frame to keep. Stars are downloaded together and then reset.
let S={by:{},tiles:[],items:[],frames:[],open:null,h:''};
const enc=encodeURIComponent,mb=b=>b>=1e9?(b/1e9).toFixed(1)+' GB':b<1e6?'under 1 MB':Math.round(b/1e6)+' MB';
const pic=(a,crop)=>`<img loading=lazy class=in src="/thumb?id=${enc(a)}" onerror="this.onerror=null;this.src='${crop}'">`;
// in the collage the dog itself is shown at once, and the whole photo fades in over it when it has arrived
const tpic=(a,crop)=>`<img loading=lazy src="/thumb?id=${enc(a)}" onload="this.className='in'" onerror="this.remove()">`;
const many=(n,one,more)=>n+' '+(n==1?one:more||one+'s');
function showStars(st){const on=location.hash.startsWith('#select');$('#starbar').hidden=!st.n||!on;$('#starn').textContent=st.n;
  $('#starw').textContent=st.can_download?`${many(st.files,'file')}, ${mb(st.bytes)}`:'the photo folder is not attached, so nothing can be downloaded';$('#stardl').disabled=!st.can_download}
async function starBar(){try{showStars(await api('/api/stars'))}catch(e){$('#starbar').hidden=true}}
const selHead=()=>`<div class=row><button onclick="location.hash='select'">Shoots and dogs</button><button onclick="location.hash='select/starred'">Starred</button><button onclick="location.hash='select/past'">Earlier selections</button></div>`;
async function selectView(){
  more=null;crops=[];$('#stat').textContent='';
  const h=location.hash.slice(8);starBar();
  if(h=='past')return pastView();
  if(h)return collage(h);
  const by=localStorage.selBy||'shoot',d=await api('/api/shoots?by='+by);
  if(!d.ready){$('#main').innerHTML='<h1>Select photos</h1><p class=sub>The photos have not been put into stacks yet. Run <b>./dog.sh stack</b> first: it takes a minute and does not read the photos again.</p>';return}
  S.items=d.items;
  $('#main').innerHTML=`<h1>Select photos</h1><p class=sub>Frames that look alike (a burst, the same pose a moment later, copies of one shot) are folded into a stack, so there is far less to look through. Open a ${by=='dog'?'dog':'shoot'}, star the photos to keep, then download them all at once.</p>${selHead()}
  <div class=row><button ${by=='shoot'?'class=p':''} onclick="localStorage.selBy='shoot';render()">By shoot</button><button ${by=='dog'?'class=p':''} onclick="localStorage.selBy='dog';render()">By dog</button>
  <input id=selq placeholder="filter by ${by=='dog'?'name':'folder or date'}" oninput="drawItems()"><label><input type=checkbox id=selne onchange="drawItems()" style="min-width:0"> only where something is not edited yet</label></div><div class=j id=grid></div>`;
  drawItems()}
function drawItems(){const f=$('#selq').value.toLowerCase(),ne=$('#selne').checked,kind=(localStorage.selBy||'shoot')=='dog'?'d':'s';
  const L=S.items.filter(g=>(!f||(g.name+' '+g.day).toLowerCase().includes(f))&&(!ne||g.edited<g.stacks));let at=0;
  const card=g=>`<div class=t style="height:210px;min-width:130px" title="${esc(g.name)}" onclick="location.hash='select/${kind}='+enc(${esc(JSON.stringify(g.key))})"><img class=in loading=lazy src="${g.crop}"><span class=cap><b>${esc(g.name.split('/').slice(-2).join(' / '))}</b>${g.day?' · '+esc(g.day):''}<br>${many(g.stacks,'stack')} · ${many(g.photos,'photo')}${g.edited?` · <span class=e>${g.edited} edited</span>`:''}${g.stars?` · <span class=w>&#9733; ${g.stars}</span>`:''}</span></div>`;
  const next=()=>{const h=L.slice(at,at+300).map(card).join('');at+=300;return h};
  $('#grid').innerHTML=next()||'<p class=sub>Nothing matches.</p>';more=()=>{$('#grid').insertAdjacentHTML('beforeend',next());if(at>=L.length)more=null};fillMore()}
async function collage(h){
  const v=decodeURIComponent(h.slice(2)),d=await api('/api/select?'+(h=='starred'?'starred=1':(h[0]=='d'?'dog=':'shoot=')+enc(v)));
  S.tiles=d.tiles;S.by={};for(const t of d.tiles)S.by[t.s]=t;S.title=d.title;S.h=h;drawCollage()}
function drawCollage(){
  const order=localStorage.selOrder||'time',ne=localStorage.selNotEd=='1',size=localStorage.selSize||'m',H={s:150,m:230,l:340}[size];
  let T=S.tiles.filter(t=>!ne||!t.e);
  if(order=='best')T=[...T].sort((a,b)=>(b.star?1:0)-(a.star?1:0)||(b.e?1:0)-(a.e?1:0)||(b.q!=null)-(a.q!=null)||(b.q??b.p)-(a.q??a.p));
  // best first: the top of the list gets a taller row
  const big=order=='best'?Math.min(24,Math.ceil(T.length*.12)):0;let at=0;
  const tile=(t,k)=>{const h=k<big?Math.round(H*1.5):H;return `<div class="t${t.star?' on':''}" data-s=${t.s} style="height:${h}px;${t.r?`width:${Math.round(h*t.r)}px;flex-grow:${t.r}`:`min-width:${Math.round(h*.6)}px`};background:#0e1014 url('${t.crop}') center/cover" onclick="openStack(${t.s})" title="${t.n>1?t.n+' similar frames - click to see them all':'A single frame - click to see it larger'}${t.t?' · '+esc(t.t.slice(0,16).replace('T',' ')):''}">${tpic(t.a,t.crop)}<span class=b>${t.n>1?`<i>&times;${t.n}</i>`:''}${t.e?'<i class=e>edited</i>':''}${t.c?`<i>${t.c} cop${t.c>1?'ies':'y'}</i>`:''}</span><button class=st title="Star: keep this photo" onclick="event.stopPropagation();starTile(${t.s})">&#9733;</button></div>`};
  const next=()=>{const h=T.slice(at,at+120).map((t,k)=>(big&&at+k==big?'<span style="flex-basis:100%"></span>':'')+tile(t,at+k)).join('');at+=120;return h};
  const frames=T.reduce((a,t)=>a+t.n,0),b=(k,v,txt)=>`<button ${localStorage[k]==v||(!localStorage[k]&&(v=='time'||v=='m'))?'class=p':''} onclick="localStorage.${k}='${v}';drawCollage()">${txt}</button>`;
  $('#main').innerHTML=`<h1>${esc(S.title)}</h1><p class=sub>${many(T.length,'stack')} standing for ${many(frames,'photo')}${ne?' (stacks with an edited photo are left out)':''}. Each picture is the best frame of its stack. Click it to see the whole stack; click the star to keep that photo.</p>${selHead()}
  <div class=row>${b('selOrder','time','In the order taken')}${b('selOrder','best','Best first')}<span style="width:14px"></span>${b('selSize','s','Small')}${b('selSize','m','Medium')}${b('selSize','l','Large')}
  <label><input type=checkbox ${ne?'checked':''} onchange="localStorage.selNotEd=this.checked?'1':'0';drawCollage()" style="min-width:0"> hide stacks that already have an edited photo</label></div>
  <div class=j id=grid>${next()}</div>${T.length?'':'<p class=sub>Nothing here.</p>'}`;
  more=at>=T.length?null:()=>{$('#grid').insertAdjacentHTML('beforeend',next());if(at>=T.length)more=null};fillMore()}
function touch(t){const el=document.querySelector(`.t[data-s="${t.s}"]`);if(!el)return;el.classList.toggle('on',!!t.star);
  el.style.backgroundImage=`url('${t.crop}')`;el.querySelector('img')?.remove();el.insertAdjacentHTML('afterbegin',tpic(t.a,t.crop))}
async function starTile(s){const t=S.by[s],r=await api('/api/star',{asset:t.star||t.a,on:!t.star});
  say(r.star?'Starred':'Star removed');showStars(r);if(t.stars>1)return collage(S.h);
  t.star=r.star;t.stars=r.star?1:0;touch(t);if(r.star&&t.n>1)openStack(s)}
async function openStack(s){const d=await api('/api/select?stack='+s);S.open=s;S.frames=d.frames;drawStack()}
function closeStack(){$('#stk').hidden=true;$('#stk').innerHTML='';S.open=null}
addEventListener('keydown',e=>{if(e.key=='Escape'&&S.open!==null)closeStack()});
function drawStack(){const F=S.frames;$('#stk').hidden=false;
  $('#stk').innerHTML=`<div class=pn onclick="event.stopPropagation()"><div class=row><b>${F.length>1?F.length+' similar frames':'One frame'}</b><span class=sub style="margin:0;flex:1">${F.length>1?'Best first. ':''}Click a photo to give it the star${F.length>1?'; a stack holds one star, so it moves':''}. Click the starred photo to take the star away.</span><button onclick="closeStack()">Close (Esc)</button></div>
  <div class="g f">${F.map((f,i)=>`<div class="c${f.star?' on':''}" onclick="starFrame(${i})">${pic(f.a,f.crop)}<div><a href="/photo?id=${enc(f.a)}" target=_blank onclick="event.stopPropagation()">view</a><a href="/orig?id=${enc(f.a)}" title="Download this one file (${esc(f.name)})" onclick="event.stopPropagation()" style="margin-right:8px">download</a>${f.star?'<b class=w>&#9733; starred</b> · ':''}${i+1}${f.q!=null?' · <b title="How good this frame is: face in focus and well lit, calm background">'+f.q.toFixed(2)+'</b>':''} · ${esc(f.t.slice(11)||f.name)}${f.e?' · <span class=e>edited</span>':''}${f.copies.map((c,k)=>` · <a href="/photo?id=${enc(c)}" target=_blank title="${esc(c.split('/').pop())}" onclick="event.stopPropagation()" style="float:none">copy ${k+1}</a>`).join('')}</div></div>`).join('')}</div></div>`}
async function starFrame(i){const f=S.frames[i],r=await api('/api/star',{asset:f.a,on:!f.star});
  S.frames.forEach(x=>x.star=false);f.star=!!r.star;const t=S.by[S.open];
  if(t){t.star=r.star;t.stars=r.star?1:0;if(r.star){t.a=f.a;t.crop=f.crop}touch(t)}
  say(r.star?'Starred':'Star removed');showStars(r);drawStack()}
async function downloadStars(){const r=await api('/api/star-batch',{download:true});
  say(`Selection ${r.id}: the download of ${many(r.n,'photo')} has started and the stars are reset. It can be fetched again under Earlier selections.`);
  location.href='/batch.zip?id='+r.id;setTimeout(render,800)}
async function clearStars(){if(!confirm('Take all stars away? They are kept as a set under Earlier selections, so this can be taken back.'))return;
  const r=await api('/api/star-batch',{download:false});say(`${many(r.n,'star')} put aside as selection ${r.id}`);render()}
async function pastView(){const B=await api('/api/batches');
  $('#main').innerHTML=`<h1>Earlier selections</h1><p class=sub>Each time the stars are downloaded or cleared, they are kept here as a set. A set can be downloaded again, or its photos starred again.</p>${selHead()}`+
  (B.length?B.map(b=>`<div class=row><b>Selection ${b.id}</b><span class=sub style="margin:0">${esc(b.at)} · ${many(b.n,'photo')} · ${b.downloaded?'downloaded':'put aside, not downloaded'}</span><button onclick="location.href='/batch.zip?id=${b.id}'">Download${b.downloaded?' again':''}</button><button onclick="restoreStars(${b.id})">Star these again</button></div>`).join(''):'<p class=sub>None yet.</p>')}
async function restoreStars(id){const r=await api('/api/star-restore',{id});say(`${many(r.n,'photo')} starred again`);starBar()}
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
// while a re-learn runs, show how far it is (also after reloading the page)
let relearnTimer=0;
function watchRelearn(){clearInterval(relearnTimer);relearnTimer=setInterval(async()=>{
  try{const p=await (await fetch('/api/relearn')).json();
    if(p.pct==null){clearInterval(relearnTimer);return}
    say(`Re-learning… ${p.pct}%`+(p.step?` (${p.step})`:''))}catch(e){}},2000)}
fetch('/api/relearn').then(r=>r.json()).then(p=>{if(p.pct!=null){say(`Re-learning… ${p.pct}%`);watchRelearn()}}).catch(()=>{});
$('#relearn').onclick=async()=>{say('Re-learning…');watchRelearn();try{const r=await api('/api/recluster',{});say(r.summary);sessionStorage.removeItem('dogSkip')}catch(e){say('Failed: '+e.message)}clearInterval(relearnTimer);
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


def serve(args, db_open, recluster, hidden: str, render=None, raw_ext=frozenset()):
    work: Path = args.work
    crops_dir = (work / "crops").resolve()
    folder = Path(args.folder).expanduser().resolve() if args.folder else None
    lock = threading.Lock()
    # The index layout is checked once, at start. Doing it on every request needed the
    # write lock each time, so the page froze whenever a scan or analysis held it.
    import dogselect
    first = db_open(work)
    dogselect.prepare_db(first)
    # Every dog row carries its embedding (a few KB), so a question about labels and
    # scores alone read the whole file. This index answers those from a few MB.
    # It also carries "why", so that listing one group never touches the large rows.
    first.execute("DROP INDEX IF EXISTS dogs_label_score")  # an earlier, narrower version
    first.execute("CREATE INDEX IF NOT EXISTS dogs_by_label ON dogs(label, score, suspect, asset_id, idx, why)")
    first.commit()
    first.close()

    # Answers that take seconds on a slow machine are kept until the index changes.
    # One connection stays open only to notice that: SQLite changes its data_version
    # whenever any other connection (this page, a re-learn, an analysis run) commits.
    import sqlite3 as _sqlite3
    watcher = _sqlite3.connect(work / "index.db", timeout=60, check_same_thread=False)
    watcher_lock = threading.Lock()
    seen = {"v": None, "gen": 0}

    def data_stamp():
        with watcher_lock:
            v = watcher.execute("PRAGMA data_version").fetchone()[0]
            if v != seen["v"]:
                seen.update(v=v, gen=seen["gen"] + 1)
            return seen["gen"]
    kept: dict[str, tuple] = {}
    kept_lock = threading.Lock()

    def remembered(key, make):
        stamp_now = data_stamp()
        with kept_lock:
            hit = kept.get(key)
            if hit and hit[0] == stamp_now:
                return hit[1]
        value = make()
        with kept_lock:
            kept[key] = (stamp_now, value)
        return value

    def db():
        import sqlite3
        con = sqlite3.connect(work / "index.db", timeout=60)
        con.row_factory = sqlite3.Row
        # Read the file through memory mapping: shared by every request and kept by the
        # system between them, so looking up thousands of photos stays fast on a small CPU.
        con.execute("PRAGMA mmap_size=2147483648")
        con.execute("PRAGMA cache_size=-16384")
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
    known = {"at": 0.0, "stamp": None, "names": [], "centres": None}
    known_lock = threading.Lock()

    def known_dogs(con):
        """The average look of each named dog, from its 200 best photos. Rebuilt when the
        index changed (at most every two minutes), so that a name given a moment ago is
        offered as an answer too."""
        with known_lock:
            stamp_now = data_stamp()
            if known["stamp"] != stamp_now and (known["stamp"] is None or _time.time() - known["at"] > 120):
                # first pick the rows from the small index, then read only their embeddings
                pick = [r[0] for r in con.execute(
                    "SELECT rid FROM (SELECT rowid AS rid, row_number() OVER"
                    " (PARTITION BY label ORDER BY score DESC) rn FROM dogs WHERE score IS NOT NULL"
                    " AND label NOT LIKE 'Unknown dog %' AND label NOT LIKE '%(other dog?)'"
                    " AND label NOT IN (?, ?, ?)) WHERE rn <= 200", (hidden, *special))]
                by: dict[str, list] = {}
                for k in range(0, len(pick), 900):
                    part = pick[k:k + 900]
                    for label, emb in con.execute(
                            f"SELECT label, emb FROM dogs WHERE rowid IN ({','.join('?' * len(part))})", part):
                        by.setdefault(label, []).append(np.frombuffer(emb, np.float32))
                names = [n for n in by if len(by[n]) >= 5]
                C = np.stack([np.mean(by[n], 0) for n in names]) if names else None
                if C is not None:
                    C /= np.linalg.norm(C, axis=1, keepdims=True) + 1e-9
                known.update(at=_time.time(), stamp=stamp_now, names=names, centres=C)
            return known["names"], known["centres"]

    def list_groups(con):
        """Every group with its size, its best photo as cover and how many photos look wrong.
        Counted by the database from the small label index: no embedding is read."""
        groups: dict[str, dict] = {}
        # with a single max(), SQLite takes asset_id and idx from the row of the best score
        for r in con.execute(
                "SELECT label, count(*) AS n, sum(coalesce(suspect, 0)) AS s, asset_id, idx, max(score)"
                " FROM dogs WHERE score IS NOT NULL AND label != ? GROUP BY label", (hidden,)):
            groups[r["label"]] = dict(
                label=r["label"], count=r["n"], suspects=r["s"],
                cover=crop_url(r["asset_id"], r["idx"]),
                named=not (r["label"] in special or r["label"].startswith("Unknown dog ")))
        for r in con.execute("SELECT label, name, share FROM suggest WHERE share > 0"):
            if r["label"] in groups and r["name"] in groups:
                groups[r["label"]].update(like=r["name"], share=round(r["share"] * 100))
        # unnamed groups that resemble the same named dog sit next to each other
        return sorted(groups.values(), key=lambda g: (
            special.index(g["label"]) if g["label"] in special else -1,
            not g["named"], g.get("like", "~"),
            -g["suspects"] if g["named"] else 0,
            -g["count"], g["label"]))

    def group_rows(con, label: str, limit: int = -1) -> list[dict]:
        """The photos of one group, the ones that look wrong first; all of them, or the
        first few. The order is found from the small label index, and only the photos
        returned are looked up further."""
        rows = con.execute(
            "SELECT d.asset_id, d.idx, d.score, d.suspect, d.why, a.source, a.taken_at, a.edited,"
            " (m.label IS NOT NULL AND coalesce(m.ignored, 0) = 0) AS manual"
            " FROM (SELECT asset_id, idx, score, suspect, why FROM dogs"
            "       WHERE label=? AND score IS NOT NULL"
            "       ORDER BY coalesce(suspect, 0) DESC, why, score DESC LIMIT ?) d"
            " JOIN assets a ON a.id=d.asset_id"
            " LEFT JOIN manual m ON m.asset_id=d.asset_id AND m.idx=d.idx"
            " ORDER BY coalesce(d.suspect, 0) DESC, d.why, d.score DESC",
            (label, limit)).fetchall()
        return [dict(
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
            crop=crop_url(r["asset_id"], r["idx"])) for r in rows]

    # The answers for the two groups opened last, as ready JSON, until the index changes.
    # A big group is asked for twice: first one screenful, which is looked up on its own,
    # then whole, which is put together in the background meanwhile.
    group_kept: list[tuple] = []
    group_busy: dict[tuple, threading.Event] = {}

    def group_whole(label: str, stamp_now) -> tuple:
        key = (label, stamp_now)
        with kept_lock:
            hit = next((g for g in group_kept if g[0] == key), None)
            busy = group_busy.get(key) if hit is None else None
            mine = hit is None and busy is None
            if mine:
                busy = group_busy[key] = threading.Event()
        if hit is not None:
            return hit
        if not mine:
            busy.wait()
            return group_whole(label, stamp_now)
        try:
            con = db()
            try:
                rows = group_rows(con, label)
            finally:
                con.close()
            hit = (key, json.dumps(rows).encode(), len(rows))
            with kept_lock:
                group_kept[:] = [g for g in group_kept if g[0][0] != label][-1:] + [hit]
            return hit
        finally:
            with kept_lock:
                group_busy.pop(key, None)
            busy.set()

    def group_answer(con, label: str, first: int | None) -> bytes:
        stamp_now = data_stamp()
        if first is None:
            return group_whole(label, stamp_now)[1]
        with kept_lock:
            hit = next((g for g in group_kept if g[0] == (label, stamp_now)), None)
        total = hit[2] if hit else con.execute(
            "SELECT count(*) FROM dogs WHERE label=? AND score IS NOT NULL", (label,)).fetchone()[0]
        rows = group_rows(con, label, first)
        if hit is None and total > len(rows):
            threading.Thread(target=group_whole, args=(label, stamp_now), daemon=True).start()
        return json.dumps({"total": total, "crops": rows}).encode()

    chooser = dogselect.Select(work, folder, crop_url, render, raw_ext, hidden)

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

        def send(self, code, body, ctype="application/json", keep=False):
            if not isinstance(body, bytes):
                if isinstance(body, str) and code >= 400 and ctype == "application/json":
                    ctype = "text/plain"
                body = (body if isinstance(body, str) else json.dumps(body)).encode()
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            if keep:
                self.send_header("Cache-Control", "private, max-age=86400")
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
                if u.path == "/thumb":
                    data = chooser.thumb(con, q.get("id", [""])[0])
                    if not data:
                        return self.send(404, "not found", "text/plain")
                    return self.send(200, data, "image/jpeg", keep=True)
                if u.path == "/batch.zip" and folder:
                    # the original files of one set of stars; only reads
                    batch = int(q.get("id", ["0"])[0] or 0)
                    files = chooser.batch_files(con, batch)
                    con.close()
                    if not files:
                        return self.send(404, "this selection is empty, or the photo folder is not attached", "text/plain")
                    self.protocol_version = "HTTP/1.1"   # for a length that is not known ahead
                    self.close_connection = True
                    self.send_response(200)
                    self.send_header("Content-Type", "application/zip")
                    self.send_header("Content-Disposition", f'attachment; filename="dog-photos-{batch}.zip"')
                    self.send_header("Transfer-Encoding", "chunked")
                    self.send_header("Connection", "close")
                    self.end_headers()
                    out = dogselect.Chunked(self.wfile)
                    try:
                        dogselect.write_zip(out, files)
                        out.finish()
                    except OSError:
                        # stopped by the browser, or a photo broke off while being read: the
                        # download fails visibly, and the selection is still there to fetch again
                        pass
                    return
                got = chooser.get(u.path, q, con)
                if got:
                    return self.send(*got)
                if u.path == "/api/groups":
                    return self.send(200, remembered("groups", lambda: list_groups(con)))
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
                if u.path == "/api/relearn":
                    return self.send(200, getattr(recluster, "progress", {"pct": None}))
                if u.path == "/api/group":
                    first = q.get("first", [""])[0]
                    return self.send(200, group_answer(con, q.get("label", [""])[0],
                                                       min(int(first), 1000) if first.isdigit() else None))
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
            if self.path in ("/api/star", "/api/star-batch", "/api/star-restore"):
                with lock:
                    con = db()
                    try:
                        return self.send(*chooser.post(self.path, body, con))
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
                        # "chip" names the dog already called "Chip": keep its spelling
                        same = con.execute("SELECT label FROM dogs WHERE label=? COLLATE NOCASE"
                                           " GROUP BY label ORDER BY count(*) DESC LIMIT 1", (label,)).fetchone()
                        if same:
                            label = same[0]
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
    watched = [here / "dogweb.py", here / "dogindex.py", here / "dogselect.py"]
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

    def warm():
        """Work out the slow answers once at start, so the first visit does not wait."""
        con = db()
        try:
            remembered("groups", lambda: list_groups(con))
            known_dogs(con)
        except Exception as e:  # a busy or half-written index: the first visit does it
            print(f"serve: warm-up skipped ({e})", flush=True)
        finally:
            con.close()
    threading.Thread(target=warm, daemon=True).start()
    ThreadingHTTPServer.allow_reuse_address = True
    srv = ThreadingHTTPServer((args.host, args.port), H)
    print(f"serve: http://{args.host}:{args.port}/  (Ctrl-C to stop)", flush=True)
    srv.serve_forever()
