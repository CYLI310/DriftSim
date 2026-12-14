"""The live view of ``driftsim-live`` at http://127.0.0.1:8770 (stdlib HTTP server, localhost only).

GET  /             the page: status, the last 10 s of the drift (sideslip and speed against the targets,
                   commands, grip estimate, safety filter), episode returns per policy version, updates
GET  /api/state    LiveStatus.snapshot (``?since=<t>``: only newer steps)
POST /api/control  {"action": "pause" | "evaluate" | "revert" | "stop", "value": true|false}
POST /api/rc       the Drive panel (a car without a receiver, use_rc 0): {"steer", "throttle", "hold"} from the
                   keys or a gamepad, 20 times a second; answers the car's state. Input not refreshed within
                   0.25 s counts as let go (VirtualTransmitter), so a frozen or hidden page stops the car.
POST /api/carmode  {"mode": "manual" | "auto"}: drive it yourself, or let the policy drift (hold Space)
"""
from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

from ..deploy import rc_protocol as P
from .actor import LiveStatus

ACTIONS = ("pause", "evaluate", "revert", "stop")


def drive_state(car) -> dict:
    """The Drive panel's view of the car: who drives it now and why."""
    t = getattr(car, "t", None)
    tx = getattr(car, "transmitter", None)
    if t is None or not hasattr(car, "link"):
        return dict(car=False)
    out = dict(car=True, receiver=tx is None, transmitter=tx.state() if tx else None,
               throttle_max=tx.throttle_max if tx else None, mode=P.MODE_NAMES.get(t.mode, "?"),
               reason=P.REASONS.get(t.reason, "?"), fresh=bool(car.fresh()), rc_ok=t.has(P.F_RC_OK),
               deadman=t.has(P.F_DEADMAN), override=t.has(P.F_OVERRIDE), enabled=t.has(P.F_ENABLED),
               out_steer=round(t.out_steer, 3), out_throttle=round(t.out_throttle, 3), rtt_ms=t.rtt_ms,
               speed=round((t.vel_x ** 2 + t.vel_y ** 2) ** 0.5, 2), battery_v=round(t.battery_v, 2))
    return out


def serve(status: LiveStatus, port: int = 8770, car=None) -> ThreadingHTTPServer:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args) -> None:
            pass

        def _send(self, code: int, body: bytes, kind: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", kind)
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _local(self) -> bool:
            host = (self.headers.get("Host") or "").split(":")[0]
            return host in ("127.0.0.1", "localhost")

        def do_GET(self) -> None:
            if not self._local():
                return self._send(403, b"forbidden", "text/plain")
            u = urlparse(self.path)
            if u.path == "/":
                return self._send(200, PAGE.encode(), "text/html; charset=utf-8")
            if u.path == "/api/state":
                since = float(parse_qs(u.query).get("since", ["-1"])[0])
                return self._send(200, json.dumps(status.snapshot(since)).encode(), "application/json")
            self._send(404, b"not found", "text/plain")

        def do_POST(self) -> None:
            if not self._local() or "application/json" not in (self.headers.get("Content-Type") or ""):
                return self._send(403, b"forbidden", "text/plain")
            try:
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
            except ValueError:
                return self._send(400, b"bad json", "text/plain")
            if self.path == "/api/rc":
                tx = getattr(car, "transmitter", None)
                if tx is not None:
                    try:
                        tx.set(float(body.get("steer", 0)), float(body.get("throttle", 0)), bool(body.get("hold")))
                    except (TypeError, ValueError):
                        tx.release()
                return self._send(200, json.dumps(drive_state(car)).encode(), "application/json")
            if self.path == "/api/carmode":
                mode = body.get("mode")
                if car is None or not hasattr(car, "link") or mode not in ("manual", "auto"):
                    return self._send(400, b"no car, or mode is not manual / auto", "text/plain")
                tx = getattr(car, "transmitter", None)
                if tx is not None:
                    tx.release()
                try:
                    car.link.mode(mode)
                except Exception as e:                      # noqa: BLE001 - reported to the page
                    return self._send(502, str(e).encode(), "text/plain")
                return self._send(200, json.dumps(drive_state(car)).encode(), "application/json")
            action = body.get("action")
            if action not in ACTIONS:
                return self._send(400, b"unknown action", "text/plain")
            if action == "stop":
                status.set(stop_requested=True)
            else:
                status.controls.put((action, body.get("value", True)))
            self._send(200, b'{"ok": true}', "application/json")

    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True, name="live-dashboard").start()
    return server


PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>DriftSim Live</title>
<style>
:root{--bg:#f6f7f9;--card:#fff;--fg:#1d2330;--mut:#667085;--line:#e3e6eb;--a:#2563eb;--b:#d9480f;--c:#0f9f6e;--d:#7c3aed;--warn:#b42318}
@media (prefers-color-scheme:dark){:root{--bg:#0f1218;--card:#171b23;--fg:#e6e9ef;--mut:#98a2b3;--line:#2a303c;--a:#6ea8ff;--b:#ff8a4c;--c:#3ddc97;--d:#b794f6;--warn:#ff6b6b}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);font:14px/1.4 system-ui,-apple-system,Segoe UI,sans-serif}
header{display:flex;flex-wrap:wrap;align-items:center;gap:12px;padding:12px 16px;border-bottom:1px solid var(--line);background:var(--card)}
h1{font-size:16px;margin:0 12px 0 0}button{font:inherit;padding:6px 12px;border-radius:6px;border:1px solid var(--line);background:var(--bg);color:var(--fg);cursor:pointer}
button.on{background:var(--a);color:#fff;border-color:var(--a)}button.stop{border-color:var(--warn);color:var(--warn)}
main{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,420px),1fr));gap:12px;padding:12px 16px}
.card{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:12px;min-width:0}
.card h2{font-size:13px;margin:0 0 8px;color:var(--mut);font-weight:600;text-transform:uppercase;letter-spacing:.03em}
.stats{display:grid;grid-template-columns:repeat(auto-fit,minmax(110px,1fr));gap:8px}
.stat b{display:block;font-size:20px;font-variant-numeric:tabular-nums}.stat span{color:var(--mut);font-size:12px}
canvas{width:100%;height:170px;display:block}.legend{display:flex;gap:12px;flex-wrap:wrap;color:var(--mut);font-size:12px;margin-top:4px}
.legend i{display:inline-block;width:10px;height:3px;margin-right:4px;vertical-align:middle}
table{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums;font-size:12px}td,th{padding:3px 6px;border-bottom:1px solid var(--line);text-align:right}th{color:var(--mut);font-weight:600}
.scroll{max-height:240px;overflow:auto}#note{color:var(--b);flex-basis:100%}.phase{font-weight:600}
.drive{display:grid;grid-template-columns:150px minmax(0,1fr) minmax(0,1.2fr);gap:16px;align-items:start}.drive>*{min-width:0}
@media (max-width:800px){.drive{grid-template-columns:minmax(0,1fr)}}
.dm{height:130px;border-radius:10px;display:flex;flex-direction:column;align-items:center;justify-content:center;font-weight:700;
 letter-spacing:.05em;background:var(--bg);border:2px solid var(--line);color:var(--mut);text-align:center}
.dm.held{background:var(--c);border-color:var(--c);color:#fff}.dm.over{background:var(--b);border-color:var(--b);color:#fff}
.dcol>div{margin-bottom:8px}.bars{display:grid;grid-template-columns:90px 1fr 48px;gap:8px;align-items:center;font-variant-numeric:tabular-nums}
.bars input{width:100%;min-width:0;margin:0}.bar{position:relative;height:10px;background:var(--bg);border:1px solid var(--line);border-radius:5px;overflow:hidden}
.bar i{position:absolute;top:0;bottom:0;background:var(--a)}.bar:after{content:"";position:absolute;left:50%;top:0;bottom:0;width:1px;background:var(--mut)}
.mut{color:var(--mut)}kbd{border:1px solid var(--line);border-radius:4px;padding:0 4px;font:12px ui-monospace,monospace;background:var(--bg)}
button.cur{background:var(--a);color:#fff;border-color:var(--a)}
</style></head><body>
<header><h1>DriftSim Live</h1>
<button id="pause">Pause learning</button><button id="evaluate">Drive without exploration</button>
<button id="revert">Revert to best</button><button id="stop" class="stop">Stop</button><span id="note"></span></header>
<main>
<section class="card" id="drive" style="grid-column:1/-1;display:none"><h2>Drive (the laptop is the transmitter)</h2>
<div class="drive">
 <div id="dm" class="dm">DEAD-MAN<br><small>hold Space</small></div>
 <div class="dcol">
  <div><button id="m_manual">Manual driving</button> <button id="m_auto">Auto drift</button>
   <button id="estop" class="stop">Stop (Esc)</button></div>
  <div class="bars"><span>steer</span><div class="bar"><i id="b_st"></i></div><span id="v_st"></span></div>
  <div class="bars"><span>throttle</span><div class="bar"><i id="b_th"></i></div><span id="v_th"></span></div>
  <div class="bars"><span>max throttle</span><input id="tmax" type="range" min="0.05" max="0.5" step="0.05" value="0.25"><span id="v_tmax"></span></div>
  <div id="carline" class="mut"></div>
 </div>
 <div class="help mut"><b>Auto drift:</b> hold <kbd>Space</kbd>: the policy drives episodes while you hold it; let go and the car
 stops at once. While holding Space, steer (<kbd>A</kbd>/<kbd>D</kbd>) to take over: then <kbd>W</kbd>/<kbd>S</kbd> drive it, until you let go
 of Space. <b>Manual driving:</b> <kbd>W</kbd> <kbd>A</kbd> <kbd>S</kbd> <kbd>D</kbd> (or arrows) drive the car. <kbd>Esc</kbd>: stop.
 Gamepad: left stick steers, right trigger throttle, left trigger brakes, hold A or RB as the dead-man.
 Keep this window in front: if it loses focus or freezes, the car stops.</div>
</div></section>
<section class="card" style="grid-column:1/-1"><div class="stats" id="stats"></div></section>
<section class="card"><h2>Sideslip (deg)</h2><canvas id="c_beta"></canvas><div class="legend"><span><i style="background:var(--a)"></i>|sideslip|</span><span><i style="background:var(--mut)"></i>target</span></div></section>
<section class="card"><h2>Speed (m/s)</h2><canvas id="c_speed"></canvas><div class="legend"><span><i style="background:var(--c)"></i>speed</span><span><i style="background:var(--mut)"></i>target</span></div></section>
<section class="card"><h2>Commands</h2><canvas id="c_cmd"></canvas><div class="legend"><span><i style="background:var(--a)"></i>steer</span><span><i style="background:var(--b)"></i>throttle</span><span><i style="background:var(--warn)"></i>safety filter</span></div></section>
<section class="card"><h2>Grip estimate (friction coefficient)</h2><canvas id="c_grip"></canvas></section>
<section class="card"><h2>Episode return by policy version</h2><canvas id="c_ret"></canvas><div class="legend"><span><i style="background:var(--a)"></i>learning episode</span><span><i style="background:var(--c)"></i>no exploration</span><span><i style="background:var(--warn)"></i>spin</span></div></section>
<section class="card"><h2>Updates</h2><div class="scroll"><table id="upd"></table></div></section>
<section class="card" style="grid-column:1/-1"><h2>Episodes</h2><div class="scroll"><table id="eps"></table></div></section>
</main>
<script>
const W=10; let steps=[], last=-1, state={}, episodes=[], updates=[];
const css=n=>getComputedStyle(document.documentElement).getPropertyValue(n).trim();
function chart(id, series, lo, hi){
  const cv=document.getElementById(id), r=devicePixelRatio||1, w=cv.clientWidth, h=cv.clientHeight;
  cv.width=w*r; cv.height=h*r; const g=cv.getContext('2d'); g.scale(r,r); g.clearRect(0,0,w,h);
  const t1=steps.length?steps[steps.length-1].t:0, t0=t1-W, X=t=>36+(w-40)*(t-t0)/W, Y=v=>h-14-(h-22)*(v-lo)/(hi-lo);
  g.strokeStyle=css('--line'); g.fillStyle=css('--mut'); g.font='11px system-ui'; g.lineWidth=1;
  for(let k=0;k<=4;k++){const v=lo+(hi-lo)*k/4,y=Y(v); g.beginPath(); g.moveTo(36,y); g.lineTo(w,y); g.stroke(); g.fillText(+v.toFixed(2),2,y+4);}
  for(const s of series){g.strokeStyle=css(s.c); g.lineWidth=s.w||1.6; g.setLineDash(s.dash||[]); g.beginPath(); let pen=false;
    for(const p of steps){const v=s.f(p); if(v==null||p.t<t0){pen=false;continue;} const x=X(p.t),y=Y(Math.max(lo,Math.min(hi,v))); pen?g.lineTo(x,y):g.moveTo(x,y); pen=true;}
    g.stroke(); g.setLineDash([]);}
}
function retChart(){
  const cv=document.getElementById('c_ret'), r=devicePixelRatio||1, w=cv.clientWidth, h=cv.clientHeight;
  cv.width=w*r; cv.height=h*r; const g=cv.getContext('2d'); g.scale(r,r); g.clearRect(0,0,w,h);
  if(!episodes.length) return; const rs=episodes.map(e=>e.ret); let lo=Math.min(...rs,0), hi=Math.max(...rs,1); const n=episodes.length;
  const X=i=>36+(w-44)*(n>1?i/(n-1):.5), Y=v=>h-14-(h-22)*(v-lo)/(hi-lo);
  g.strokeStyle=css('--line'); g.fillStyle=css('--mut'); g.font='11px system-ui';
  for(let k=0;k<=4;k++){const v=lo+(hi-lo)*k/4,y=Y(v); g.beginPath(); g.moveTo(36,y); g.lineTo(w,y); g.stroke(); g.fillText(Math.round(v),2,y+4);}
  let pv=null; episodes.forEach((e,i)=>{ if(e.version!==pv){g.strokeStyle=css('--line'); g.beginPath(); g.moveTo(X(i),8); g.lineTo(X(i),h-14); g.stroke(); g.fillStyle=css('--mut'); g.fillText('v'+e.version,X(i)+2,10); pv=e.version;}
    g.fillStyle=css(e.spun?'--warn':e.eval?'--c':'--a'); g.beginPath(); g.arc(X(i),Y(e.ret),3,0,7); g.fill();});
}
function stat(label,val){return `<div class="stat"><b>${val??'-'}</b><span>${label}</span></div>`}
function render(){
  const p=steps[steps.length-1]||{}, s=state;
  document.getElementById('stats').innerHTML=[
    stat('phase',`<span class="phase">${s.phase||'-'}</span>`), stat('armed (trigger)',p.armed?'yes':'no'), stat('policy version',s.version),
    stat('best version',s.best_version!=null?`v${s.best_version} (${s.best_return})`:'-'), stat('episode',s.episode), stat('episodes / updates',`${episodes.length} / ${updates.length}`),
    stat('target',s.target_beta_deg!=null?`${s.target_beta_deg}° ${s.target_speed} m/s`:'-'), stat('sideslip',p.beta_deg!=null?Math.abs(p.beta_deg).toFixed(1)+'°':'-'),
    stat('speed',p.speed!=null?p.speed.toFixed(2)+' m/s':'-'), stat('grip est.',p.grip_est), stat('link rtt',p.car_rtt_ms!=null?p.car_rtt_ms.toFixed(1)+' ms':'-'),
    stat('learner',(s.learn===false?'off':s.learning_paused?'paused':(s.learner||'starting'))+(s.evaluate?', no exploration':''))].join('');
  const tb=s.target_beta_deg||30, ts=s.target_speed||1.5, run=q=>q.phase==='run';
  chart('c_beta',[{f:q=>q.beta_deg==null?null:Math.abs(q.beta_deg),c:'--a'},{f:q=>run(q)?tb:null,c:'--mut',dash:[4,3],w:1}],0,90);
  chart('c_speed',[{f:q=>q.speed,c:'--c'},{f:q=>run(q)?ts:null,c:'--mut',dash:[4,3],w:1}],0,3);
  chart('c_cmd',[{f:q=>q.steer,c:'--a'},{f:q=>q.throttle,c:'--b'},{f:q=>q.override,c:'--warn',w:1}],-1,1);
  chart('c_grip',[{f:q=>q.grip_est,c:'--d'},{f:q=>q.car_grip_true??null,c:'--mut',dash:[4,3],w:1}],0,0.8);
  retChart();
  document.getElementById('upd').innerHTML='<tr><th>#</th><th>version</th><th>kind</th><th>return</th><th>value loss</th><th>kl</th><th>s</th></tr>'+
    updates.slice().reverse().map(u=>`<tr><td>${u.update}</td><td>v${u.version}</td><td>${u.rollback?'rollback':u.critic_only?'critic only':'policy'}</td><td>${u.mean_return??''}</td><td>${u.value_loss??''}</td><td>${u.approx_kl??''}</td><td>${u.seconds??''}</td></tr>`).join('');
  document.getElementById('eps').innerHTML='<tr><th>#</th><th>version</th><th>return</th><th>sideslip</th><th>target</th><th>speed</th><th>target</th><th>safety</th><th>grip</th><th>end</th></tr>'+
    episodes.slice().reverse().map(e=>`<tr><td>${e.index}</td><td>v${e.version}${e.eval?' (eval)':''}</td><td>${e.ret}</td><td>${e.beta_deg??''}±${e.beta_std_deg??''}</td><td>${e.target_beta_deg}</td><td>${e.speed??''}</td><td>${e.target_speed}</td><td>${(100*e.override_share).toFixed(0)}%</td><td>${e.grip??''}</td><td>${e.end}</td></tr>`).join('');
  document.getElementById('pause').classList.toggle('on',!!s.paused); document.getElementById('evaluate').classList.toggle('on',!!s.evaluate);
  if(s.note) document.getElementById('note').textContent=s.note;
}
async function poll(){
  try{const r=await fetch('/api/state?since='+last); const d=await r.json(); state=d.state; episodes=d.episodes; updates=d.updates;
    steps=steps.concat(d.steps); if(steps.length){last=steps[steps.length-1].t; const t0=last-W-1; steps=steps.filter(q=>q.t>t0);} render();}
  catch(e){document.getElementById('note').textContent='live run not reachable';}
  setTimeout(poll,250);
}
const post=(action,value)=>fetch('/api/control',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({action,value})});
document.getElementById('pause').onclick=()=>post('pause',!state.paused);
document.getElementById('evaluate').onclick=()=>post('evaluate',!state.evaluate);
document.getElementById('revert').onclick=()=>post('revert',true);
document.getElementById('stop').onclick=()=>{if(confirm('Stop the live run? The car goes to neutral.')) post('stop',true)};
addEventListener('resize',render); poll();
// ---- the Drive panel: the laptop as the transmitter (cars without a receiver)
const K={}, CODES={Space:1,KeyW:1,KeyA:1,KeyS:1,KeyD:1,ArrowUp:1,ArrowDown:1,ArrowLeft:1,ArrowRight:1};
let st=0, th=0, focused=document.hasFocus(), drv={}, lastT=performance.now();
addEventListener('keydown',e=>{ if(e.code==='Escape'){estop(); return;} if(CODES[e.code]){K[e.code]=1; e.preventDefault();} });
addEventListener('keyup',e=>{ if(CODES[e.code]){K[e.code]=0; e.preventDefault();} });
addEventListener('blur',()=>{focused=false; for(const k in K) K[k]=0; send(0,0,false);});
addEventListener('focus',()=>{focused=true;});
document.addEventListener('visibilitychange',()=>{ if(document.hidden){for(const k in K) K[k]=0; send(0,0,false);} });
const tmax=document.getElementById('tmax'); const showT=()=>document.getElementById('v_tmax').textContent=(+tmax.value).toFixed(2);
tmax.oninput=showT; showT();
function pad(){ for(const g of (navigator.getGamepads?navigator.getGamepads():[])) if(g&&g.connected) return g; return null; }
function bar(id,v){const b=document.getElementById(id); const x=Math.max(-1,Math.min(1,v)); b.style.left=(x<0?50+50*x:50)+'%'; b.style.width=(50*Math.abs(x))+'%';}
async function send(s,t,h){
  try{const r=await fetch('/api/rc',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({steer:s,throttle:t,hold:h})});
    if(r.ok){drv=await r.json(); showDrive();}}catch(e){drv={};}
}
async function carmode(m){ for(const k in K) K[k]=0;
  const r=await fetch('/api/carmode',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({mode:m})});
  if(r.ok){drv=await r.json(); showDrive();} else document.getElementById('note').textContent=await r.text(); }
function estop(){ for(const k in K) K[k]=0; st=th=0; send(0,0,false); carmode('manual'); }
document.getElementById('m_manual').onclick=()=>carmode('manual');
document.getElementById('m_auto').onclick=()=>carmode('auto');
document.getElementById('estop').onclick=estop;
function showDrive(){
  const card=document.getElementById('drive'); card.style.display=drv.car?'':'none'; if(!drv.car) return;
  const dm=document.getElementById('dm'), tx=drv.transmitter;
  if(drv.receiver){dm.className='dm'; dm.innerHTML='RECEIVER<br><small>on the car: use the transmitter</small>';}
  else{ dm.className='dm'+(drv.override?' over':drv.deadman?' held':''); dm.innerHTML=drv.override?'TAKEOVER<br><small>you drive: let go of Space to end</small>':
        drv.deadman?'DEAD-MAN HELD<br><small>let go to stop</small>':'DEAD-MAN<br><small>hold Space</small>'; }
  document.getElementById('m_manual').classList.toggle('cur',drv.mode==='manual');
  document.getElementById('m_auto').classList.toggle('cur',drv.mode==='auto');
  if(drv.throttle_max) tmax.max=drv.throttle_max;
  bar('b_st',drv.out_steer); bar('b_th',drv.out_throttle);
  document.getElementById('v_st').textContent=(+drv.out_steer).toFixed(2); document.getElementById('v_th').textContent=(+drv.out_throttle).toFixed(2);
  document.getElementById('carline').textContent=`car: ${drv.mode} - ${drv.reason}${drv.fresh?'':' (NO LINK)'} | ${drv.speed} m/s | rtt ${(+drv.rtt_ms).toFixed(1)} ms`+
    (drv.battery_v?` | ${drv.battery_v} V`:'')+(tx&&!focused?' | window not focused: input ignored':'');
}
function tick(){
  const now=performance.now(), dt=Math.min(0.1,(now-lastT)/1000); lastT=now;
  const g=pad(), tm=+tmax.value;
  let left=(K.KeyA||K.ArrowLeft?1:0)-(K.KeyD||K.ArrowRight?1:0), gas=K.KeyW||K.ArrowUp, brake=K.KeyS||K.ArrowDown, hold=!!K.Space;
  const tgt=left, rate=(tgt===0?8:5)*dt; st+=Math.max(-rate,Math.min(rate,tgt-st));
  let tt=gas?tm:brake?-Math.max(tm,0.3):0; th=tt>th?Math.min(tt,th+3*dt):tt;
  let s=st, t=th;
  if(g){ const ax=g.axes[0]||0, b=i=>g.buttons[i]||{value:0,pressed:false};
    if(Math.abs(ax)>0.08) s=-ax; const rt=b(7).value, lt=b(6).value; if(rt>0.05||lt>0.05) t=rt*tm-lt;
    hold=hold||b(0).pressed||b(5).pressed; }
  if(!focused){ s=0; t=0; hold=false; }
  if(drv.car&&!drv.receiver) send(s,t,hold); else if(!drv.car) send(0,0,false);
  setTimeout(tick, drv.car&&!drv.receiver?50:1000);
}
tick();
</script></body></html>
"""

__all__ = ["serve"]
