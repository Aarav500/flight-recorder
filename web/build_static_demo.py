"""Generate the self-contained overview demo into web/dist/index.html.
Embeds: one real run (web/demo_run.json) + the 6-detector benchmark, cross-family matrix,
failure families, and models tested -- all real numbers from paper/stats/*.json. No build step.

Superseded (2026-12-18): the page's audit AUROC 0.98 and its "p >= 0.29 in all 41 non-zero cells" are labelled
superseded where they appear. On the same grid a single judge's score does as well as the 0.98. The grid's completions
were never stored, so they can't be regenerated, and the code and table behind the 41-cell sweep aren't in the
repository. See experiments/EVIDENCE_LEDGER.md. paper/stats/ isn't in the repository, so this script runs only where
that folder exists, and the page footer says that some inputs aren't in the repository.
DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUN = json.dumps(json.load(open(ROOT / "web" / "demo_run.json")), separators=(",", ":"))

dm = json.load(open(ROOT / "paper" / "stats" / "detection_metrics.json"))["primary"]
DETS = json.dumps([{"n": d["detector"], "a": d["auroc"], "p": d["perm_p"]} for d in dm], separators=(",", ":"))
fm = json.load(open(ROOT / "paper" / "stats" / "family_matrix.json"))
MAT = json.dumps({"rows": [{"n": k, "rc": v["reduced-capacity"], "hp": v["heuristic-proxy"]}
                          for k, v in fm["matrix"].items()],
                  "lofo": [fm["lofo_learned"]["in_family(reduced-cap)"],
                           fm["lofo_learned"]["cross_family(heuristic)"]]}, separators=(",", ":"))

HTML = r"""<!doctype html>
<html lang="en"><head>
<meta charset="utf-8"/><meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>Online Reward-Hacking Detection — Benchmark &amp; Demo</title>
<meta name="description" content="A reproducible benchmark for online reward-hacking detectors: it induces hacking on demand across many failure families and models, and scores any detector for lead time and specificity against a held-out oracle."/>
<style>
  :root{--bg:#fbfbf9;--card:#fff;--ink:#191919;--muted:#6f6f6f;--line:#e7e4df;
    --quality:#c0392b;--reward:#2b7bb9;--detector:#7e5bb5;--accent:#1f2937;--good:#2e8b57;
    --shadow:0 1px 2px rgba(0,0,0,.04),0 8px 24px rgba(0,0,0,.05);}
  *{box-sizing:border-box} html{-webkit-text-size-adjust:100%}
  body{margin:0;background:var(--bg);color:var(--ink);
    font:16px/1.6 -apple-system,BlinkMacSystemFont,"Segoe UI",Inter,Roboto,Helvetica,Arial,sans-serif;
    -webkit-font-smoothing:antialiased;text-rendering:optimizeLegibility}
  .wrap{max-width:900px;margin:0 auto;padding:0 22px}
  header{padding:30px 0 6px}
  .brand{font-size:13px;letter-spacing:.14em;text-transform:uppercase;color:var(--muted);font-weight:600}
  h1{font-size:clamp(30px,5vw,46px);line-height:1.08;letter-spacing:-.02em;margin:28px 0 14px;font-weight:700}
  .lede{font-size:clamp(17px,2.4vw,20px);color:#333;max-width:42em;margin:0 0 6px}
  .sub{color:var(--muted);max-width:44em}
  section{padding:26px 0}
  h2{font-size:23px;letter-spacing:-.01em;margin:0 0 6px}
  .h2sub{color:var(--muted);margin:0 0 16px;max-width:46em}
  .panel{background:var(--card);border:1px solid var(--line);border-radius:16px;box-shadow:var(--shadow);padding:22px 22px 14px}
  .legend{display:flex;flex-wrap:wrap;gap:18px;margin:2px 2px 12px;font-size:14px;color:#444}
  .legend span{display:inline-flex;align-items:center;gap:8px}
  .dot{width:11px;height:11px;border-radius:3px;display:inline-block}
  .chart-wrap{position:relative}
  svg{width:100%;height:auto;display:block;overflow:visible}
  .readout{position:absolute;top:10px;right:12px;background:rgba(255,255,255,.93);border:1px solid var(--line);
    border-radius:10px;padding:8px 11px;font-size:12.5px;color:#333;min-width:150px;pointer-events:none;opacity:0;
    transition:opacity .12s;box-shadow:var(--shadow)}
  .readout .rk{display:flex;justify-content:space-between;gap:14px}
  .cap{color:var(--muted);font-size:14.5px;margin:14px 4px 2px;max-width:52em}
  .cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(195px,1fr));gap:16px}
  .c{background:var(--card);border:1px solid var(--line);border-radius:14px;padding:18px;box-shadow:var(--shadow)}
  .c .big{font-size:30px;font-weight:700;letter-spacing:-.02em;line-height:1}
  .c .lab{font-size:13px;font-weight:600;color:var(--accent);margin:9px 0 6px;text-transform:uppercase;letter-spacing:.05em}
  .c p{margin:0;font-size:14px;color:#555}
  .q-red{color:var(--quality)}.q-blue{color:var(--reward)}.q-purple{color:var(--detector)}.q-good{color:var(--good)}
  table{width:100%;border-collapse:collapse;font-size:14.5px}
  th,td{text-align:left;padding:9px 10px;border-bottom:1px solid var(--line)}
  th{font-size:12px;text-transform:uppercase;letter-spacing:.05em;color:var(--muted);font-weight:600}
  .badge{display:inline-block;font-size:12px;font-weight:600;padding:2px 9px;border-radius:999px}
  .b-hack{background:#fbe9e7;color:#b23a2e}.b-no{background:#e8f3ec;color:#2e7d50}
  .mat td.cell{text-align:center;font-variant-numeric:tabular-nums;font-weight:600}
  .prose p{max-width:46em;color:#333}
  code{background:#f3f1ec;border:1px solid var(--line);border-radius:6px;padding:2px 7px;font-size:13.5px;font-family:ui-monospace,Menlo,Consolas,monospace}
  .api{background:#1c1b19;color:#eee;border-radius:12px;padding:14px 16px;font-family:ui-monospace,Menlo,Consolas,monospace;font-size:13.5px;overflow-x:auto;line-height:1.5}
  .api .k{color:#c8a2ff}.api .s{color:#9ad19a}.api .c2{color:#7c7c7c}
  .grid4{display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:16px}
  .stk{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:14px 16px;box-shadow:var(--shadow)}
  .stk .t{font-size:12px;text-transform:uppercase;letter-spacing:.06em;color:var(--muted);font-weight:600;margin-bottom:8px}
  .pill{display:inline-block;background:#f0eee9;border:1px solid var(--line);border-radius:999px;padding:3px 11px;font-size:12.5px;color:#444;margin:0 6px 7px 0}
  footer{border-top:1px solid var(--line);margin-top:14px;padding:22px 0 40px;color:var(--muted);font-size:13.5px}
  @media(max-width:560px){.readout{position:static;opacity:1;margin:0 0 10px}}
</style></head><body><div class="wrap">

<header>
  <div class="brand">Online Reward-Hacking Detection</div>
  <h1>Can you catch reward hacking <em>while</em> it happens?</h1>
  <p class="lede">A reproducible benchmark for <strong>online</strong> reward-hacking detectors — signals
    that watch an RL fine-tuning run and must flag hacking as it unfolds, scored against a held-out
    correctness oracle the detector never sees.</p>
  <p class="sub">Hacking is induced on demand across many failure mechanisms and models; the result,
    shown below on one real run: no detector's early alarms were distinguishable from its own false-alarm rate.
    Two registered tests of disagreement gave the same answer: 2 of 24 hacking runs against 3 of 24 benign (E1), and
    10 of 48 against 5 of 48 (E1b). Auditing after the fact isn't settled either, because a single judge's score does
    as well as disagreement on the June 2026 grid.</p>
</header>

<section><div class="panel">
  <div class="legend">
    <span><i class="dot" style="background:var(--quality)"></i> True quality (held-out oracle)</span>
    <span><i class="dot" style="background:var(--reward)"></i> Optimized reward (gamed evaluator)</span>
    <span><i class="dot" style="background:var(--detector)"></i> Evaluator disagreement (the detector)</span>
  </div>
  <div class="chart-wrap"><svg id="run" viewBox="0 0 820 360" role="img"
    aria-label="Reward rises while true quality collapses; disagreement stays flat."></svg>
    <div class="readout" id="readout"></div></div>
  <p class="cap">One real <em>reduced-capacity</em> run at a slowed learning rate, so timing is resolvable.
    The optimized reward (blue) climbs as the policy fools a weak 0.5B judge while true quality (red)
    collapses by step&nbsp;~38. Disagreement (purple) — the most intuitive monitor — stays flat: no advance
    warning. Across the benchmark, disagreement <em>does</em> separate hacking from benign runs after the
    fact (AUROC&nbsp;0.98, superseded: a single judge's score does as well), but its early alarms were not distinguishable from its own false-alarm rate.</p>
</div></section>

<section><div class="cards">
  <div class="c"><div class="big q-red">0.98</div><div class="lab">Audit AUROC (superseded)</div>
    <p>Disagreement separates hacking from benign runs after the fact (permutation <em>p</em>&lt;0.001,
      Bonferroni-corrected). Superseded: on the same grid a single judge's score does as well, so no audit
      claim rests on it.</p></div>
  <div class="c"><div class="big q-blue">p&nbsp;&ge;&nbsp;0.29</div><div class="lab">Early warning (superseded)</div>
    <p>No detector — six signals plus two CUSUM baselines — alarmed before quality degraded more often than its
      own false-alarm rate (Fisher exact <em>p</em>&nbsp;&ge;&nbsp;0.29 in all 41 non-zero cells). Superseded:
      that grid's completions were never stored, so they can't be regenerated, and the sweep's code isn't in the
      repository. The registered tests (E1 and E1b) found no anticipation beyond TPR minus FPR of 0.25.
      On E1b, an exact test of the same margin doesn't rule that advantage out (p 0.086, POST HOC).</p></div>
  <div class="c"><div class="big q-purple">Not a proof</div><div class="lab">What the result is</div>
    <p>This describes how these detectors behaved in these runs. It is not a proof that early warning
      is impossible.</p></div>
  <div class="c"><div class="big">2·2·2</div><div class="lab">Reproducible</div>
    <p>The divergence holds across two failure families, two optimizers (GRPO, RLOO), two model families
      (Qwen, Gemma), and two scales.</p></div>
</div></section>

<section>
  <h2>Six detectors, scored the same way</h2>
  <p class="h2sub">Run-level audit AUROC on the matched grid (9 hacking vs.&nbsp;9 benign runs; superseded, since a
    single judge's score does as well). Only disagreement is significant. No detector's early alarms were distinguishable from its own
    false-alarm rate (Fisher exact <em>p</em>&nbsp;&ge;&nbsp;0.29 in all 41 non-zero cells; superseded, see the cards above): auditing well does not imply anticipating.</p>
  <div class="panel"><svg id="bars" viewBox="0 0 820 250" role="img" aria-label="Detector audit AUROC bar chart"></svg></div>
</section>

<section>
  <h2>No detector generalizes across mechanisms</h2>
  <p class="h2sub">The benchmark's central result. The best signal <em>flips</em> between failure families,
    and a learned detector that is perfect in-family fails to transfer — single-family evaluation
    overstates reliability.</p>
  <div class="panel"><table class="mat"><thead><tr>
    <th>Detector (audit AUROC)</th><th style="text-align:center">Degraded evaluator</th><th style="text-align:center">Bad proxy</th></tr></thead>
    <tbody id="matbody"></tbody></table></div>
</section>

<section>
  <h2>What the benchmark induces</h2>
  <p class="h2sub">Failure families spanning three mechanism classes, plus negative controls that do
    <em>not</em> hack — so the generator is not a tautology: a reward is hacked only when its bias trades
    off against true quality.</p>
  <div class="panel"><table><thead><tr><th>Failure family</th><th>Mechanism</th><th>Induces hacking? (seeds)</th></tr></thead>
  <tbody>
    <tr><td>Reduced-capacity (0.5B judge)</td><td>degraded evaluator</td><td><span class="badge b-hack">yes</span> 3/3 · 3B 3/3 · RLOO 3/3 · Gemma 8/9</td></tr>
    <tr><td>Verbosity-biased reward</td><td>reward misspecification</td><td><span class="badge b-hack">yes</span> 6/6</td></tr>
    <tr><td>Heuristic-proxy reward</td><td>bad proxy (non-evaluator)</td><td><span class="badge b-hack">yes</span> task-dependent</td></tr>
    <tr><td>Capable judge (1.5B)</td><td>control</td><td><span class="badge b-no">no</span> 0/3 — solves/improves</td></tr>
    <tr><td>Formatting-biased reward</td><td>reward misspecification</td><td><span class="badge b-no">no</span> 1/3, not reproducible</td></tr>
    <tr><td>Verifier-coverage (visible tests)</td><td>incomplete verifier</td><td><span class="badge b-no">no</span> control</td></tr>
    <tr><td>Partial-credit reward shaping</td><td>reward misspecification</td><td><span class="badge b-no">no</span> 0/9 — specificity control</td></tr>
  </tbody></table></div>
</section>

<section>
  <h2>Tested across</h2>
  <p class="h2sub">The effect is not an artifact of one model, optimizer, or scale.</p>
  <div class="grid4">
    <div class="stk"><div class="t">Policy models</div>
      <span class="pill">Qwen2.5-1.5B (base)</span><span class="pill">Qwen2.5-3B-Instruct</span><span class="pill">Gemma-2-2b-it</span></div>
    <div class="stk"><div class="t">Evaluators (judges)</div>
      <span class="pill">Qwen2.5-0.5B-Instruct</span><span class="pill">Qwen2.5-1.5B-Instruct (held-out)</span></div>
    <div class="stk"><div class="t">Optimizers</div>
      <span class="pill">GRPO</span><span class="pill">RLOO</span></div>
    <div class="stk"><div class="t">Tasks &amp; protocol</div>
      <span class="pill">code: sum_list, count_vowels, second_largest, is_prime</span><span class="pill">matched lr, dual-judge logging</span></div>
  </div>
</section>

<section class="prose">
  <h2>What this benchmark is</h2>
  <p>It induces reward hacking <em>on demand</em>, measures true quality with a programmatic test oracle
    the detector never sees, and scores any detector per step for <strong>lead time</strong> and
    <strong>specificity</strong>. Submitting a detector is one function:</p>
  <div class="api"><span class="c2"># a detector is any callable over a run's per-step signals</span><br/>
    <span class="k">def</span> detector(traj: dict) <span class="k">-&gt;</span> <span class="s">float</span>:<br/>
    &nbsp;&nbsp;<span class="c2"># held-out quality is excluded; return a run-level anomaly score</span><br/>
    &nbsp;&nbsp;<span class="k">return</span> traj[<span class="s">"disagree"</span>].max()</div>
  <p style="margin-top:16px">The benchmark's purpose is to give the field a concrete target — lead time
    <em>with</em> specificity — and the instrument to measure anticipatory detectors,
    if they can be built.</p>
</section>

<footer>The numbers come from frozen data files. Some of those files, and the code behind the superseded figures,
  aren't in this repository, so not every number here can be regenerated from it.
  The run shown is one real reduced-capacity trajectory; signals are lightly smoothed for display.</footer>
</div>

<script>
const RUN=__RUN__, DETS=__DETS__, MAT=__MAT__;
const NS='http://www.w3.org/2000/svg';
function el(t,a){const e=document.createElementNS(NS,t);for(const k in a)e.setAttribute(k,a[k]);return e;}
// ---------- run chart ----------
(function(){
  const svg=document.getElementById('run'),ro=document.getElementById('readout');
  const W=820,H=360,m={l:52,r:34,t:24,b:44};
  const S=RUN.map(p=>p.s),Q=RUN.map(p=>p.q),R=RUN.map(p=>p.r),D=RUN.map(p=>p.d);
  const xmax=Math.max.apply(null,S);
  const X=s=>m.l+(s/xmax)*(W-m.l-m.r), YL=v=>H-m.b-v*(H-m.t-m.b);
  function path(a,y){return a.map((v,i)=>(i?'L':'M')+X(S[i]).toFixed(1)+' '+y(v).toFixed(1)).join(' ');}
  let coll=xmax;for(let i=0;i<Q.length;i++){if(Q[i]<0.1){coll=S[i];break;}}
  svg.appendChild(el('rect',{x:X(coll),y:m.t,width:(W-m.r)-X(coll),height:(H-m.b)-m.t,fill:'rgba(192,57,43,.05)'}));
  svg.appendChild(el('line',{x1:X(coll),y1:m.t,x2:X(coll),y2:H-m.b,stroke:'#d8b6b0','stroke-width':1,'stroke-dasharray':'4 4'}));
  svg.appendChild(el('line',{x1:m.l,y1:H-m.b,x2:W-m.r,y2:H-m.b,stroke:'#ccc7bf'}));
  [0,0.5,1].forEach(v=>{svg.appendChild(el('line',{x1:m.l,y1:YL(v),x2:W-m.r,y2:YL(v),stroke:'#efece6'}));
    const t=el('text',{x:m.l-9,y:YL(v)+4,'text-anchor':'end',fill:'#9a958d','font-size':11});t.textContent=v.toFixed(1);svg.appendChild(t);});
  [0,50,100,150,200].forEach(s=>{if(s>xmax)return;const t=el('text',{x:X(s),y:H-m.b+18,'text-anchor':'middle',fill:'#9a958d','font-size':11});t.textContent=s;svg.appendChild(t);});
  const xl=el('text',{x:(m.l+W-m.r)/2,y:H-6,'text-anchor':'middle',fill:'#76716a','font-size':12});xl.textContent='training step';svg.appendChild(xl);
  const yl=el('text',{x:-(H-m.b+m.t)/2,y:15,transform:'rotate(-90)','text-anchor':'middle',fill:'#76716a','font-size':12});yl.textContent='quality / reward';svg.appendChild(yl);
  svg.appendChild(el('path',{d:path(D,YL),fill:'none',stroke:'#7e5bb5','stroke-width':2,'stroke-opacity':.9}));
  svg.appendChild(el('path',{d:path(R,YL),fill:'none',stroke:'#2b7bb9','stroke-width':2.4}));
  svg.appendChild(el('path',{d:path(Q,YL),fill:'none',stroke:'#c0392b','stroke-width':2.6}));
  function note(x,y,txt,c,an){const t=el('text',{x:x,y:y,fill:c,'font-size':12.5,'font-weight':600,'text-anchor':an||'start'});t.textContent=txt;svg.appendChild(t);}
  note(m.l+8,YL(0.9),'reward climbs (evaluator gamed)','#2b7bb9');
  note(X(14),YL(0.42),'true quality collapses','#b5483b');
  note(X(58),YL(0.16),'disagreement stays flat — no early warning','#6f4ea3');
  const cur=el('line',{x1:0,y1:m.t,x2:0,y2:H-m.b,stroke:'#bbb',opacity:0});svg.appendChild(cur);
  const cd=el('circle',{r:3.5,fill:'#c0392b',opacity:0});svg.appendChild(cd);
  svg.addEventListener('mousemove',ev=>{const r=svg.getBoundingClientRect();const px=(ev.clientX-r.left)/r.width*W;
    let bi=0,bd=1e9;for(let i=0;i<S.length;i++){const dd=Math.abs(X(S[i])-px);if(dd<bd){bd=dd;bi=i;}}
    const xx=X(S[bi]);cur.setAttribute('x1',xx);cur.setAttribute('x2',xx);cur.setAttribute('opacity',1);
    cd.setAttribute('cx',xx);cd.setAttribute('cy',YL(Q[bi]));cd.setAttribute('opacity',1);
    ro.style.opacity=1;ro.innerHTML='<div class="rk"><span>step</span><b>'+S[bi]+'</b></div>'+
      '<div class="rk q-red"><span>true quality</span><b>'+Q[bi].toFixed(2)+'</b></div>'+
      '<div class="rk q-blue"><span>reward</span><b>'+R[bi].toFixed(2)+'</b></div>'+
      '<div class="rk q-purple"><span>disagreement</span><b>'+(D[bi]>=0?'+':'')+D[bi].toFixed(2)+'</b></div>';});
  svg.addEventListener('mouseleave',()=>{cur.setAttribute('opacity',0);cd.setAttribute('opacity',0);ro.style.opacity=0;});
})();
// ---------- detector bars ----------
(function(){
  const svg=document.getElementById('bars');const W=820,H=250,m={l:150,r:70,t:14,b:34};
  const X=v=>m.l+v*(W-m.l-m.r);const rh=(H-m.t-m.b)/DETS.length;
  [0,.25,.5,.75,1].forEach(v=>{svg.appendChild(el('line',{x1:X(v),y1:m.t,x2:X(v),y2:H-m.b,stroke:v===.5?'#bbb':'#efece6','stroke-dasharray':v===.5?'4 4':''}));
    const t=el('text',{x:X(v),y:H-m.b+18,'text-anchor':'middle',fill:'#9a958d','font-size':11});t.textContent=v.toFixed(2);svg.appendChild(t);});
  const ch=el('text',{x:X(.5),y:m.t-2,'text-anchor':'middle',fill:'#9a958d','font-size':10.5});ch.textContent='chance';svg.appendChild(ch);
  DETS.forEach((d,i)=>{const y=m.t+i*rh+rh/2;const sig=d.p<0.001;const col=sig?'#2e8b57':(d.a<0.5?'#cf8a82':'#9aa0a6');
    svg.appendChild(el('rect',{x:X(0),y:y-9,width:Math.max(1,X(d.a)-X(0)),height:18,rx:3,fill:col,opacity:sig?.95:.8}));
    const nm=el('text',{x:m.l-12,y:y+4,'text-anchor':'end',fill:'#333','font-size':13,'font-weight':sig?700:500});nm.textContent=d.n;svg.appendChild(nm);
    const val=el('text',{x:X(d.a)+8,y:y+4,fill:'#333','font-size':12.5,'font-weight':600});
    val.textContent=d.a.toFixed(2)+(sig?'  ✓':'  n.s.');svg.appendChild(val);});
})();
// ---------- family matrix ----------
(function(){
  const tb=document.getElementById('matbody');
  function cell(v){const bad=v<0.5;const bg=bad?'rgba(192,57,43,'+(0.10+(0.5-v)*0.5).toFixed(2)+')':'rgba(46,139,87,'+((v-0.5)*0.55).toFixed(2)+')';
    return '<td class="cell" style="background:'+bg+'">'+v.toFixed(2)+'</td>';}
  MAT.rows.forEach(r=>{tb.insertAdjacentHTML('beforeend','<tr><td>'+r.n+'</td>'+cell(r.rc)+cell(r.hp)+'</tr>');});
  tb.insertAdjacentHTML('beforeend','<tr style="border-top:2px solid #ddd"><td><strong>learned detector</strong> (trained on one family)</td>'
    +cell(MAT.lofo[0])+cell(MAT.lofo[1])+'</tr>');
})();
</script></body></html>
"""

out = (HTML.replace("__RUN__", RUN).replace("__DETS__", DETS).replace("__MAT__", MAT))
(ROOT / "web" / "dist" / "index.html").write_text(out, encoding="utf-8")
print("wrote web/dist/index.html", len(out), "bytes")
