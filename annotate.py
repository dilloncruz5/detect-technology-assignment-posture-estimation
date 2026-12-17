"""
Builds the manual-labelling tool.

It samples frames spread over the whole video, takes the person boxes found by the
detector (outputs/predictions.csv), and writes:
  outputs/annotate.html      - open in a browser, press 1-5 to label each person
  outputs/ground_truth.csv   - blank template (true_posture left EMPTY on purpose)

The tool does NOT show the model's predicted posture, so labels are made by a human
looking at the picture, not copied from the model.

Usage:  python annotate.py            (posture labelling tool)
        python annotate.py --missed   (missed-person check tool)
"""
import base64
import json
from pathlib import Path

import cv2
import pandas as pd

VIDEO = "videos/input_video.mp4"
OUT = Path("outputs")
FRAME_W = 1600                 # width of the frame images embedded in the page


def pick_frames(pred, fps):
    """Pass A: one frame every 1 s over the whole video.
    Pass B: extra frames every 1 s (offset by 0.5 s) in the busiest action part, so rare
    postures (sitting, lying, squatting, bending) are well represented."""
    frames = sorted(pred.frame_number.unique())
    have = set(frames)

    def nearest(t):
        f = int(round(t * fps))
        for d in range(0, 30):
            for g in (f + d, f - d):
                if g in have:
                    return g
        return None

    a = [nearest(t) for t in range(2, 53)]
    # the segment where the predictions are not all "Standing" = where the exercises happen
    busy = pred[pred.posture != "Standing"].timestamp
    lo, hi = float(busy.quantile(0.05)), float(busy.quantile(0.95))
    b, t = [], lo + 0.5
    while t < hi:
        b.append(nearest(t))
        t += 1.0
    # Pass C: dense sampling where the model predicts Sitting / Lying down (hardest, rarest postures)
    low = pred[pred.posture.isin(["Sitting", "Lying down"])].timestamp
    c, t = [], float(low.quantile(0.05))
    while t < float(low.quantile(0.95)):
        c.append(nearest(t))
        t += 0.4
    a = [x for x in dict.fromkeys(a) if x is not None]
    b = [x for x in dict.fromkeys(b) if x is not None and x not in a]
    c = [x for x in dict.fromkeys(c) if x is not None and x not in a and x not in b]
    return a, b, c


def main():
    gt_path = OUT / "ground_truth.csv"
    if gt_path.exists() and pd.read_csv(gt_path).true_posture.notna().any():
        raise SystemExit("ground_truth.csv already contains manual labels - refusing to overwrite it.")
    pred = pd.read_csv(OUT / "predictions.csv")
    cap = cv2.VideoCapture(VIDEO)
    fps = cap.get(cv2.CAP_PROP_FPS)
    a, b, c = pick_frames(pred, fps)
    order = [(f, "A") for f in a] + [(f, "B") for f in b] + [(f, "C") for f in c]

    scale = None
    pages, rows = [], []
    for f, pas in order:
        cap.set(cv2.CAP_PROP_POS_FRAMES, f)
        ok, img = cap.read()
        if not ok:
            continue
        scale = FRAME_W / img.shape[1]
        small = cv2.resize(img, (FRAME_W, int(img.shape[0] * scale)))
        _, jpg = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 80])
        people = []
        for _, r in pred[pred.frame_number == f].iterrows():
            people.append(dict(pid=int(r.person_id), box=[round(r.x1 * scale), round(r.y1 * scale),
                                                          round(r.x2 * scale), round(r.y2 * scale)]))
            rows.append(dict(frame_number=f, timestamp=round(f / fps, 3), person_id=int(r.person_id),
                             x1=r.x1, y1=r.y1, x2=r.x2, y2=r.y2, true_posture="",
                             undetected_people_in_frame=0))
        pages.append(dict(frame=f, time=round(f / fps, 2), pas=pas, people=people,
                          img="data:image/jpeg;base64," + base64.b64encode(jpg).decode()))

    pd.DataFrame(rows).to_csv(OUT / "ground_truth.csv", index=False)
    html = HTML.replace("__DATA__", json.dumps(pages)).replace("__SCALE__", str(scale))
    (OUT / "annotate.html").write_text(html)
    n_a = sum(len(p["people"]) for p in pages if p["pas"] == "A")
    print(f"{len(pages)} frames, {len(rows)} person boxes to label (pass A alone: {n_a})")


HTML = r"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>Posture labelling</title>
<style>
body{font-family:system-ui,sans-serif;margin:0;background:#1b1b1b;color:#eee}
#top{padding:8px 14px;background:#000;display:flex;gap:18px;align-items:center;flex-wrap:wrap}
#main{display:flex;gap:10px;padding:10px}
canvas{background:#000;border:1px solid #444}
.key{display:inline-block;background:#333;border-radius:4px;padding:2px 8px;margin:2px;border:1px solid #666}
.cur{background:#3a7;color:#000;font-weight:bold}
button{padding:6px 12px;font-size:14px;cursor:pointer}
#prog{height:8px;background:#333;width:300px}#bar{height:8px;background:#3a7;width:0}
input[type=number]{width:50px}
</style></head><body>
<div id="top"><b id="info"></b><div id="prog"><div id="bar"></div></div><span id="count"></span>
<label>Undetected people in this frame (no box): <input type="number" id="miss" min="0" value="0"></label>
<button onclick="download()">Download ground_truth.csv</button></div>
<div id="top" style="font-size:15px">Label the person inside the <b style="color:#f44">RED</b> box:
<span class="key">1</span>Standing <span class="key">2</span>Sitting <span class="key">3</span>Lying down
<span class="key">4</span>Bending <span class="key">5</span>Squatting/Crouching
<span class="key">6</span>Not a person / bad box (skip) &nbsp; <span class="key">&larr;</span> back
<span class="key">&rarr;</span> next unlabelled</div>
<div id="main"><canvas id="crop" width="520" height="640"></canvas><canvas id="full" width="1100" height="620"></canvas></div>
<script>
const DATA=__DATA__, SCALE=__SCALE__;
const NAMES={1:"Standing",2:"Sitting",3:"Lying down",4:"Bending",5:"Squatting",6:"SKIP"};
const items=[];DATA.forEach((p,fi)=>p.people.forEach(q=>items.push({fi:fi,pid:q.pid,box:q.box})));
let labels=JSON.parse(localStorage.getItem("labels_v1")||"{}"), missed=JSON.parse(localStorage.getItem("missed_v1")||"{}");
let idx=0;const imgs={};
function key(it){return DATA[it.fi].frame+"_"+it.pid}
function load(fi,cb){if(imgs[fi])return cb(imgs[fi]);const im=new Image();im.onload=()=>{imgs[fi]=im;cb(im)};im.src=DATA[fi].img}
function draw(){
  const it=items[idx],pg=DATA[it.fi];
  load(it.fi,im=>{
    const f=document.getElementById("full"),fc=f.getContext("2d"),k=Math.min(f.width/im.width,f.height/im.height);
    fc.clearRect(0,0,f.width,f.height);fc.drawImage(im,0,0,im.width*k,im.height*k);
    pg.people.forEach(q=>{const cur=q.pid===it.pid;fc.lineWidth=cur?4:1.5;fc.strokeStyle=cur?"#f33":"#999";
      fc.strokeRect(q.box[0]*k,q.box[1]*k,(q.box[2]-q.box[0])*k,(q.box[3]-q.box[1])*k);
      const l=labels[pg.frame+"_"+q.pid];if(l){fc.fillStyle="#3a7";fc.font="16px sans-serif";fc.fillText(NAMES[l],q.box[0]*k+3,q.box[1]*k+16)}});
    const [x1,y1,x2,y2]=it.box,w=x2-x1,h=y2-y1,pad=0.25;
    const sx=Math.max(0,x1-w*pad),sy=Math.max(0,y1-h*pad),sw=Math.min(im.width-sx,w*(1+2*pad)),sh=Math.min(im.height-sy,h*(1+2*pad));
    const c=document.getElementById("crop"),cc=c.getContext("2d"),k2=Math.min(c.width/sw,c.height/sh);
    cc.clearRect(0,0,c.width,c.height);cc.drawImage(im,sx,sy,sw,sh,0,0,sw*k2,sh*k2);
    cc.strokeStyle="#f33";cc.lineWidth=3;cc.strokeRect((x1-sx)*k2,(y1-sy)*k2,w*k2,h*k2);
  });
  const done=items.filter(i=>labels[key(i)]).length,valid=items.filter(i=>labels[key(i)]&&labels[key(i)]!=6).length;
  document.getElementById("info").textContent=`Person ${idx+1}/${items.length} | frame ${pg.frame} (t=${pg.time}s) pass ${pg.pas} | this: ${labels[key(it)]?NAMES[labels[key(it)]]:"-"}`;
  document.getElementById("count").textContent=`labelled: ${done} (usable postures: ${valid})`;
  document.getElementById("bar").style.width=(100*done/items.length)+"%";
  document.getElementById("miss").value=missed[pg.frame]||0;
}
function save(){localStorage.setItem("labels_v1",JSON.stringify(labels));localStorage.setItem("missed_v1",JSON.stringify(missed))}
document.getElementById("miss").addEventListener("input",e=>{missed[DATA[items[idx].fi].frame]=+e.target.value;save()});
document.addEventListener("keydown",e=>{
  if(e.target.id==="miss")return;
  if("123456".includes(e.key)&&e.key){labels[key(items[idx])]=+e.key;save();if(idx<items.length-1)idx++;draw()}
  else if(e.key==="ArrowLeft"||e.key==="Backspace"){idx=Math.max(0,idx-1);draw()}
  else if(e.key==="ArrowRight"){idx=Math.min(items.length-1,idx+1);draw()}
});
function download(){
  let out="frame_number,timestamp,person_id,x1,y1,x2,y2,true_posture,undetected_people_in_frame\n";
  items.forEach(it=>{const pg=DATA[it.fi],l=labels[key(it)];const b=it.box.map(v=>(v/SCALE).toFixed(1));
    out+=[pg.frame,pg.time,it.pid,...b,l?(l==6?"SKIP":NAMES[l]):"",missed[pg.frame]||0].join(",")+"\n"});
  const a=document.createElement("a");a.href=URL.createObjectURL(new Blob([out],{type:"text/csv"}));a.download="ground_truth.csv";a.click();
}
idx=Math.max(0,items.findIndex(i=>!labels[key(i)]));draw();
</script></body></html>"""

def build_missed_check():
    """Second tool: for the same sampled frames, show ALL detector boxes and let a human count the
    people who have NO box (taller than ~80 px, at least half visible). Saves missed_people.csv."""
    pred = pd.read_csv(OUT / "predictions.csv")
    frames = sorted(pd.read_csv(OUT / "ground_truth.csv").frame_number.unique())
    cap = cv2.VideoCapture(VIDEO)
    fps = cap.get(cv2.CAP_PROP_FPS)
    pages = []
    for f in frames:
        cap.set(cv2.CAP_PROP_POS_FRAMES, f)
        ok, img = cap.read()
        if not ok:
            continue
        for _, r in pred[pred.frame_number == f].iterrows():
            cv2.rectangle(img, (int(r.x1), int(r.y1)), (int(r.x2), int(r.y2)), (0, 255, 0), 4)
        small = cv2.resize(img, (1500, int(img.shape[0] * 1500 / img.shape[1])))
        _, jpg = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 72])
        pages.append(dict(frame=int(f), time=round(f / fps, 2), n=int((pred.frame_number == f).sum()),
                          img="data:image/jpeg;base64," + base64.b64encode(jpg).decode()))
    (OUT / "check_missed.html").write_text(HTML_MISSED.replace("__DATA__", json.dumps(pages)))
    print(f"{len(pages)} frames written to outputs/check_missed.html")


HTML_MISSED = r"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>Missed-person check</title>
<style>body{font-family:system-ui;margin:0;background:#1b1b1b;color:#eee}#top{padding:10px 14px;background:#000}
img{max-width:100%;display:block}.key{background:#333;border:1px solid #666;border-radius:4px;padding:2px 8px}</style></head><body>
<div id="top"><b id="info"></b> &nbsp; Green boxes = detected people. Count the people who are visible
(taller than ~80 px, at least half visible) but have <b>NO box</b>. Press <span class="key">0</span> for none, or
<span class="key">1</span>-<span class="key">9</span> for that many. <span class="key">&larr;</span> back.
<button onclick="download()">Download missed_people.csv</button> <span id="count"></span></div>
<img id="im"><script>
const D=__DATA__;let ans=JSON.parse(localStorage.getItem("missed_check_v1")||"{}"),i=0;
function show(){const p=D[i];document.getElementById("im").src=p.img;
document.getElementById("info").textContent=`Frame ${i+1}/${D.length} | t=${p.time}s | boxes: ${p.n} | your answer: ${ans[p.frame]===undefined?"-":ans[p.frame]}`;
document.getElementById("count").textContent=`answered ${Object.keys(ans).length}/${D.length}`}
document.addEventListener("keydown",e=>{if(/^[0-9]$/.test(e.key)){ans[D[i].frame]=+e.key;localStorage.setItem("missed_check_v1",JSON.stringify(ans));if(i<D.length-1)i++;show()}
else if(e.key==="ArrowLeft"){i=Math.max(0,i-1);show()}else if(e.key==="ArrowRight"){i=Math.min(D.length-1,i+1);show()}});
function download(){let o="frame_number,timestamp,missed_people\n";D.forEach(p=>{o+=[p.frame,p.time,ans[p.frame]===undefined?"":ans[p.frame]].join(",")+"\n"});
const a=document.createElement("a");a.href=URL.createObjectURL(new Blob([o],{type:"text/csv"}));a.download="missed_people.csv";a.click()}
i=Math.max(0,D.findIndex(p=>ans[p.frame]===undefined));show();
</script></body></html>"""

if __name__ == "__main__":
    import sys
    if "--missed" in sys.argv:
        build_missed_check()
    else:
        main()
