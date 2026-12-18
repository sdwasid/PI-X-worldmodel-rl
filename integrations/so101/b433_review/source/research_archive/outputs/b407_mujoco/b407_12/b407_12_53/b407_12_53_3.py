from pathlib import Path
from http.server import HTTPServer, BaseHTTPRequestHandler
from urllib.parse import urlparse
import json
import cv2

ROOT = Path.home() / "Projects/SO101-ACT-Residual-PPO"
OUT = ROOT / "outputs/b407_mujoco/b407_12/b407_12_53"
OUT.mkdir(parents=True, exist_ok=True)

FRONT = ROOT / (
    "outputs/b407_mujoco/b407_12/b407_12_41/"
    "B407_12_41_EP37_FRAME000_front.png"
)
WRIST = ROOT / (
    "outputs/b407_mujoco/b407_12/b407_12_41/"
    "B407_12_41_EP37_FRAME000_wrist.png"
)
RESULT = OUT / "B407_12_53_3_MULTIOBJECT_LABELS.json"

for p in (FRONT, WRIST):
    assert p.is_file(), f"IMAGE_MISSING:{p}"
    im = cv2.imread(str(p))
    assert im is not None and im.shape[:2] == (480, 640)

existing = {"front": {}, "wrist": {}}
if RESULT.exists():
    existing = json.loads(
        RESULT.read_text(encoding="utf-8")
    ).get("annotations", existing)

HTML = r"""
<!doctype html>
<html lang="zh">
<head>
<meta charset="utf-8">
<title>B407.12.53.3 多物体标注</title>
<style>
body{background:#151515;color:#eee;font-family:Arial;padding:20px}
button,select{padding:9px;margin:5px;font-size:16px}
.panel{margin:20px 0}
.stage{position:relative;width:640px;height:480px;border:2px solid #888}
.stage img{position:absolute;left:0;top:0;width:640px;height:480px}
.stage canvas{position:absolute;left:0;top:0;cursor:crosshair}
pre{background:#222;padding:10px}
</style>
</head>
<body>
<h2>B407.12.53.3｜Front / Wrist 多物体标注</h2>
<p>选择物体，在图片上拖动鼠标框选。无法确认对应关系的物体暂不标注。</p>

<select id="obj">
<option value="tissue">tissue 纸巾包</option>
<option value="bin1">bin1 塑料筐1</option>
<option value="bin2">bin2 塑料筐2</option>
<option value="gripper">gripper 夹爪</option>
</select>

<button onclick="markInvisible()">当前视角标记不可见</button>
<button onclick="clearBox()">清除当前标注</button>
<button onclick="save()">保存全部标注</button>

<div class="panel">
<h3>Front</h3>
<div class="stage">
<img src="/front.png" onload="console.log('FRONT_IMAGE_PASS')" onerror="alert('FRONT_IMAGE_FAIL')">
<canvas id="front" width="640" height="480"></canvas>
</div>
</div>

<div class="panel">
<h3>Wrist</h3>
<div class="stage">
<img src="/wrist.png" onload="console.log('WRIST_IMAGE_PASS')" onerror="alert('WRIST_IMAGE_FAIL')">
<canvas id="wrist" width="640" height="480"></canvas>
</div>
</div>

<pre id="status"></pre>

<script>
const ann=__EXISTING__;
const colors={tissue:"lime",bin1:"cyan",bin2:"yellow",gripper:"magenta"};
let active="front";

for(const cam of ["front","wrist"]){
  if(!ann[cam])ann[cam]={};
  const canvas=document.getElementById(cam);
  const ctx=canvas.getContext("2d");
  let start=null;

  function xy(e){
    const r=canvas.getBoundingClientRect();
    return [
      Math.round((e.clientX-r.left)*640/r.width),
      Math.round((e.clientY-r.top)*480/r.height)
    ];
  }

  canvas.addEventListener("mouseenter",()=>active=cam);
  canvas.addEventListener("mousedown",e=>{
    active=cam;
    start=xy(e);
  });

  canvas.addEventListener("mouseup",e=>{
    if(!start)return;
    const end=xy(e);
    const name=document.getElementById("obj").value;
    const b=[
      Math.max(0,Math.min(start[0],end[0])),
      Math.max(0,Math.min(start[1],end[1])),
      Math.min(639,Math.max(start[0],end[0])),
      Math.min(479,Math.max(start[1],end[1]))
    ];
    if(b[2]>b[0]&&b[3]>b[1]){
      ann[cam][name]={visible:true,bbox_xyxy:b};
    }
    start=null;
    draw();
  });

  canvas.redraw=()=>{
    ctx.clearRect(0,0,640,480);
    for(const [name,item] of Object.entries(ann[cam])){
      if(!item.visible||!item.bbox_xyxy)continue;
      const b=item.bbox_xyxy;
      ctx.strokeStyle=colors[name];
      ctx.lineWidth=3;
      ctx.strokeRect(b[0],b[1],b[2]-b[0],b[3]-b[1]);
      ctx.fillStyle=colors[name];
      ctx.font="18px Arial";
      ctx.fillText(name,b[0],Math.max(20,b[1]-5));
    }
  };
}

function draw(){
  for(const cam of ["front","wrist"]){
    document.getElementById(cam).redraw();
  }
  document.getElementById("status").textContent=
    JSON.stringify(ann,null,2);
}

function markInvisible(){
  const name=document.getElementById("obj").value;
  ann[active][name]={visible:false,bbox_xyxy:null};
  draw();
}

function clearBox(){
  const name=document.getElementById("obj").value;
  delete ann[active][name];
  draw();
}

async function save(){
  const r=await fetch("/save",{
    method:"POST",
    headers:{"Content-Type":"application/json"},
    body:JSON.stringify({annotations:ann})
  });
  const result=await r.json();
  alert(result.ok?"保存成功":"保存失败："+result.error);
}

draw();
</script>
</body>
</html>
"""

HTML = HTML.replace("__EXISTING__", json.dumps(existing))

class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        route = urlparse(self.path).path
        if route == "/front.png":
            body = FRONT.read_bytes()
            mime = "image/png"
        elif route == "/wrist.png":
            body = WRIST.read_bytes()
            mime = "image/png"
        elif route == "/":
            body = HTML.encode("utf-8")
            mime = "text/html; charset=utf-8"
        else:
            self.send_error(404)
            return

        self.send_response(200)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        if urlparse(self.path).path != "/save":
            self.send_error(404)
            return
        try:
            n = int(self.headers.get("Content-Length", "0"))
            assert 0 < n < 100000
            incoming = json.loads(self.rfile.read(n))
            annotations = incoming["annotations"]
            allowed = {"tissue", "bin1", "bin2", "gripper"}

            for cam in ("front", "wrist"):
                assert isinstance(annotations[cam], dict)
                for name, item in annotations[cam].items():
                    assert name in allowed
                    assert isinstance(item["visible"], bool)
                    if item["visible"]:
                        b = item["bbox_xyxy"]
                        assert len(b) == 4
                        assert all(type(x) is int for x in b)
                        assert 0 <= b[0] < b[2] < 640
                        assert 0 <= b[1] < b[3] < 480

            RESULT.write_text(
                json.dumps({
                    "stage": "B407.12.53.3",
                    "episode": 37,
                    "frame": 0,
                    "annotations": annotations
                }, ensure_ascii=False, indent=2),
                encoding="utf-8"
            )
            response = {"ok": True}
        except Exception as e:
            response = {"ok": False, "error": str(e)}

        body = json.dumps(response).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

print("========== B407.12.53.3 READY ==========", flush=True)
print("FRONT_IMAGE: PASS", flush=True)
print("WRIST_IMAGE: PASS", flush=True)
print("OPEN_BROWSER: http://127.0.0.1:8765", flush=True)
print("SAVE_LABELS_THEN_CTRL_C", flush=True)

try:
    HTTPServer(("127.0.0.1", 8765), Handler).serve_forever()
except KeyboardInterrupt:
    print("SERVER_STOPPED")
