import json
import base64
import threading
import webbrowser
from pathlib import Path
from http.server import BaseHTTPRequestHandler, HTTPServer
from urllib.parse import urlparse

ROOT = Path.home() / "Projects/SO101-ACT-Residual-PPO"

SRC = ROOT / "outputs/b407_mujoco/b407_12/b407_12_41"
OUT = ROOT / "outputs/b407_mujoco/b407_12/b407_12_50"
OUT.mkdir(parents=True, exist_ok=True)

IMAGES = {
    "front": SRC / "B407_12_41_EP37_FRAME000_front.png",
    "wrist": SRC / "B407_12_41_EP37_FRAME000_wrist.png",
}

for name, path in IMAGES.items():
    assert path.is_file(), f"IMAGE_MISSING: {name}: {path}"

PAGE = r"""
<!DOCTYPE html>
<html lang="zh">
<head>
<meta charset="UTF-8">
<title>B407.12.50 双相机标注</title>
<style>
body {
    font-family: Arial, sans-serif;
    background: #f3f5f7;
    margin: 25px;
}
h2 { color: #222; }
.card {
    background: white;
    padding: 20px;
    margin-bottom: 20px;
    border-radius: 10px;
}
canvas {
    border: 2px solid #555;
    cursor: crosshair;
    max-width: 100%;
}
button {
    padding: 10px 20px;
    margin: 8px;
    cursor: pointer;
}
#status { font-weight: bold; }
</style>
</head>
<body>

<h2>B407.12.50｜Front + Wrist 双相机目标标注</h2>

<p>用鼠标框选纸巾盒的可见范围。两张图分别完成后点击保存。</p>

<div class="card">
<h3>Front Camera</h3>
<canvas id="front"></canvas>
<p id="frontInfo">尚未标注</p>
<button onclick="resetBox('front')">重新标注 Front</button>
</div>

<div class="card">
<h3>Wrist Camera</h3>
<canvas id="wrist"></canvas>
<p id="wristInfo">尚未标注</p>
<button onclick="resetBox('wrist')">重新标注 Wrist</button>
</div>

<button onclick="saveAll()">保存两张图的标注</button>

<p id="status"></p>

<script>
const boxes = {};
const images = {};

async function init(name) {
    const img = new Image();
    img.src = '/image/' + name;

    await new Promise((resolve, reject) => {
        img.onload = resolve;
        img.onerror = reject;
    });

    images[name] = img;

    const canvas = document.getElementById(name);
    canvas.width = img.naturalWidth;
    canvas.height = img.naturalHeight;

    const ctx = canvas.getContext('2d');
    ctx.drawImage(img, 0, 0);

    let start = null;
    let dragging = false;

    function position(event) {
        const rect = canvas.getBoundingClientRect();

        return {
            x: Math.max(0, Math.min(
                canvas.width - 1,
                Math.round(
                    (event.clientX - rect.left)
                    * canvas.width / rect.width
                )
            )),
            y: Math.max(0, Math.min(
                canvas.height - 1,
                Math.round(
                    (event.clientY - rect.top)
                    * canvas.height / rect.height
                )
            ))
        };
    }

    function draw(current) {
        ctx.clearRect(0, 0, canvas.width, canvas.height);
        ctx.drawImage(img, 0, 0);

        const box = current || boxes[name];

        if (!box) return;

        ctx.strokeStyle = '#00ff00';
        ctx.lineWidth = 3;

        ctx.strokeRect(
            box[0],
            box[1],
            box[2] - box[0],
            box[3] - box[1]
        );
    }

    canvas.addEventListener('pointerdown', e => {
        start = position(e);
        dragging = true;
        canvas.setPointerCapture(e.pointerId);
    });

    canvas.addEventListener('pointermove', e => {
        if (!dragging) return;

        const p = position(e);

        draw([
            Math.min(start.x, p.x),
            Math.min(start.y, p.y),
            Math.max(start.x, p.x),
            Math.max(start.y, p.y)
        ]);
    });

    canvas.addEventListener('pointerup', e => {
        if (!dragging) return;

        dragging = false;
        const p = position(e);

        const box = [
            Math.min(start.x, p.x),
            Math.min(start.y, p.y),
            Math.max(start.x, p.x),
            Math.max(start.y, p.y)
        ];

        if (box[2] <= box[0] || box[3] <= box[1]) {
            return;
        }

        boxes[name] = box;
        draw();

        document.getElementById(name + 'Info').textContent =
            'BBOX: ' + JSON.stringify(box);
    });
}

function resetBox(name) {
    delete boxes[name];

    const canvas = document.getElementById(name);
    const ctx = canvas.getContext('2d');

    ctx.clearRect(0, 0, canvas.width, canvas.height);
    ctx.drawImage(images[name], 0, 0);

    document.getElementById(name + 'Info').textContent =
        '尚未标注';
}

async function saveAll() {
    const status = document.getElementById('status');

    if (!boxes.front || !boxes.wrist) {
        status.textContent = '请先完成两张图的标注';
        return;
    }

    const response = await fetch('/save', {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify(boxes)
    });

    const result = await response.json();

    status.textContent = result.ok
        ? '保存成功：' + result.path
        : '保存失败：' + result.error;
}

Promise.all([
    init('front'),
    init('wrist')
]).catch(error => {
    document.getElementById('status').textContent =
        '图像加载失败：' + error.message;
});
</script>
</body>
</html>
"""

class Handler(BaseHTTPRequestHandler):

    def do_GET(self):
        path = urlparse(self.path).path

        if path == "/":
            body = PAGE.encode("utf-8")
            content_type = "text/html; charset=utf-8"

        elif path in ("/image/front", "/image/wrist"):
            name = path.split("/")[-1]
            body = IMAGES[name].read_bytes()
            content_type = "image/png"

        else:
            self.send_error(404)
            return

        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        if self.path != "/save":
            self.send_error(404)
            return

        try:
            length = int(self.headers.get("Content-Length", 0))

            if length <= 0 or length > 10000:
                raise ValueError("INVALID_REQUEST_SIZE")

            boxes = json.loads(
                self.rfile.read(length).decode("utf-8")
            )

            result = {
                "stage": "B407.12.50.1",
                "episode": 37,
                "frame": 0,
                "coordinate_system": "pixel_xy_top_left",
                "annotations": {},
            }

            for name in ("front", "wrist"):
                box = boxes[name]

                if (
                    not isinstance(box, list)
                    or len(box) != 4
                    or any(
                        not isinstance(v, int)
                        or isinstance(v, bool)
                        for v in box
                    )
                ):
                    raise ValueError(f"INVALID_BBOX:{name}")

                x0, y0, x1, y1 = box

                # 原始图像为 640×480
                if not (
                    0 <= x0 < x1 < 640
                    and 0 <= y0 < y1 < 480
                ):
                    raise ValueError(f"BBOX_OUT_OF_RANGE:{name}")

                result["annotations"][name] = {
                    "image": str(IMAGES[name]),
                    "image_size": [640, 480],
                    "bbox_xyxy": box,
                    "bbox_center": [
                        (x0+x1)/2,
                        (y0+y1)/2,
                    ],
                    "annotation_type":
                        "manual_visible_object_bbox",
                }

            output = OUT / "B407_12_50_REAL_LABELS.json"

            output.write_text(
                json.dumps(
                    result,
                    ensure_ascii=False,
                    indent=2
                ),
                encoding="utf-8",
            )

            print("\n========== FINAL ==========")
            print("FRONT_LABEL: PASS")
            print("WRIST_LABEL: PASS")
            print("LABEL_COUNT: 2")
            print("JSON:", output)
            print("========== B407.12.50.1 COMPLETE ==========")

            reply = {"ok": True, "path": str(output)}

        except Exception as e:
            reply = {"ok": False, "error": str(e)}

        body = json.dumps(reply).encode("utf-8")

        self.send_response(200 if reply["ok"] else 400)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass

server = HTTPServer(("127.0.0.1", 8765), Handler)

print("========== B407.12.50 WEB LABELER ==========")
print("LOCAL_URL: http://127.0.0.1:8765")
print("HARDWARE_CONNECTED: FALSE")
print("SIMULATION_STEPPED: FALSE")

threading.Timer(
    1.0,
    lambda: webbrowser.open("http://127.0.0.1:8765")
).start()

try:
    server.serve_forever()
except KeyboardInterrupt:
    print("\nSERVER_STOPPED")
finally:
    server.server_close()
