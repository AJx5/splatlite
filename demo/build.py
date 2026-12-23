"""Pack a finished run for the web viewer.   python3 demo/build.py [name]   (default: test)"""
import base64
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
res = ROOT / "results" / (sys.argv[1] if len(sys.argv) > 1 else "test")
cams = json.loads((res / "cameras.json").read_text())
(ROOT / "demo" / "scene.js").write_text(f'const SCENE="{base64.b64encode((res / "scene.splat").read_bytes()).decode()}";\nconst CAMS={json.dumps(cams)};\nconst METRICS={(res / "metrics.json").read_text()};\n')
shutil.copy(res / "compare.png", ROOT / "demo" / "compare.png")
print("demo/scene.js written")
