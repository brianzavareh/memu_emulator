"""python -m studio  ->  starts the backend and opens Bot Studio in the browser."""
import argparse
import threading
import webbrowser

import uvicorn

p = argparse.ArgumentParser()
p.add_argument("--port", type=int, default=8765)
p.add_argument("--no-browser", action="store_true")
a = p.parse_args()
from studio.server import DIST
if not DIST.is_dir():
    print("UI not built yet. Run once:  cd studio/frontend && npm install && npm run build")
if not a.no_browser:
    threading.Timer(1.5, webbrowser.open, [f"http://127.0.0.1:{a.port}"]).start()
uvicorn.run("studio.server:app", host="127.0.0.1", port=a.port)
