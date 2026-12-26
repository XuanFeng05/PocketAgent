"""Open PocketAgent's local single-stock dashboard. No requests outside loopback."""
from __future__ import annotations

import http.client
import json
import multiprocessing as mp
import os
from pathlib import Path
import subprocess
import threading
import time
import webbrowser


def running(port=8000):
    conn = http.client.HTTPConnection("127.0.0.1", port=port, timeout=1)
    try:
        conn.request("GET", "/api/health")
        response = conn.getresponse()
        if response.status != 200 or json.loads(response.read(16384)).get("app") != "PocketAgent":
            return False
        conn.close()
        conn.request("GET", "/signals.html")
        page = conn.getresponse()
        return page.status == 200 and b'src="signals.js"' in page.read(25000)
    except (ValueError, AttributeError, OSError, http.client.HTTPException):
        return False
    finally:
        conn.close()


def open_when_available():
    url = "http://127.0.0.1:8000/signals.html"
    for _ in range(100):
        if running():
            for key in ("ProgramFiles(x86)", "ProgramFiles", "LOCALAPPDATA"):
                if os.environ.get(key):
                    edge = Path(os.environ[key]) / "Microsoft/Edge/Application/msedge.exe"
                    if edge.is_file():
                        subprocess.Popen([str(edge), url])
                        return
            webbrowser.open(url)
            return
        time.sleep(.15)
    print("浏览器没有自动打开，请访问", url)


def main():
    mp.freeze_support()
    if running():
        open_when_available()
        return
    from app_layer.backend.server import run_server
    print("PocketAgent 个股信号  http://127.0.0.1:8000/signals.html")
    print("此窗口负责本地服务，请在使用期间保留。按 Ctrl+C 可退出。")
    threading.Thread(target=open_when_available, daemon=True).start()
    run_server(host="127.0.0.1", port=8000)


if __name__ == "__main__":
    main()
