import threading
from pathlib import Path

import webview

from core.application import WebApp
from core.services.app_logging import log_event
from core.services.opencl_device import opencl_summary, prefer_discrete_gpu


if __name__ == "__main__":
    # Before any OpenCL use; image-job child processes inherit the choice through the environment.
    prefer_discrete_gpu()
    threading.Thread(target=lambda: log_event("opencl_device", **opencl_summary()), daemon=True).start()
    app = WebApp()
    window = webview.create_window(
        "Picture Editor",
        url=(Path(__file__).parent / "ui" / "web" / "index.html").as_uri(),
        js_api=app,
        width=1440,
        height=900,
        maximized=True,
        min_size=(980, 640),
    )
    app._bind_window(window)
    webview.start()