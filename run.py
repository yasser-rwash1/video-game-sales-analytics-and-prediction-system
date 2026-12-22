"""Launch the Video Game Sales Analytics & Prediction Flask web application.

Usage:
    python run.py                  # server on http://127.0.0.1:5000 (auto-opens browser)
    python run.py --port 8080      # custom port
    python run.py --no-browser     # do not open the browser automatically
    python run.py --debug          # enable Flask reloader & debugger
"""

from __future__ import annotations

import argparse
import os
import threading
import webbrowser

from web_app import create_app


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the Video Game Sales Flask web application.")
    parser.add_argument("--host", default=os.environ.get("HOST", "127.0.0.1"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("PORT", "5000")))
    parser.add_argument("--debug", action="store_true", help="Enable Flask debug mode")
    parser.add_argument("--no-browser", action="store_true", help="Disable automatic browser launch")
    args = parser.parse_args()

    browser_host = "127.0.0.1" if args.host == "0.0.0.0" else args.host
    url = f"http://{browser_host}:{args.port}"

    app = create_app()
    print(f"Serving Video Game Sales AI at {url}")

    should_open_browser = not args.no_browser and (
        not args.debug or os.environ.get("WERKZEUG_RUN_MAIN") == "true"
    )
    if should_open_browser:
        timer = threading.Timer(1.0, webbrowser.open, args=[url])
        timer.daemon = True
        timer.start()

    app.run(host=args.host, port=args.port, debug=args.debug)


if __name__ == "__main__":
    main()
