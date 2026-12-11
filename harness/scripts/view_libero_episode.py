"""Show SAM3 masks and agent replies from the latest local LIBERO episode."""

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
from urllib.parse import unquote, urlsplit

from view_results import inside, read_json, read_lines


ROOT = Path(__file__).resolve().parents[2]
PAGE = ROOT / "harness/web/libero_episode.html"


def latest_episode(results: Path) -> dict:
    episodes = (path.parent for path in results.glob("*/events.jsonl"))
    episode = max(episodes, key=lambda path: path.stat().st_mtime_ns, default=None)
    if episode is None:
        return {"episode": None}
    events = read_lines(episode / "events.jsonl")
    return {
        "episode": episode.name,
        "masks": [event for event in events if event.get("kind") == "sam3" and event.get("preview")],
        "replies": [event for event in events if event.get("kind") == "reply"],
        "result": read_json(episode / "result.json"),
    }


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        path = unquote(urlsplit(self.path).path)
        results = self.server.results
        try:
            if path == "/":
                body, content_type = PAGE.read_bytes(), "text/html; charset=utf-8"
            elif path == "/api/episode":
                body = json.dumps(latest_episode(results), ensure_ascii=False).encode()
                content_type = "application/json"
            else:
                parts = path.split("/")
                if len(parts) != 5 or parts[1] != "image" or parts[3] != "masks" or not parts[4].endswith(".jpg"):
                    self.send_error(404)
                    return
                body = inside(results, "/".join(parts[2:])).read_bytes()
                content_type = "image/jpeg"
        except (OSError, ValueError):
            self.send_error(404)
            return
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format, *args):
        if self.path != "/api/episode":
            super().log_message(format, *args)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT / "runs/eval_libero")
    parser.add_argument("--port", type=int, default=8876)
    args = parser.parse_args()
    with ThreadingHTTPServer(("127.0.0.1", args.port), Handler) as server:
        server.results = args.results.resolve()
        print(f"LIBERO episode viewer at http://127.0.0.1:{server.server_port}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
