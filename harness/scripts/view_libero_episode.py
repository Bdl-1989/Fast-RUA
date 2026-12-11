"""Show camera views, model inputs, replies, and GPU metrics for local simulator episodes."""

import argparse
from contextlib import suppress
import csv
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import subprocess
from urllib.parse import unquote, urlsplit

from view_results import inside, read_json, read_lines


ROOT = Path(__file__).resolve().parents[2]
WEB = ROOT / "harness/web"
ASSETS = {
    "/": (WEB / "libero_episode.html", "text/html; charset=utf-8"),
    "/libero_episode.css": (WEB / "libero_episode.css", "text/css; charset=utf-8"),
    "/libero_episode.js": (WEB / "libero_episode.js", "text/javascript; charset=utf-8"),
    "/favicon.png": (ROOT / "assets/logo.png", "image/png"),
}
GPU_FIELDS = ("index", "uuid", "name", "utilization.gpu", "memory.used", "memory.total",
              "temperature.gpu", "power.draw", "power.limit")


def latest_episode(results: Path) -> dict:
    episodes = (path.parent for path in results.glob("*/events.jsonl"))
    episode = max(episodes, key=lambda path: path.stat().st_mtime_ns, default=None)
    if episode is None:
        return {"episode": None}
    events = read_lines(episode / "events.jsonl")
    start = next((event for event in events if event.get("kind") == "start"), {})
    facts = next((event.get("facts", {}) for event in events if event.get("kind") == "sim_open"), {})
    result = read_json(episode / "result.json")
    if result is None:
        cells = read_lines(episode / "cells.jsonl")
        step = cells[-1].get("step_after") if cells else None
        step_limit = facts.get("horizon") or facts.get("step_limit")
    else:
        step, step_limit = result.get("step"), result.get("step_limit")
    camera_names = facts.get("cameras") or ("agentview", "wrist")
    cameras = {}
    for camera in camera_names:
        frames = (episode / "frames").glob(f"cell*_{camera}.jpg")
        scene = max(frames, default=None) or next((episode / "pictures").glob(f"*_start_{camera}.jpg"), None)
        if scene:
            cameras[camera] = str(scene.relative_to(episode))
    inputs = sorted(int(path.stem) for path in (episode / "inputs").glob("*.json") if path.stem.isdecimal())
    return {
        "episode": episode.name,
        "model": start.get("settings", {}).get("model"),
        "simulator": "RoboTwin" if facts.get("task_config") else "LIBERO",
        "cameras": cameras,
        "step": step,
        "step_limit": step_limit,
        "masks": [event for event in events if event.get("kind") == "sam3" and event.get("preview")],
        "inputs": inputs,
        "replies": [event for event in events if event.get("kind") == "reply"],
        "result": result,
    }


def gpu_number(value: str) -> float | None:
    try:
        return float(value)
    except ValueError:
        return None


def gpu_metrics() -> dict:
    try:
        sample = subprocess.run(
            ["nvidia-smi", f"--query-gpu={','.join(GPU_FIELDS)}", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=2, check=True,
        )
    except FileNotFoundError:
        return {"gpus": [], "error": "nvidia-smi is unavailable"}
    except (OSError, subprocess.SubprocessError):
        return {"gpus": [], "error": "Unable to read NVIDIA GPU metrics"}

    gpus = []
    for row in csv.reader(sample.stdout.splitlines(), skipinitialspace=True):
        if len(row) != len(GPU_FIELDS):
            continue
        index, uuid, name, utilization, used, total, temperature, power, limit = row
        gpus.append({
            "index": index,
            "id": uuid,
            "name": name,
            "utilization": gpu_number(utilization),
            "memory_used_mib": gpu_number(used),
            "memory_total_mib": gpu_number(total),
            "temperature_c": gpu_number(temperature),
            "power_w": gpu_number(power),
            "power_limit_w": gpu_number(limit),
        })
    return {"gpus": gpus, "error": None if gpus else "No NVIDIA GPUs reported"}


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        path = unquote(urlsplit(self.path).path)
        results = self.server.results
        try:
            if path in ASSETS:
                asset, content_type = ASSETS[path]
                body = asset.read_bytes()
            elif path == "/api/episode":
                body = json.dumps(latest_episode(results), ensure_ascii=False).encode()
                content_type = "application/json"
            elif path == "/api/gpu":
                body = json.dumps(gpu_metrics()).encode()
                content_type = "application/json"
            elif path.startswith("/api/input/"):
                _, _, _, episode, turn = path.split("/")
                if not episode or not turn.isascii() or not turn.isdecimal() or len(turn) > 6:
                    raise ValueError("Invalid model input path")
                body = inside(results, f"{episode}/inputs/{int(turn):03d}.json").read_bytes()
                content_type = "application/json"
            else:
                parts = path.split("/")
                if (len(parts) != 5 or parts[1] != "image" or parts[3] not in ("masks", "pictures", "frames")
                        or not parts[4].endswith(".jpg")):
                    self.send_error(404)
                    return
                body = inside(results, "/".join(parts[2:])).read_bytes()
                content_type = "image/jpeg"
        except (OSError, ValueError):
            self.send_error(404)
            return
        with suppress(BrokenPipeError, ConnectionResetError):
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    def log_message(self, format, *args):
        if self.path not in ("/api/episode", "/api/gpu"):
            super().log_message(format, *args)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT / "runs/eval_libero")
    parser.add_argument("--port", type=int, default=8876)
    args = parser.parse_args()
    with ThreadingHTTPServer(("127.0.0.1", args.port), Handler) as server:
        server.results = args.results.resolve()
        print(f"Episode viewer at http://127.0.0.1:{server.server_port}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
