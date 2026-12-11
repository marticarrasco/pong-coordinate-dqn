"""Small local HTTP server for the browser based Pong demo."""
from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import mimetypes
from urllib.parse import unquote, urlsplit


ASSETS = Path(__file__).with_name("web_assets")


def model_label(run_id: str) -> str:
    parts = run_id.split("-")
    variant = parts[1] if len(parts) > 1 else run_id
    names = {"vanilla": "DQN estándar", "online": "Sin red objetivo",
             "recent": "Replay reciente", "fixed": "Exploración fija",
             "smoke": "Humo", "reactive": "Reactivo", "random": "Aleatorio"}
    seed = parts[-1] if parts[-1].isdigit() else "?"
    return f"{names.get(variant, variant.title())} · semilla {seed}"


def make_handler(models_root: Path):
    root = models_root.expanduser().resolve()

    class Handler(BaseHTTPRequestHandler):
        def send_bytes(self, status: int, content_type: str, body: bytes) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def send_json(self, value, status: int = 200) -> None:
            self.send_bytes(status, "application/json; charset=utf-8",
                            json.dumps(value, separators=(",", ":")).encode("utf-8"))

        def do_GET(self) -> None:
            path = unquote(urlsplit(self.path).path)
            if path == "/models/index.json":
                try:
                    entries = [{"id": p.name, "label": model_label(p.name)}
                               for p in sorted(root.glob("main-*"), key=lambda p: p.name.lower())
                               if p.is_dir() and (p / "policy.npz").is_file()]
                except OSError:
                    entries = []
                self.send_json({"models": entries})
                return
            if path.startswith("/models/") and path.endswith(".json"):
                run_id = path.removeprefix("/models/").removesuffix(".json")
                candidate = (root / run_id / "policy.npz").resolve()
                if (not run_id or Path(run_id).name != run_id or
                        candidate.parent.parent != root or not candidate.is_file()):
                    self.send_json({"error": "No se encontró esa política guardada."}, 404)
                    return
                try:
                    import numpy as np
                    with np.load(candidate, allow_pickle=False) as archive:
                        layers = [{"weight": archive[f"{i}.weight"].tolist(),
                                   "bias": archive[f"{i}.bias"].tolist()}
                                  for i in (0, 2, 4)]
                    self.send_json({"id": run_id, "label": model_label(run_id),
                                    "layers": layers})
                except (OSError, KeyError, ValueError) as exc:
                    self.send_json({"error": f"No se pudo leer la política: {exc}"}, 422)
                return
            asset_name = "index.html" if path in ("/", "") else path.lstrip("/")
            asset = (ASSETS / asset_name).resolve()
            if asset.parent != ASSETS.resolve() or not asset.is_file():
                self.send_bytes(404, "text/plain; charset=utf-8", b"Not found")
                return
            mime = mimetypes.guess_type(asset.name)[0] or "application/octet-stream"
            charset = "; charset=utf-8" if mime.startswith(("text/", "application/javascript")) else ""
            self.send_bytes(200, mime + charset, asset.read_bytes())

        def log_message(self, fmt: str, *args) -> None:
            print(f"{self.address_string()} - {fmt % args}")

    return Handler


def serve(models: Path = Path("results/runs"), host: str = "127.0.0.1", port: int = 8000) -> None:
    """Serve the game and local policy weights; only bind externally when requested."""
    server = ThreadingHTTPServer((host, port), make_handler(models))
    print(f"Pong listo en http://{host}:{server.server_port}  (Ctrl+C para salir)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nServidor detenido.")
    finally:
        server.server_close()
