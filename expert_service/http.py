import base64
import binascii
import hmac
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


def decode_images(payload):
    images = payload.get("images") if isinstance(payload, dict) else None
    if not isinstance(images, list) or not images:
        raise ValueError("images must be a nonempty list")
    results, seen = [], set()
    for item in images:
        if not isinstance(item, dict):
            raise ValueError("Each image must be an object")
        image_id, image = item.get("image_id"), item.get("image")
        if not isinstance(image_id, str) or not image_id or image_id in seen:
            raise ValueError("image_id must be a unique nonempty string")
        seen.add(image_id)
        if not isinstance(image, str):
            raise ValueError("image must be a base64 data URL")
        prefix, separator, encoded = image.partition(",")
        if not separator or not prefix.startswith("data:") or not prefix.endswith(";base64"):
            raise ValueError("image must be a base64 data URL")
        try:
            data = base64.b64decode(encoded, validate=True)
        except (ValueError, binascii.Error) as exc:
            raise ValueError("Invalid base64 image") from exc
        if not data:
            raise ValueError("Empty image")
        results.append((image_id, data))
    return results


def create_server(backend, host: str = "127.0.0.1", port: int = 8000,
                  api_key: str | None = None, max_request_bytes: int = 64 * 1024 * 1024
                  ) -> ThreadingHTTPServer:
    if max_request_bytes <= 0:
        raise ValueError("max_request_bytes must be positive")

    class Handler(BaseHTTPRequestHandler):
        def setup(self):
            super().setup()
            self.connection.settimeout(120)

        def log_message(self, format, *args):
            pass

        def reply(self, status, payload):
            body = json.dumps(payload, allow_nan=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def authorized(self):
            if api_key and not hmac.compare_digest(
                self.headers.get("Authorization", "").encode(),
                f"Bearer {api_key}".encode(),
            ):
                self.reply(401, {"error": "Unauthorized"})
                return False
            return True

        def do_GET(self):
            if not self.authorized():
                return
            if self.path != "/health":
                self.reply(404, {"error": "Unknown endpoint"})
                return
            self.reply(200, {"status": "ok", **backend.health()})

        def do_POST(self):
            if not self.authorized():
                return
            if self.path != "/predict":
                self.reply(404, {"error": "Unknown endpoint"})
                return
            if self.headers.get_content_type() != "application/json":
                self.reply(415, {"error": "Content-Type must be application/json"})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if length <= 0 or self.headers.get("Transfer-Encoding"):
                    raise ValueError("A positive Content-Length is required")
                if length > max_request_bytes:
                    self.reply(413, {"error": "Request too large"})
                    return
                data = self.rfile.read(length)
                if len(data) != length:
                    raise ValueError("Incomplete request body")
                result = backend.predict(json.loads(data))
            except (ValueError, UnicodeError) as exc:
                self.reply(400, {"error": str(exc)})
                return
            except TimeoutError:
                self.reply(408, {"error": "Request timed out"})
                return
            except Exception:
                self.reply(500, {"error": "Expert inference failed"})
                return
            self.reply(200, result)

    return ThreadingHTTPServer((host, port), Handler)

