import asyncio
import datetime
import ipaddress
import json
import logging
import os
import secrets
import ssl
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import aiohttp
from aiohttp import web
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from cryptography.x509.oid import NameOID

from mqtt_bridge import MqttHomeAssistantBridge
from vision_engine import VisionPresenceEngine

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
log = logging.getLogger("vision_app")

WEB_DIR = Path(__file__).parent / "web"
NO_CACHE_HEADERS = {"Cache-Control": "no-store, no-cache, must-revalidate"}


def ensure_self_signed_cert(cert_dir: str, lan_host: str, tailscale_host: str) -> tuple[str, str]:
    os.makedirs(cert_dir, exist_ok=True)
    cert_path = os.path.join(cert_dir, "server.crt")
    key_path = os.path.join(cert_dir, "server.key")
    if os.path.exists(cert_path) and os.path.exists(key_path):
        return cert_path, key_path

    log.info("Generating self-signed TLS certificate for %s...", lan_host or "localhost")
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    subject = issuer = x509.Name(
        [
            x509.NameAttribute(NameOID.COUNTRY_NAME, "CN"),
            x509.NameAttribute(NameOID.ORGANIZATION_NAME, "Phone Vision HA"),
            x509.NameAttribute(NameOID.COMMON_NAME, lan_host or "localhost"),
        ]
    )

    san_list: list[x509.GeneralName] = [
        x509.DNSName("localhost"),
        x509.IPAddress(ipaddress.ip_address("127.0.0.1")),
    ]
    for host in (lan_host, tailscale_host):
        if not host:
            continue
        try:
            san_list.append(x509.IPAddress(ipaddress.ip_address(host)))
        except ValueError:
            san_list.append(x509.DNSName(host))

    now = datetime.datetime.now(datetime.timezone.utc)
    cert = (
        x509.CertificateBuilder()
        .subject_name(subject)
        .issuer_name(issuer)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - datetime.timedelta(days=1))
        .not_valid_after(now + datetime.timedelta(days=3650))
        .add_extension(x509.SubjectAlternativeName(san_list), critical=False)
        .sign(key, hashes.SHA256())
    )

    with open(key_path, "wb") as f:
        f.write(
            key.private_bytes(
                encoding=serialization.Encoding.PEM,
                format=serialization.PrivateFormat.TraditionalOpenSSL,
                encryption_algorithm=serialization.NoEncryption(),
            )
        )
    with open(cert_path, "wb") as f:
        f.write(cert.public_bytes(serialization.Encoding.PEM))
    return cert_path, key_path


class VisionServer:
    def __init__(self):
        self.token = os.environ.get("VISION_TOKEN", "").strip() or secrets.token_hex(16)
        self.mqtt_host = os.environ.get("MQTT_HOST", "mosquitto")
        self.mqtt_port = int(os.environ.get("MQTT_PORT", "1883"))
        self.mqtt_user = os.environ.get("MQTT_USER", "").strip()
        self.mqtt_pass = os.environ.get("MQTT_PASS", "").strip()
        self.ha_url = os.environ.get("HA_URL", "http://homeassistant:8123").rstrip("/")
        self.ha_token = os.environ.get("HA_TOKEN", "").strip()
        self.dsh_pet_url = os.environ.get("DSH_PET_URL", "").strip().rstrip("/")
        self.lan_host = os.environ.get("LAN_HOST", "192.168.1.100").strip()
        self.tailscale_host = os.environ.get("TAILSCALE_HOST", "").strip()
        self.model_path = os.environ.get("MODEL_PATH", "/models/yolov8n-pose.onnx")
        self.data_dir = os.environ.get("DATA_DIR", "/data")
        self.cert_dir = os.environ.get("CERT_DIR", "/certs")
        self.http_port = int(os.environ.get("HTTP_PORT", "8442"))
        self.https_port = int(os.environ.get("HTTPS_PORT", "8443"))

        self.engine = VisionPresenceEngine(self.model_path, self.data_dir)
        self.mqtt = MqttHomeAssistantBridge(
            self.mqtt_host,
            self.mqtt_port,
            username=self.mqtt_user,
            password=self.mqtt_pass,
            on_mode_change=self._on_ha_mode_change,
        )
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="onnx")
        self.sse_clients: set[asyncio.Queue] = set()
        self.loop: asyncio.AbstractEventLoop | None = None

    def _on_ha_mode_change(self, new_mode: str) -> None:
        self.engine.save_settings({"mode": new_mode})
        if self.loop:
            self.loop.call_soon_threadsafe(self._broadcast_state)

    def _check_token(self, req: web.Request) -> bool:
        hdr = req.headers.get("X-Vision-Token", "").strip()
        q = req.query.get("token", "").strip()
        return secrets.compare_digest(hdr or q, self.token)

    def _build_payload(self) -> dict[str, Any]:
        return {
            "state": self.engine.state,
            "settings": self.engine.settings,
            "mqtt_connected": self.mqtt.connected,
            "ha_configured": bool(self.ha_token),
            "pet_enabled": bool(self.dsh_pet_url),
        }

    def _broadcast_state(self) -> None:
        if not self.sse_clients:
            return
        data = json.dumps(self._build_payload(), ensure_ascii=False)
        dead: list[asyncio.Queue] = []
        for q in list(self.sse_clients):
            try:
                if q.full():
                    q.get_nowait()
                q.put_nowait(data)
            except Exception:
                dead.append(q)
        for q in dead:
            self.sse_clients.discard(q)

    async def handle_index(self, req: web.Request) -> web.Response:
        return web.FileResponse(WEB_DIR / "index.html", headers=NO_CACHE_HEADERS)

    async def handle_kiosk(self, req: web.Request) -> web.Response:
        return web.FileResponse(WEB_DIR / "kiosk.html", headers=NO_CACHE_HEADERS)

    async def handle_health(self, req: web.Request) -> web.Response:
        return web.json_response(
            {
                "ok": True,
                "mqtt_connected": self.mqtt.connected,
                "frames_processed": self.engine.frame_count,
                "mode": self.engine.settings["mode"],
                "occupancy": self.engine.state["occupancy"],
                "pet_enabled": bool(self.dsh_pet_url),
            }
        )

    async def handle_kiosk_info(self, req: web.Request) -> web.Response:
        lan_url = f"https://{self.lan_host}:{self.https_port}/kiosk?token={self.token}"
        pure_url = f"{lan_url}&pet=0"
        ts_url = f"https://{self.tailscale_host}:{self.https_port}/kiosk?token={self.token}" if self.tailscale_host else ""
        return web.json_response(
            {
                "lan_kiosk_url": lan_url,
                "pure_kiosk_url": pure_url,
                "tailscale_kiosk_url": ts_url,
                "ha_lan_url": f"http://{self.lan_host}:8123",
                "lan_host": self.lan_host,
                "https_port": self.https_port,
                "pet_enabled": bool(self.dsh_pet_url),
            }
        )

    async def handle_state(self, req: web.Request) -> web.Response:
        return web.json_response(self._build_payload())

    async def handle_stream(self, req: web.Request) -> web.StreamResponse:
        resp = web.StreamResponse(
            status=200,
            reason="OK",
            headers={
                "Content-Type": "text/event-stream",
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )
        await resp.prepare(req)
        q: asyncio.Queue = asyncio.Queue(maxsize=4)
        self.sse_clients.add(q)
        try:
            init_data = json.dumps(self._build_payload(), ensure_ascii=False)
            await resp.write(f"data: {init_data}\n\n".encode("utf-8"))
            while True:
                try:
                    payload = await asyncio.wait_for(q.get(), timeout=15.0)
                    await resp.write(f"data: {payload}\n\n".encode("utf-8"))
                except asyncio.TimeoutError:
                    await resp.write(b": keepalive\n\n")
        except (ConnectionResetError, asyncio.CancelledError, BrokenPipeError):
            pass
        finally:
            self.sse_clients.discard(q)
        return resp

    async def handle_frame(self, req: web.Request) -> web.Response:
        if not self._check_token(req):
            return web.json_response({"ok": False, "error": "unauthorized"}, status=401)
        body = await req.read()
        if not body or len(body) > 2_000_000:
            return web.json_response({"ok": False, "error": "invalid_frame_size"}, status=400)

        facing = req.headers.get("X-Camera-Facing", "user")
        loop = asyncio.get_running_loop()
        state = await loop.run_in_executor(self.executor, self.engine.process_jpeg, body, facing)
        self.mqtt.publish_state(state)
        self._broadcast_state()

        return web.json_response(
            {
                "ok": True,
                "occupancy": state["occupancy"],
                "person_count": state["person_count"],
                "inference_ms": state["inference_ms"],
                "brightness": state["brightness"],
                "mode": state["mode"],
            }
        )

    async def handle_telemetry(self, req: web.Request) -> web.Response:
        if not self._check_token(req):
            return web.json_response({"ok": False, "error": "unauthorized"}, status=401)
        data = await req.json()
        self.engine.update_phone_telemetry(data.get("battery"), data.get("charging"))
        self.mqtt.publish_state(self.engine.state)
        self._broadcast_state()
        return web.json_response({"ok": True})

    async def handle_get_settings(self, req: web.Request) -> web.Response:
        return web.json_response(self.engine.settings)

    async def handle_save_settings(self, req: web.Request) -> web.Response:
        patch = await req.json()
        updated = self.engine.save_settings(patch)
        self.mqtt.publish_state(self.engine.state)
        self._broadcast_state()
        return web.json_response({"ok": True, "settings": updated})

    async def handle_ha_entities(self, req: web.Request) -> web.Response:
        if not self.ha_token:
            return web.json_response({"configured": False, "entities": []})
        try:
            headers = {"Authorization": f"Bearer {self.ha_token}"}
            async with aiohttp.ClientSession(trust_env=False) as session:
                async with session.get(f"{self.ha_url}/api/states", headers=headers, timeout=5) as r:
                    if r.status != 200:
                        return web.json_response({"configured": True, "error": f"HTTP {r.status}", "entities": []})
                    all_states = await r.json()
            items = []
            for st in all_states:
                eid = st.get("entity_id", "")
                if eid.startswith(("light.", "switch.", "fan.")):
                    items.append(
                        {
                            "entity_id": eid,
                            "name": st.get("attributes", {}).get("friendly_name", eid),
                            "state": st.get("state", "unknown"),
                            "domain": eid.split(".")[0],
                        }
                    )
            return web.json_response({"configured": True, "entities": items[:24]})
        except Exception as e:
            return web.json_response({"configured": True, "error": str(e), "entities": []})

    async def handle_ha_toggle(self, req: web.Request) -> web.Response:
        if not self._check_token(req):
            return web.json_response({"ok": False, "error": "unauthorized"}, status=401)
        if not self.ha_token:
            return web.json_response({"ok": False, "error": "HA_TOKEN not configured"}, status=400)
        data = await req.json()
        eid = str(data.get("entity_id", "")).strip()
        if not eid.startswith(("light.", "switch.", "fan.")):
            return web.json_response({"ok": False, "error": "invalid entity_id"}, status=400)
        domain = eid.split(".")[0]
        try:
            headers = {"Authorization": f"Bearer {self.ha_token}", "Content-Type": "application/json"}
            async with aiohttp.ClientSession(trust_env=False) as session:
                async with session.post(
                    f"{self.ha_url}/api/services/{domain}/toggle",
                    headers=headers,
                    json={"entity_id": eid},
                    timeout=5,
                ) as r:
                    return web.json_response({"ok": r.status in (200, 201), "status": r.status})
        except Exception as e:
            return web.json_response({"ok": False, "error": str(e)}, status=500)

    async def handle_dsh_pet_events(self, req: web.Request) -> web.StreamResponse:
        """Optional read-only SSE pass-through for local dsh-pet-live2d plugin."""
        if not self.dsh_pet_url:
            return web.Response(status=404, text="DSH pet bridge disabled")
        resp = web.StreamResponse(
            status=200,
            reason="OK",
            headers={
                "Content-Type": "text/event-stream",
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )
        await resp.prepare(req)
        url = f"{self.dsh_pet_url}/api/live2d-pet/events"
        timeout = aiohttp.ClientTimeout(total=None, sock_connect=5, sock_read=None)
        try:
            async with aiohttp.ClientSession(trust_env=False, timeout=timeout) as session:
                async with session.get(url, headers={"Accept": "text/event-stream"}) as upstream:
                    if upstream.status != 200:
                        msg = json.dumps({"phase": "offline", "detail": f"HTTP {upstream.status}"})
                        await resp.write(f"data: {msg}\n\n".encode("utf-8"))
                        return resp
                    async for chunk in upstream.content.iter_any():
                        if chunk:
                            await resp.write(chunk)
        except (ConnectionResetError, asyncio.CancelledError, BrokenPipeError):
            pass
        except Exception as e:
            try:
                msg = json.dumps({"phase": "offline", "detail": str(e)}, ensure_ascii=False)
                await resp.write(f"data: {msg}\n\n".encode("utf-8"))
            except Exception:
                pass
        return resp

    async def handle_dsh_pet_proxy(self, req: web.Request) -> web.Response:
        """Optional read-only GET proxy for local dsh-pet-live2d assets & voices."""
        if not self.dsh_pet_url:
            return web.Response(status=404, text="DSH pet bridge disabled")
        tail = req.match_info.get("tail", "").lstrip("/")
        if ".." in tail or "\\" in tail:
            return web.Response(status=400, text="invalid path")
        allowed = (
            tail == "catalog"
            or tail.startswith("runtime/")
            or tail.startswith("asset/")
            or tail.startswith("sound-file/")
            or tail.startswith("sound/")
        )
        if not allowed:
            return web.Response(status=403, text="read-only pet proxy")

        qs = f"?{req.query_string}" if req.query_string else ""
        url = f"{self.dsh_pet_url}/api/live2d-pet/{tail}{qs}"
        try:
            timeout = aiohttp.ClientTimeout(total=30, sock_connect=5)
            async with aiohttp.ClientSession(trust_env=False, timeout=timeout) as session:
                async with session.get(url) as upstream:
                    body = await upstream.read()
                    ct = upstream.headers.get("Content-Type", "application/octet-stream")
                    headers = {"Cache-Control": "public, max-age=86400"} if tail.startswith(("runtime/", "asset/", "sound-file/")) else {"Cache-Control": "no-cache"}
                    return web.Response(
                        status=upstream.status,
                        body=body,
                        content_type=ct.split(";")[0].strip(),
                        headers=headers,
                    )
        except Exception as e:
            return web.json_response({"ok": False, "error": f"dsh_pet_unreachable: {e}"}, status=502)

    async def _timeout_watcher(self) -> None:
        while True:
            await asyncio.sleep(1.0)
            if self.engine.tick_timeout():
                self.mqtt.publish_state(self.engine.state)
                self._broadcast_state()

    def build_app(self) -> web.Application:
        app = web.Application(client_max_size=3 * 1024 * 1024)
        app.router.add_get("/", self.handle_index)
        app.router.add_get("/kiosk", self.handle_kiosk)
        app.router.add_get("/health", self.handle_health)
        app.router.add_get("/api/kiosk-info", self.handle_kiosk_info)
        app.router.add_get("/api/state", self.handle_state)
        app.router.add_get("/api/stream", self.handle_stream)
        app.router.add_post("/api/frame", self.handle_frame)
        app.router.add_post("/api/telemetry", self.handle_telemetry)
        app.router.add_get("/api/settings", self.handle_get_settings)
        app.router.add_post("/api/settings", self.handle_save_settings)
        app.router.add_get("/api/ha/entities", self.handle_ha_entities)
        app.router.add_post("/api/ha/toggle", self.handle_ha_toggle)
        app.router.add_get("/api/live2d-pet/events", self.handle_dsh_pet_events)
        app.router.add_get("/api/live2d-pet/{tail:.*}", self.handle_dsh_pet_proxy)
        return app

    async def run(self) -> None:
        self.loop = asyncio.get_running_loop()
        cert_path, key_path = ensure_self_signed_cert(self.cert_dir, self.lan_host, self.tailscale_host)
        ssl_ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        ssl_ctx.load_cert_chain(certfile=cert_path, keyfile=key_path)

        self.mqtt.start()
        app = self.build_app()
        runner = web.AppRunner(app)
        await runner.setup()

        site_http = web.TCPSite(runner, "0.0.0.0", self.http_port)
        site_https = web.TCPSite(runner, "0.0.0.0", self.https_port, ssl_context=ssl_ctx)
        await site_http.start()
        await site_https.start()

        log.info("Phone Vision HTTP  ready: http://0.0.0.0:%d", self.http_port)
        log.info("Phone Vision HTTPS ready: https://0.0.0.0:%d (/kiosk)", self.https_port)
        log.info("DSH Live2D Pet bridge: %s", self.dsh_pet_url or "disabled (pure desk clock mode)")

        watcher = asyncio.create_task(self._timeout_watcher())
        try:
            await asyncio.Event().wait()
        finally:
            watcher.cancel()
            self.mqtt.stop()
            await runner.cleanup()


if __name__ == "__main__":
    asyncio.run(VisionServer().run())
