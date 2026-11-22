import asyncio
import contextlib
import hmac
import logging
import secrets
import time
from http import HTTPStatus

import aiohttp
from aiohttp import web
from hikconnect.api import HikConnect
from hikconnect.exceptions import HikConnectError
from homeassistant.components.camera import Camera, CameraEntityFeature
from homeassistant.components.http import HomeAssistantView
from homeassistant.config_entries import ConfigEntry
from homeassistant.core import HomeAssistant
from homeassistant.helpers import entity_registry as er
from homeassistant.helpers.entity_platform import AddEntitiesCallback
from homeassistant.helpers.network import get_url

from . import stream_fix
from .const import DOMAIN
from .tsmux import TsMuxer

# Every snapshot makes the device capture and upload a new image, the official app
# does it at most once per 10 minutes. Upstream caps it at 60 s; this fork captures
# every 10 s for fresher still images where live view is unreliable (one capture per
# channel at a time, 2.6-5.5 s each). Go back to 60 if the cloud starts refusing
# captures ("No snapshot of ..." warnings while the device is online).
SNAPSHOT_MIN_INTERVAL = 10  # seconds
# HA waits 10 s for a still image. Some devices answer the capture slowly or never
# (DS-KD8003, issue #6). An NVR behind a slow uplink needs 2.6-5.5 s per capture,
# 5 s cut ~40 % of them, so use nearly all of HA's time for the capture itself.
SNAPSHOT_TIMEOUT = 9  # seconds
# Frames buffered per stream client, a client lagging further behind is disconnected.
STREAM_QUEUE_SIZE = 100
# No successful capture for this long means the device is unreachable. The still image
# is then the last one dimmed with "NO SIGNAL", so a frozen image never looks live.
STALE_AFTER = max(90, 3 * SNAPSHOT_MIN_INTERVAL)  # seconds
# Devices sending H.265 only cannot be played by clients without HEVC support. A third
# entity per channel streams the sub-stream transcoded to H.264 by HA's built-in go2rtc
# (API on a unix socket, RTSP restream on localhost), registered on every stream request.
GO2RTC_RTSP = "rtsp://127.0.0.1:18554"


class _Snapshot:
    """Still image of one channel, shared by its entities (one cloud capture for all)."""

    def __init__(self) -> None:
        self.lock = asyncio.Lock()
        self.image: bytes | None = None
        self.image_time = 0.0  # monotonic time of the last capture attempt
        self.ok_time = 0.0  # monotonic time of the last successful capture
        self.ok_wall: float | None = None  # wall clock of the last successful capture
        self.started = time.monotonic()
        self.stale_image: bytes | None = None
        self.stale_for: float | None = None  # ok_wall the stale image was drawn for


def _no_signal_image(image: bytes | None, since: float | None) -> bytes | None:
    """The last image darkened with a NO SIGNAL banner (blocking, run in the executor).

    A black CIF frame when there is no image at all yet (e.g. right after a restart), so
    clients get an image instead of an error. None if Pillow is not available.
    """
    try:
        import io

        from PIL import Image, ImageDraw, ImageEnhance, ImageFont
    except ImportError:
        return None
    if image:
        img = Image.open(io.BytesIO(image)).convert("RGB")
        img = ImageEnhance.Brightness(img).enhance(0.35)
    else:
        img = Image.new("RGB", (352, 288))
    draw = ImageDraw.Draw(img)
    try:
        big = ImageFont.load_default(size=max(16, img.width // 9))
        small = ImageFont.load_default(size=max(11, img.width // 22))
    except TypeError:  # Pillow < 10.1
        big = small = ImageFont.load_default()
    lines = [("NO SIGNAL", big)]
    if since:
        lines.append(("last frame " + time.strftime("%d.%m. %H:%M", time.localtime(since)), small))
    y = img.height // 2 - sum(draw.textbbox((0, 0), t, font=f)[3] for t, f in lines) // 2
    for text, font in lines:
        box = draw.textbbox((0, 0), text, font=font)
        fill = (255, 80, 80) if font is big else (230, 230, 230)
        draw.text(((img.width - box[2]) // 2, y), text, font=font, fill=fill)
        y += box[3] + 6
    out = io.BytesIO()
    img.save(out, format="JPEG", quality=80)
    return out.getvalue()


_LOGGER = logging.getLogger(__name__)


async def async_setup_entry(
    hass: HomeAssistant, entry: ConfigEntry, async_add_entities: AddEntitiesCallback
) -> None:
    data = hass.data[DOMAIN]
    api, coordinator = data["api"], data["coordinator"]
    verification_code = entry.options.get("verification_code") or None
    # quick stream reopens relayed without a session key, see stream_fix.py
    # (executor: reading the library version touches the disk)
    await hass.async_add_executor_job(stream_fix.install)

    # Three entities per channel sharing one still image: the original one streams the
    # sub-stream (CIF, tens of kbit/s), which works over uplinks too slow for the main
    # stream; "<name> Main Stream" streams the main one; "<name> Sub Stream H264" the
    # sub-stream transcoded to H.264.
    new_entities = []
    for device_info in coordinator.data:
        for camera_info in device_info["cameras"]:
            if not camera_info["is_shown"]:
                continue
            shared = _Snapshot()
            sub, main = (
                HikConnectCamera(
                    api, entry.entry_id, device_info, camera_info, verification_code,
                    main_stream, shared,
                )
                for main_stream in (False, True)
            )
            h264 = HikConnectCamera(
                api, entry.entry_id, device_info, camera_info, verification_code,
                False, shared, transcode_of=sub,
            )
            new_entities += [sub, main, h264]
    data["cameras"] = {camera.stream_path: camera for camera in new_entities}
    # drop cameras of channels skipped by the coordinator, registered by previous versions
    registry = er.async_get(hass)
    unique_ids = {camera.unique_id for camera in new_entities}
    for entity in er.async_entries_for_config_entry(registry, entry.entry_id):
        if entity.domain == "camera" and entity.unique_id not in unique_ids:
            _LOGGER.debug("Removing camera %s of a skipped channel", entity.entity_id)
            registry.async_remove(entity.entity_id)
    if not hass.data.get(f"{DOMAIN}_stream_view"):
        hass.data[f"{DOMAIN}_stream_view"] = True
        hass.http.register_view(HikConnectStreamView(hass))
    if new_entities:
        async_add_entities(new_entities)


class HikConnectStreamView(HomeAssistantView):
    """Live video of a camera as MPEG-TS, the stream source of HA stream / go2rtc."""

    url = "/api/hikconnect/stream/{entry_id}/{serial}/{channel}"
    name = "api:hikconnect:stream"
    # HA stream (PyAV) and go2rtc open the URL without HA credentials, the per-camera
    # token in the `auth` query parameter (redacted in HA stream logs) is checked instead.
    requires_auth = False

    def __init__(self, hass: HomeAssistant):
        self.hass = hass

    async def get(
        self, request: web.Request, entry_id: str, serial: str, channel: str
    ) -> web.StreamResponse:
        cameras = self.hass.data.get(DOMAIN, {}).get("cameras", {})
        camera = cameras.get(f"{entry_id}/{serial}/{channel}")
        token = request.query.get("auth", "").encode()
        if camera is None or not hmac.compare_digest(token, camera.token.encode()):
            _LOGGER.debug("Refused stream request for %s/%s/%s", entry_id, serial, channel)
            return web.Response(status=HTTPStatus.UNAUTHORIZED)
        _LOGGER.debug(
            "Stream client %s connected to %s", request.remote, camera.entity_id
        )

        response = web.StreamResponse(headers={"Content-Type": "video/mp2t"})
        await response.prepare(request)
        muxer = TsMuxer()
        with contextlib.suppress(ConnectionResetError):
            async with contextlib.aclosing(camera.frames()) as frames:
                async for frame in frames:
                    await response.write(muxer.mux(frame))
        _LOGGER.debug(
            "Stream client %s disconnected from %s", request.remote, camera.entity_id
        )
        return response


class HikConnectCamera(Camera):
    """Hik-Connect channel: still image captured via the cloud, live video relayed from it."""

    def __init__(
        self,
        api: HikConnect,
        entry_id: str,
        device_info: dict,
        camera_info: dict,
        verification_code: str | None,
        main_stream: bool = False,
        shared: _Snapshot | None = None,
        transcode_of: "HikConnectCamera | None" = None,
    ):
        super().__init__()
        self._main_stream = main_stream
        self._transcode_of = transcode_of
        self._api = api
        self._device_info = device_info
        self._camera_info = camera_info
        self._verification_code = verification_code
        self._shared = shared or _Snapshot()
        self.token = secrets.token_urlsafe()
        suffix = "t" if transcode_of else ("m" if main_stream else "")
        self.stream_path = (
            f"{entry_id}/{device_info['serial']}/{camera_info['channel_number']}{suffix}"
        )
        self._go2rtc_name = (
            f"hikconnect_{device_info['serial']}_{camera_info['channel_number']}_h264"
        )
        self._queues: set[asyncio.Queue] = set()
        self._producer: asyncio.Task | None = None
        self._attr_supported_features = CameraEntityFeature.STREAM
        self._attr_name = camera_info["name"] + (
            " Sub Stream H264" if transcode_of else (" Main Stream" if main_stream else "")
        )
        self._attr_unique_id = "-".join(
            (DOMAIN, device_info["id"], camera_info["id"], "camera")
        ) + ("-h264" if transcode_of else ("-main" if main_stream else ""))
        # cameras with locks have their own HA device, see __init__.py
        if device_info["locks"].get(camera_info["channel_number"], 0):
            identifier = device_info["id"] + "-" + camera_info["id"]
        else:
            identifier = device_info["id"]
        self._attr_device_info = {"identifiers": {(DOMAIN, identifier)}}

    @property
    def extra_state_attributes(self) -> dict:
        snap = self._shared
        return {
            "stream": (
                "sub-h264" if self._transcode_of else ("main" if self._main_stream else "sub")
            ),
            # wall clock of the last successful capture
            "snapshot_time": (
                time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(snap.ok_wall))
                if snap.ok_wall
                else None
            ),
            "snapshot_stale": self._is_stale(),
        }

    def _is_stale(self) -> bool:
        snap = self._shared
        return time.monotonic() - (snap.ok_time or snap.started) > STALE_AFTER

    async def async_camera_image(
        self, width: int | None = None, height: int | None = None
    ) -> bytes | None:
        snap = self._shared
        async with snap.lock:
            if time.monotonic() - snap.image_time >= SNAPSHOT_MIN_INTERVAL:
                snap.image_time = time.monotonic()
                try:
                    async with asyncio.timeout(SNAPSHOT_TIMEOUT):
                        snap.image = await self._api.get_snapshot(
                            self._device_info["serial"],
                            self._camera_info["channel_number"],
                            is_encrypted=bool(self._device_info.get("is_encrypted")),
                            verification_code=self._verification_code,
                        )
                    if snap.ok_time and time.monotonic() - snap.ok_time > STALE_AFTER:
                        _LOGGER.info("Snapshots of %s are back", self.name)
                    snap.ok_time, snap.ok_wall = time.monotonic(), time.time()
                except (HikConnectError, aiohttp.ClientError, TimeoutError) as exc:
                    # Keep the last image instead of opening a live stream for one frame: a
                    # capture fails mostly when the device's uplink is busy or down, then
                    # every channel fell back to a cloud live stream at once, saturated the
                    # uplink completely and froze all cameras of the device.
                    # Warn once per outage: when this failure makes the image stale.
                    since = time.monotonic() - (snap.ok_time or snap.started)
                    if not self._is_stale() and since + SNAPSHOT_MIN_INTERVAL > STALE_AFTER:
                        _LOGGER.warning(
                            "No snapshot of %s for %d s, showing NO SIGNAL: %s",
                            self.name,
                            STALE_AFTER,
                            str(exc) or f"no response in {SNAPSHOT_TIMEOUT} s",
                        )
                    else:
                        _LOGGER.debug("Failed to get snapshot of %s: %s", self.name, exc)
            if snap.image is not None and not self._is_stale():
                return snap.image
            # no image yet, or a stale one: NO SIGNAL, drawn once per outage
            if snap.stale_for != snap.ok_wall or snap.stale_image is None:
                snap.stale_image = await self.hass.async_add_executor_job(
                    _no_signal_image, snap.image, snap.ok_wall
                )
                snap.stale_for = snap.ok_wall
            return snap.stale_image

    async def stream_source(self) -> str | None:
        base_url = get_url(self.hass, allow_external=False)
        if self._transcode_of is None:
            return f"{base_url}/api/hikconnect/stream/{self.stream_path}?auth={self.token}"
        # H.264 copy of the sub-stream: (re)register it in go2rtc, hand out its restream.
        # A plain "ffmpeg:" source: go2rtc refuses "exec:" sources and custom "#input="
        # templates added through its API; its start timeout is a fixed 30 s.
        sub = self._transcode_of
        src = f"ffmpeg:{base_url}/api/hikconnect/stream/{sub.stream_path}?auth={sub.token}#video=h264"
        go2rtc = self.hass.data.get("go2rtc")
        if go2rtc is None:
            _LOGGER.warning("Built-in go2rtc is not running, no H.264 stream for %s", self.name)
            return None
        try:
            from go2rtc_client import Go2RtcRestClient

            await Go2RtcRestClient(go2rtc.session, go2rtc.url).streams.add(self._go2rtc_name, [src])
        except Exception as exc:  # noqa: BLE001 - any client error just means no stream now
            _LOGGER.warning("Built-in go2rtc refused the H.264 stream of %s: %r", self.name, exc)
            return None
        return f"{GO2RTC_RTSP}/{self._go2rtc_name}"

    async def frames(self):
        """Yield live frames, starting at a keyframe. All clients share one cloud stream."""
        queue: asyncio.Queue = asyncio.Queue(STREAM_QUEUE_SIZE)
        self._queues.add(queue)
        if self._producer is None or self._producer.done():
            self._producer = self.hass.async_create_background_task(
                self._produce(), f"hikconnect live stream {self.entity_id}"
            )
        try:
            started = False
            while (frame := await queue.get()) is not None:
                started = started or frame.keyframe
                if started:
                    yield frame
        finally:
            self._queues.discard(queue)
            if not self._queues and self._producer:
                _LOGGER.debug("Stopping live stream of %s, no clients left", self.name)
                self._producer.cancel()
                self._producer = None

    async def _produce(self) -> None:
        _LOGGER.debug("Starting live stream of %s", self.name)
        count = 0
        try:
            async for frame in self._api.live_stream(
                self._device_info["serial"],
                self._camera_info["channel_number"],
                main_stream=self._main_stream,
                verification_code=self._verification_code,
            ):
                count += 1
                if count == 1:
                    _LOGGER.debug(
                        "First frame of %s: %s, keyframe %s", self.name, frame.codec, frame.keyframe
                    )
                self._send(frame)
        except (HikConnectError, aiohttp.ClientError) as exc:
            _LOGGER.warning("Live stream of %s failed: %s", self.name, exc)
        finally:
            _LOGGER.debug("Live stream of %s ended after %d frames", self.name, count)
        self._send(None)

    def _send(self, frame) -> None:
        """Queue a frame for every client, None ends the clients' streams."""
        for queue in self._queues:
            if queue.full():
                _LOGGER.debug("Stream client of %s lags behind, disconnecting it", self.name)
                while not queue.empty():
                    queue.get_nowait()
                queue.put_nowait(None)
            else:
                queue.put_nowait(frame)

    async def async_will_remove_from_hass(self) -> None:
        if self._producer:
            self._producer.cancel()
            self._producer = None
        self._send(None)
        await super().async_will_remove_from_hass()
