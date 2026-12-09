import asyncio
import contextlib
import logging
import secrets
import time

import aiohttp
from hikconnect.api import HikConnect
from hikconnect.redact import mask_serial, redact_error
from hikconnect.exceptions import HikConnectError
from homeassistant.components.camera import Camera, CameraEntityFeature
from homeassistant.config_entries import ConfigEntry
from homeassistant.const import EVENT_HOMEASSISTANT_STOP
from homeassistant.core import HomeAssistant
from homeassistant.helpers import entity_registry as er
from homeassistant.helpers.entity_platform import AddEntitiesCallback

from . import g711
from .button import call_target, end_call
from . import stream_fix
from .const import DOMAIN
from .rtsp import RtspServer, parameter_sets

try:
    from homeassistant.components.camera import CameraEntityCapabilities
except ImportError:  # HA < 2026.11, no two-way audio
    CameraEntityCapabilities = None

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
# go2rtc reconnects to add the microphone and retries a slow DESCRIBE right away, keep the cloud
# stream running for it after the last client left
STREAM_LINGER = 3  # seconds
# the browser stops sending when the talk button is released
TALK_IDLE_TIMEOUT = 3  # seconds
# browser audio packets (20 ms each in issue #83), more queued means the talk lags behind
TALK_QUEUE_SIZE = 10
# don't hammer the cloud with a new session for every packet when talking fails
TALK_RETRY_DELAY = 5  # seconds
TALK_SEND_TIMEOUT = 5  # seconds
# a ringing door station refuses a talk, also after answering, it must be idle (issue #83)
CALL_STATE_POLL, CALL_STATE_TIMEOUT = 0.5, 5  # seconds
# the app sends 20 ms packets in real time, 160 bytes of G.711 at 8 kHz (talk.py of hikconnect)
TALK_CHUNK, TALK_CHUNK_TIME = 160, 0.02
# device codecs of hikconnect.talk.CODECS the browser G.711 can be converted to
TALK_CODECS = {1: "PCMU", 2: "PCMA"}
# No successful capture for this long means the device is unreachable. The still image
# is then the last one dimmed with "NO SIGNAL", so a frozen image never looks live.
STALE_AFTER = max(90, 3 * SNAPSHOT_MIN_INTERVAL)  # seconds
# Devices sending H.265 only cannot be played by clients without HEVC support. A third
# entity per channel streams the sub-stream transcoded to H.264 by HA's built-in go2rtc
# (API on a unix socket, RTSP restream on localhost), registered on every stream request.
GO2RTC_RTSP = "rtsp://127.0.0.1:18554"
# The sub-stream is CIF (352x288) of 16:9 cameras: the H.264 copy is scaled back to 16:9,
# so players that keep the frame's aspect ratio show it undistorted.
H264_SIZE = (1024, 576)
# go2rtc answers an RTSP DESCRIBE of the transcoded stream only once ffmpeg produces H.264
# (cloud session + first key frame), slower than the ~5 s HA's stream worker waits. So on
# every stream request the stream is started (preloaded) first and the worker (re)started
# when H.264 flows; the preload ends once the worker reads the stream, or after PRELOAD_HOLD.
WARMUP_TIMEOUT = 25  # seconds
PRELOAD_HOLD = 60  # seconds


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
    verification_codes = entry.options.get("verification_codes", {})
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
                    api, entry.entry_id, device_info, camera_info,
                    verification_codes.get(device_info["serial"]) or verification_code,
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
    if new_entities:
        async_add_entities(new_entities)


async def _rtsp_server(hass: HomeAssistant) -> RtspServer:
    """The RTSP server of all cameras, started on the first use."""
    if (server := hass.data.get(f"{DOMAIN}_rtsp")) is None:
        server = hass.data[f"{DOMAIN}_rtsp"] = RtspServer(_Cameras(hass))
        await server.start()

        async def stop(_event):
            await server.stop()

        hass.bus.async_listen_once(EVENT_HOMEASSISTANT_STOP, stop)
    return server


class _Cameras:
    """The cameras of the currently loaded config entry, looked up by the RTSP server."""

    def __init__(self, hass: HomeAssistant):
        self.hass = hass

    def get(self, path):
        return self.hass.data.get(DOMAIN, {}).get("cameras", {}).get(path)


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
        self.parameter_sets: dict[int, bytes] = {}
        self._talk_queue: asyncio.Queue | None = None
        self._talk_retry_at = 0.0
        self._talk_lagged = 0
        # RTSP clients of the device audio, called with PCMU during a talk
        self.audio_listeners: set = set()
        self._attr_supported_features = CameraEntityFeature.STREAM
        # support_talk 1 = full duplex; 3 = push to talk needs other commands, not implemented
        self.supports_talk = device_info.get("talk") == 1
        _LOGGER.debug(
            "%s of %s (%s): support_talk %s",
            camera_info["name"],
            mask_serial(device_info["serial"]),
            device_info["type"],
            device_info.get("talk"),
        )
        if CameraEntityCapabilities is not None:
            self._attr_camera_entity_capabilities = CameraEntityCapabilities(
                two_way_audio=self.supports_talk
            )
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
        # HA's go2rtc and stream run on the HA host
        port = (await _rtsp_server(self.hass)).port
        if self._transcode_of is None:
            return f"rtsp://127.0.0.1:{port}/{self.stream_path}?auth={self.token}"
        # H.264 copy of the sub-stream: (re)register it in go2rtc, hand out its restream.
        # Two go2rtc streams: "<name>_src" reads the RTSP server (go2rtc's ffmpeg reading it
        # directly failed with "Invalid data"), "<name>" transcodes it. The restream of "<name>"
        # then carries H.264 only (go2rtc ignored a "?video=h264" filter on a mixed stream).
        sub = self._transcode_of
        name = self._go2rtc_name
        width, height = H264_SIZE
        streams = {
            f"{name}_src": [f"rtsp://127.0.0.1:{port}/{sub.stream_path}?auth={sub.token}"],
            name: [f"ffmpeg:{name}_src#video=h264#width={width}#height={height}"],
        }
        go2rtc = self.hass.data.get("go2rtc")
        if go2rtc is None:
            _LOGGER.warning("Built-in go2rtc is not running, no H.264 stream for %s", self.name)
            return None
        try:
            from go2rtc_client import Go2RtcRestClient

            client = Go2RtcRestClient(go2rtc.session, go2rtc.url)
            for stream_name, sources in streams.items():
                await client.streams.add(stream_name, sources)
        except Exception as exc:  # noqa: BLE001 - any client error just means no stream now
            _LOGGER.warning("Built-in go2rtc refused the H.264 stream of %s: %r", self.name, exc)
            return None
        return f"{GO2RTC_RTSP}/{name}"

    async def async_create_stream(self):
        """Warm the transcoded stream up on every request, not only when HA creates it.

        HA keeps the Stream object and calls stream_source only once; later requests restart
        its worker (or a failed worker retries after a back-off) against a cold go2rtc stream.
        """
        if self._transcode_of is None:
            return await super().async_create_stream()
        existed = self.stream is not None
        if (source := await self.stream_source()) is None:  # (re)registers it in go2rtc
            return None
        await self._warm_up(self.hass.data["go2rtc"], self._go2rtc_name)
        stream = await super().async_create_stream()
        if existed and stream is not None and not stream.available:
            # a failed worker waits out its back-off: restart it now, while warm
            stream.update_source(source)
        return stream

    async def _warm_up(self, go2rtc, name: str) -> None:
        """Preload the transcoded stream in go2rtc and wait until it delivers H.264."""
        url, params = f"{go2rtc.url}api/preload", {"src": name, "video": ""}
        try:
            async with go2rtc.session.put(url, params=params) as resp:
                if resp.status >= 400:
                    # no preload: hand out the stream cold
                    _LOGGER.warning(
                        "go2rtc refused to preload %s: %s %s",
                        name, resp.status, (await resp.text())[:300],
                    )
                    return
        except Exception as exc:  # noqa: BLE001 - no preload: hand out the stream cold
            _LOGGER.debug("No go2rtc preload of %s: %r", name, exc)
            return

        async def release() -> None:
            # the preload is one consumer, HA's stream worker another
            for _ in range(PRELOAD_HOLD // 2):
                await asyncio.sleep(2)
                with contextlib.suppress(Exception):
                    async with go2rtc.session.get(
                        f"{go2rtc.url}api/streams", params={"src": name}
                    ) as resp:
                        info = await resp.json(content_type=None)
                    if len(info.get("consumers") or []) > 1:
                        break
            with contextlib.suppress(Exception):
                async with go2rtc.session.delete(url, params={"src": name}):
                    pass

        self.hass.async_create_background_task(release(), f"hikconnect preload {name}")
        deadline = time.monotonic() + WARMUP_TIMEOUT
        while time.monotonic() < deadline:
            await asyncio.sleep(1)
            with contextlib.suppress(Exception):
                async with go2rtc.session.get(
                    f"{go2rtc.url}api/streams", params={"src": name}
                ) as resp:
                    info = await resp.json(content_type=None)
                if any(
                    (r.get("codec") or {}).get("codec_name") == "h264"
                    for p in info.get("producers") or []
                    for r in p.get("receivers") or []
                ):
                    _LOGGER.debug("H.264 of %s ready after warm-up", name)
                    return
        _LOGGER.warning("No H.264 from go2rtc for %s after %d s", self.name, WARMUP_TIMEOUT)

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
                self.hass.async_create_background_task(
                    self._stop_producer(), f"hikconnect stop live stream {self.entity_id}"
                )

    async def _stop_producer(self) -> None:
        await asyncio.sleep(STREAM_LINGER)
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
                if frame.keyframe and (params := parameter_sets(frame.codec, frame.data)):
                    self.parameter_sets = params
                if count == 1:
                    _LOGGER.debug(
                        "First frame of %s: %s, keyframe %s", self.name, frame.codec, frame.keyframe
                    )
                self._send(frame)
        except (HikConnectError, aiohttp.ClientError) as exc:
            _LOGGER.warning("Live stream of %s failed: %s", self.name, redact_error(exc))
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

    def talk(self, codec: str, audio: bytes) -> None:
        """Audio from the browser microphone (G.711 `codec`), start a talk session on the first."""
        if (queue := self._talk_queue) is None:
            if time.monotonic() < self._talk_retry_at:
                return
            queue = self._talk_queue = asyncio.Queue(TALK_QUEUE_SIZE)
            self._talk_lagged = 0
            self.hass.async_create_background_task(
                self._talk(queue, codec), f"hikconnect talk {self.entity_id}"
            )
        if queue.full():
            _LOGGER.debug("Talk to %s lags behind, dropping audio", self.name)
            self._talk_lagged += 1
        else:
            queue.put_nowait(audio)

    async def _talk(self, queue: asyncio.Queue, codec: str) -> None:
        _LOGGER.debug("Starting talk to %s, %s audio from the browser", self.name, codec)
        received = chunks = dropped = 0
        failed = True
        device_audio = None
        try:
            await self._end_ringing()
            async with self._api.talk(
                self._device_info["serial"], self._camera_info["channel_number"]
            ) as session:
                device_codec = TALK_CODECS.get(session.codec)
                _LOGGER.debug(
                    "Talk to %s started, device codec %s", self.name, session.codec_name
                )
                if device_codec is None:
                    _LOGGER.warning(
                        "Talk to %s is not supported: the device wants %s audio",
                        self.name,
                        session.codec_name,
                    )
                    return
                convert = g711.converter(codec, device_codec)
                device_audio = self.hass.async_create_background_task(
                    self._device_audio(session, g711.converter(device_codec, "PCMU")),
                    f"hikconnect device audio {self.entity_id}",
                )
                # recorded while the session was starting, sending it would delay all the rest
                while not queue.empty():
                    queue.get_nowait()
                    dropped += 1
                buffer = b""
                while True:
                    try:
                        async with asyncio.timeout(TALK_IDLE_TIMEOUT):
                            audio = await queue.get()
                    except TimeoutError:
                        _LOGGER.debug("No audio for %s s, ending talk to %s", TALK_IDLE_TIMEOUT, self.name)
                        failed = False
                        break
                    received += 1
                    buffer += convert(audio)
                    while len(buffer) >= TALK_CHUNK:
                        async with asyncio.timeout(TALK_SEND_TIMEOUT):
                            await session.send(buffer[:TALK_CHUNK])
                        buffer = buffer[TALK_CHUNK:]
                        chunks += 1
                        # spread a long packet over its real time, but send a backlog left by
                        # network jitter at once or it would never shrink
                        if len(buffer) >= TALK_CHUNK and queue.empty():
                            await asyncio.sleep(TALK_CHUNK_TIME)
        except (HikConnectError, aiohttp.ClientError, OSError, TimeoutError) as exc:
            _LOGGER.warning("Talk to %s failed: %s", self.name, redact_error(exc))
        finally:
            if device_audio:
                device_audio.cancel()
            if self._talk_queue is queue:
                self._talk_queue = None
            if failed:
                self._talk_retry_at = time.monotonic() + TALK_RETRY_DELAY
            _LOGGER.debug(
                "Talk to %s ended: %d packets from the browser (%d dropped at start, "
                "%d lagging behind), %d sent to the device%s",
                self.name,
                received + dropped + self._talk_lagged,
                dropped,
                self._talk_lagged,
                chunks,
                f", next try in {TALK_RETRY_DELAY} s" if failed else "",
            )

    async def _end_ringing(self) -> None:
        """Answer and hang up a ringing call, the door station accepts a talk only when idle."""
        try:
            status = (await self._call_status())["status"]
        except (HikConnectError, aiohttp.ClientError, TimeoutError) as exc:
            _LOGGER.debug("Call status of %s unknown, talking anyway: %s", self.name, redact_error(exc))
            return
        if status != "ringing":
            return
        _LOGGER.debug("%s is ringing, answering and hanging up before the talk", self.name)
        start = time.monotonic()
        await self._api.answer_call(self._device_info["serial"], **call_target(self._device_info))
        await self._wait_for_call_status("call in progress")
        answered = time.monotonic()
        await end_call(self.hass, self._api, self._device_info, hangup=True)
        await self._wait_for_call_status("idle")
        _LOGGER.debug(
            "%s answered in %.1f s, idle %.1f s after hanging up",
            self.name,
            answered - start,
            time.monotonic() - answered,
        )

    async def _call_status(self) -> dict:
        return await self._api.get_call_status(
            self._device_info["serial"], **call_target(self._device_info)
        )

    async def _wait_for_call_status(self, status: str) -> None:
        async with asyncio.timeout(CALL_STATE_TIMEOUT):
            while (await self._call_status())["status"] != status:
                await asyncio.sleep(CALL_STATE_POLL)

    async def _device_audio(self, session, convert) -> None:
        """Pass the device audio of a talk session on to the RTSP clients."""
        first = True
        with contextlib.suppress(HikConnectError):  # the talk itself reports it
            async for audio in session.received():
                if first:
                    _LOGGER.debug(
                        "Device audio of %s comes in packets of %d bytes", self.name, len(audio)
                    )
                    first = False
                audio = convert(audio)
                for send in self.audio_listeners:
                    send(audio)

    async def async_will_remove_from_hass(self) -> None:
        if self._producer:
            self._producer.cancel()
            self._producer = None
        self._send(None)
        await super().async_will_remove_from_hass()
